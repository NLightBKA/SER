import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.api.server import (
    PostStore,
    ScoringDataService,
    create_server,
    render_post_text,
)


def _write_parquet(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data), path)


class ScoringApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)

        documents = root / "documents.parquet"
        _write_parquet(
            documents,
            {
                "title": [f"Title {i}" for i in range(6)],
                "body": [f"Body {i}" for i in range(6)],
                "comments": [
                    ["useful comment", "thanks!"],
                    [],
                    ["c2"],
                    ["c3"],
                    ["c4"],
                    ["c5"],
                ],
                "comments_low_info": [
                    [False, True],
                    [],
                    [False],
                    [False],
                    [False],
                    [False],
                ],
            },
        )

        unlabeled_dir = root / "unlabeled"
        # train: 5 cặp -> batch 0,1,2 ; test: 3 cặp -> batch 0,1 (batch_size=2, đánh số riêng theo region)
        _write_parquet(
            unlabeled_dir / "dataset_01" / "train.parquet",
            {
                "id1": [0, 1, 2, 3, 4],
                "id2": [1, 2, 3, 4, 5],
                "source": ["dense"] * 5,
                "score": [None] * 5,
                "region": ["train"] * 5,
            },
        )
        _write_parquet(
            unlabeled_dir / "dataset_01" / "test.parquet",
            {
                "id1": [5, 4, 3],
                "id2": [4, 3, 2],
                "source": ["far"] * 3,
                "score": [None] * 3,
                "region": ["test"] * 3,
            },
        )

        service = ScoringDataService(
            PostStore(documents),
            unlabeled_dir=unlabeled_dir,
            batch_size=2,
        )
        self.server = create_server(service, host="127.0.0.1", port=0, api_key="secret")
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def _request(self, path, *, method="GET", payload=None, key="secret"):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if key is not None:
            headers["X-API-Key"] = key
        request = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read()

    def test_system_prompt_requires_auth_and_returns_prompt(self):
        status, _, _ = self._request("/system-prompt", key=None)
        self.assertEqual(status, 401)

        status, headers, body = self._request("/system-prompt")
        self.assertEqual(status, 200)
        self.assertIn("text/plain", headers["Content-Type"])
        text = body.decode("utf-8")
        self.assertTrue(text.startswith("Evaluate the relevance"))
        self.assertIn("Reply with ONLY a single digit from 0 to 5.", text)

    def test_stream_all_batches_per_region_and_blind_pairs(self):
        status, headers, body = self._request("/datasets/dataset_01/batches?region=train")
        self.assertEqual(status, 200)
        self.assertIn("application/x-ndjson", headers["Content-Type"])

        batches = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in batches], [0, 1, 2])
        self.assertEqual([b["region"] for b in batches], ["train"] * 3)
        self.assertEqual([b["n_pairs"] for b in batches], [2, 2, 1])
        self.assertTrue(all(b["batch_size"] == 2 for b in batches))
        self.assertTrue(all(b["total_batches"] == 3 for b in batches))
        self.assertTrue(all(b["total_pairs"] == 5 for b in batches))

        first_pair = batches[0]["pairs"][0]
        self.assertEqual(set(first_pair), {"row_index", "id1", "id2", "text"})
        self.assertEqual(
            (first_pair["row_index"], first_pair["id1"], first_pair["id2"]), (0, 0, 1)
        )
        self.assertIn("Post 1:\nTitle: Title 0\nContent: Body 0", first_pair["text"])
        self.assertIn("- useful comment", first_pair["text"])
        self.assertNotIn("thanks!", first_pair["text"])  # low-info bị loại
        self.assertIn("Post 2:\nTitle: Title 1", first_pair["text"])
        self.assertIn("Comment:\n(none)", first_pair["text"])

        # Region test đánh số batch lại từ 0, độc lập với train.
        status, _, body = self._request("/datasets/dataset_01/batches?region=test")
        self.assertEqual(status, 200)
        test_batches = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in test_batches], [0, 1])
        self.assertEqual([b["region"] for b in test_batches], ["test"] * 2)
        self.assertEqual([b["n_pairs"] for b in test_batches], [2, 1])
        self.assertEqual(test_batches[0]["pairs"][0]["row_index"], 0)
        self.assertTrue(all(b["total_batches"] == 2 for b in test_batches))
        self.assertTrue(all(b["total_pairs"] == 3 for b in test_batches))

        # Lấy theo range gồm cả hai đầu: range=1-2 -> batch 1 và 2.
        status, _, body = self._request(
            "/datasets/dataset_01/batches?region=train&range=1-2"
        )
        self.assertEqual(status, 200)
        ranged = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in ranged], [1, 2])

        # Range một batch duy nhất.
        status, _, body = self._request(
            "/datasets/dataset_01/batches?region=test&range=1-1"
        )
        self.assertEqual(status, 200)
        ranged = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in ranged], [1])
        self.assertEqual(ranged[0]["n_pairs"], 1)

    def test_get_selected_batches_in_requested_order(self):
        status, _, body = self._request(
            "/batches",
            method="POST",
            payload={"dataset_id": "dataset_01", "region": "test", "batch_indices": [1, 0]},
        )
        self.assertEqual(status, 200)
        batches = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in batches], [1, 0])
        self.assertEqual([b["region"] for b in batches], ["test", "test"])

        status, _, body = self._request(
            "/batches",
            method="POST",
            payload={"dataset_id": "dataset_01", "region": "train", "batch_range": [0, 2]},
        )
        self.assertEqual(status, 200)
        batches = [json.loads(line) for line in body.decode("utf-8").splitlines()]
        self.assertEqual([b["batch_index"] for b in batches], [0, 1, 2])

    def test_invalid_requests_return_json_errors(self):
        status, _, body = self._request(
            "/batches",
            method="POST",
            payload={"dataset_id": "dataset_01", "region": "train", "batch_indices": [99]},
        )
        self.assertEqual(status, 400)
        self.assertIn("3 batch", json.loads(body)["error"])

        status, _, body = self._request("/datasets/dataset_99/batches?region=train")
        self.assertEqual(status, 404)
        self.assertIn("error", json.loads(body))

        status, _, _ = self._request(
            "/batches",
            method="POST",
            payload={"dataset_id": "../dataset_01", "region": "train", "batch_indices": [0]},
        )
        self.assertEqual(status, 400)

        # region là bắt buộc và chỉ nhận train/test
        status, _, _ = self._request("/datasets/dataset_01/batches")
        self.assertEqual(status, 400)
        status, _, _ = self._request("/datasets/dataset_01/batches?region=train_data")
        self.assertEqual(status, 400)
        status, _, _ = self._request(
            "/batches",
            method="POST",
            payload={"dataset_id": "dataset_01", "batch_indices": [0]},
        )
        self.assertEqual(status, 400)
        for bad_range in ("2-1", "0-3", "abc", "-1-2", "1-"):
            status, _, _ = self._request(
                f"/datasets/dataset_01/batches?region=train&range={bad_range}"
            )
            self.assertEqual(status, 400, bad_range)
        # batch_indices và batch_range loại trừ nhau; phải có đúng một cái
        for payload in (
            {"dataset_id": "dataset_01", "region": "train",
             "batch_indices": [0], "batch_range": [0, 1]},
            {"dataset_id": "dataset_01", "region": "train"},
            {"dataset_id": "dataset_01", "region": "train", "batch_range": [2, 1]},
            {"dataset_id": "dataset_01", "region": "train", "batch_range": [0, 3]},
        ):
            status, _, _ = self._request("/batches", method="POST", payload=payload)
            self.assertEqual(status, 400, payload)

    def test_health_is_open(self):
        status, _, body = self._request("/health", key=None)
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["batch_size"], 2)
        self.assertEqual(payload["n_posts"], 6)


class RenderPostTextTests(unittest.TestCase):
    def test_long_title_body_keeps_first_three_filtered_comments(self):
        text = render_post_text(
            title="T",
            body="x" * 100,
            comments=["spam", "c1", "c2", "c3", "c4"],
            low_info_flags=[True, False, False, False, False],
            max_chars=50,
        )
        self.assertIn("- c1\n- c2\n- c3", text)
        self.assertNotIn("c4", text)
        self.assertNotIn("spam", text)

    def test_comments_stop_at_char_cap_without_skipping(self):
        text = render_post_text(
            title="T",
            body="B",
            comments=["short", "y" * 100, "later"],
            low_info_flags=[False, False, False],
            max_chars=20,
        )
        self.assertIn("- short", text)
        self.assertNotIn("later", text)


if __name__ == "__main__":
    unittest.main()
