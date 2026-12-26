"""API host local để LLM lấy dữ liệu và chấm điểm các cặp bài viết.

Chạy từ thư mục gốc dự án:

    python -m src.api.server --host 127.0.0.1 --port 8000

Endpoints:
    GET  /health
    GET  /system-prompt
    GET  /datasets/{dataset_id}/batches?region=train[&range=START-END]
        Stream NDJSON: mỗi dòng là một batch của region được chọn
        (``region`` bắt buộc, nhận ``train`` hoặc ``test``).
        ``range`` tùy chọn, gồm cả hai đầu: range=100-199 lấy đúng
        100 batch từ 100 đến 199. Không có range thì lấy toàn bộ.
    POST /batches
        Body: {"dataset_id": "dataset_01", "region": "train",
               "batch_indices": [0, 2, 5]}
        hoặc: {"dataset_id": "dataset_01", "region": "train",
               "batch_range": [100, 199]}
        Stream NDJSON các batch được chọn, theo đúng thứ tự yêu cầu.
        Chỉ dùng một trong ``batch_indices`` / ``batch_range``.

``region`` phân định dữ liệu train/test: ``train`` đọc
``data/unlabeled/<dataset_id>/train.parquet``, ``test`` đọc
``data/unlabeled/<dataset_id>/test.parquet``. Batch được đánh số riêng
trong từng region, bắt đầu từ 0; ``row_index`` trong mỗi cặp là chỉ số
dòng trong file region tương ứng. Mỗi batch kèm ``total_batches`` và
``total_pairs`` của region để client kiểm tra đủ/thiếu và chia range.
Client nên lấy dữ liệu theo từng range vừa phải thay vì một stream khổng
lồ: range nào đứt giữa chừng thì xin lại đúng range đó. Mỗi cặp
chỉ gồm ``row_index``, ``id1``, ``id2``
và ``text``; ``source``/``score`` không được gửi cho LLM để giữ chấm mù.

Định dạng ``text`` giữ nguyên cách chấm trước đây: title/body/comment gốc,
loại comment low-info, tổng title+body+comments tối đa ``API_MAX_CHARS`` ký
tự (nếu title+body đã vượt trần thì vẫn giữ 3 comment đầu sau lọc).

Dataset chỉ được lấy từ ``data/unlabeled/<dataset_id>/`` (UNLABELED_DIR
trong config), không đọc ``data/labeled/``. API này chỉ phục vụ phần lấy
dữ liệu; nó không nhận điểm chấm trả về.
Đặt biến môi trường ``SER_API_KEY`` để yêu cầu header ``X-API-Key`` (hoặc
``Authorization: Bearer ...``), đặc biệt khi expose qua tunnel.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import parse_qs, unquote, urlparse

import pyarrow.parquet as pq

from src.common.datasets import normalize_dataset_id
from src.config import (
    API_BATCH_SIZE,
    API_HOST,
    API_MAX_CHARS,
    API_PORT,
    RAW_PATH,
    SYSTEM_PROMPT_PATH,
    UNLABELED_DIR,
)

REGIONS = ("train", "test")
_DATASET_ID_RE = re.compile(r"^dataset_[A-Za-z0-9][A-Za-z0-9_-]*$")
_MAX_BODY_BYTES = 1_000_000


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _char_count(title: str, body: str, comments: list[str]) -> int:
    return len("\n".join(part for part in (title, body, *comments) if part))


def limit_post_comments(
    title: str,
    body: str,
    comments: list[str] | None,
    low_info_flags: list[bool] | None,
    max_chars: int,
) -> list[str]:
    """Lọc comment low-info rồi cắt theo trần ký tự, đúng logic chấm cũ."""
    all_comments = [str(c) for c in (comments or [])]
    if low_info_flags is None:
        filtered = all_comments
    else:
        if len(low_info_flags) != len(all_comments):
            raise ValueError("comments_low_info length does not match comments length.")
        filtered = [c for c, low in zip(all_comments, low_info_flags) if not low]

    if _char_count(title, body, []) > max_chars:
        return filtered[:3]

    kept: list[str] = []
    for comment in filtered:
        if _char_count(title, body, [*kept, comment]) > max_chars:
            break
        kept.append(comment)
    return kept


def render_post_text(
    title: str,
    body: str,
    comments: list[str] | None,
    low_info_flags: list[bool] | None,
    max_chars: int = API_MAX_CHARS,
) -> str:
    kept = limit_post_comments(title, body, comments, low_info_flags, max_chars)
    comment_text = "\n".join(f"- {c}" for c in kept) if kept else "(none)"
    return f"Title: {title}\nContent: {body}\nComment:\n{comment_text}"


class PostStore:
    """documents.parquet nạp một lần, địa chỉ hóa bằng chỉ số dòng 0-based."""

    def __init__(self, path: Path | str = RAW_PATH, max_chars: int = API_MAX_CHARS):
        if max_chars <= 0:
            raise ValueError("max_chars phải > 0.")
        self.path = Path(path)
        self.max_chars = max_chars
        if not self.path.exists():
            raise FileNotFoundError(f"Không tìm thấy dữ liệu bài viết: {self.path}")

        schema_names = pq.ParquetDataset(self.path).schema.names
        columns = [c for c in ("title", "body", "comments", "comments_low_info") if c in schema_names]
        missing = {"title", "body", "comments"} - set(columns)
        if missing:
            raise ValueError(f"{self.path} thiếu cột bắt buộc: {sorted(missing)}")
        table = pq.read_table(self.path, columns=columns)
        data = {name: table.column(name).to_pylist() for name in columns}

        self._titles = [str(v or "") for v in data["title"]]
        self._bodies = [str(v or "") for v in data["body"]]
        self._comments: list[list[str]] = [
            [str(c) for c in (v or [])] for v in data["comments"]
        ]
        flags = data.get("comments_low_info")
        self._low_info: list[list[bool] | None] = (
            [None] * len(self._titles)
            if flags is None
            else [None if v is None else [bool(x) for x in v] for v in flags]
        )
        # Kiểm tra ngay lúc khởi động để stream không vỡ giữa chừng vì dữ liệu lệch.
        for comments, low_info in zip(self._comments, self._low_info):
            if low_info is not None and len(low_info) != len(comments):
                raise ValueError("comments_low_info length does not match comments length.")

    def __len__(self) -> int:
        return len(self._titles)

    @lru_cache(maxsize=8192)
    def post_text(self, post_id: int) -> str:
        return render_post_text(
            self._titles[post_id],
            self._bodies[post_id],
            self._comments[post_id],
            self._low_info[post_id],
            self.max_chars,
        )

    def pair_text(self, id1: int, id2: int) -> str:
        return f"Post 1:\n{self.post_text(id1)}\n\nPost 2:\n{self.post_text(id2)}"


@dataclass(frozen=True)
class _DatasetRegion:
    """Các cặp của một region (train hoặc test) trong một dataset unlabeled."""

    dataset_id: str
    region: str
    id1: tuple[int, ...]
    id2: tuple[int, ...]

    @property
    def n_pairs(self) -> int:
        return len(self.id1)

    def n_batches(self, batch_size: int) -> int:
        return (self.n_pairs + batch_size - 1) // batch_size


class ScoringDataService:
    """Logic lấy batch, tách khỏi HTTP để test trực tiếp được."""

    def __init__(
        self,
        posts: PostStore,
        unlabeled_dir: Path | str = UNLABELED_DIR,
        batch_size: int = API_BATCH_SIZE,
        system_prompt: str | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size phải > 0.")
        self.posts = posts
        self.unlabeled_dir = Path(unlabeled_dir)
        self.batch_size = batch_size
        self.system_prompt = (
            system_prompt
            if system_prompt is not None
            else SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        )
        self._cache: dict[tuple[str, str], tuple[tuple, _DatasetRegion]] = {}
        self._lock = threading.Lock()

    # -- dataset loading -------------------------------------------------
    def _normalize_id(self, raw: object) -> str:
        if isinstance(raw, bool) or not isinstance(raw, (str, int)):
            raise ApiError(400, "dataset_id phải là chuỗi, ví dụ 'dataset_01'.")
        try:
            dataset_id = normalize_dataset_id(str(raw))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from exc
        if not _DATASET_ID_RE.match(dataset_id):
            raise ApiError(400, f"dataset_id không hợp lệ: {raw!r}")
        return dataset_id

    @staticmethod
    def _signature(paths: list[Path]) -> tuple:
        sig = []
        for path in paths:
            if path.is_dir():
                files = sorted(p for p in path.rglob("*") if p.is_file())
                sig.append(
                    (str(path), tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files))
                )
            else:
                st = path.stat()
                sig.append((str(path), st.st_mtime_ns, st.st_size))
        return tuple(sig)

    @staticmethod
    def _validate_region(raw_region: object) -> str:
        if not isinstance(raw_region, str) or raw_region.strip().lower() not in REGIONS:
            raise ApiError(
                400,
                "region bắt buộc và phải là 'train' hoặc 'test' "
                f"(train_data/test_data), nhận được: {raw_region!r}",
            )
        return raw_region.strip().lower()

    def _load_dataset_region(
        self, raw_dataset_id: object, raw_region: object
    ) -> _DatasetRegion:
        dataset_id = self._normalize_id(raw_dataset_id)
        region = self._validate_region(raw_region)
        path = self.unlabeled_dir / dataset_id / f"{region}.parquet"
        if not path.exists():
            raise ApiError(
                404,
                f"Không tìm thấy {path}. Hãy chạy make_pairs trước "
                "hoặc kiểm tra lại dataset_id/region.",
            )
        signature = self._signature([path])
        cache_key = (dataset_id, region)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                return cached[1]

        try:
            table = pq.read_table(path, columns=["id1", "id2"])
        except Exception as exc:  # thiếu cột, file hỏng, ...
            raise ApiError(422, f"Không đọc được {path} (cần cột id1, id2): {exc}") from exc
        id1_raw = table.column("id1").to_pylist()
        id2_raw = table.column("id2").to_pylist()
        if any(v is None for v in (*id1_raw, *id2_raw)):
            raise ApiError(422, f"{path} có id1/id2 bị null.")
        id1 = tuple(int(v) for v in id1_raw)
        id2 = tuple(int(v) for v in id2_raw)
        for value in (*id1, *id2):
            if not 0 <= value < len(self.posts):
                raise ApiError(
                    422,
                    f"{path} chứa post id {value} ngoài khoảng [0, {len(self.posts)}).",
                )

        dataset = _DatasetRegion(
            dataset_id=dataset_id, region=region, id1=id1, id2=id2
        )
        with self._lock:
            self._cache[cache_key] = (signature, dataset)
        return dataset

    # -- batches ----------------------------------------------------------
    def dataset_info(self, raw_dataset_id: object, raw_region: object) -> dict:
        dataset = self._load_dataset_region(raw_dataset_id, raw_region)
        return {
            "dataset_id": dataset.dataset_id,
            "region": dataset.region,
            "batch_size": self.batch_size,
            "n_pairs": dataset.n_pairs,
            "n_batches": dataset.n_batches(self.batch_size),
        }

    def _validate_indices(
        self, dataset: _DatasetRegion, batch_indices: object
    ) -> list[int]:
        if not isinstance(batch_indices, list) or not batch_indices:
            raise ApiError(400, "batch_indices phải là list không rỗng các số thứ tự batch.")
        indices: list[int] = []
        for value in batch_indices:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ApiError(400, f"batch index phải là số nguyên, nhận được: {value!r}")
            indices.append(value)
        n_batches = dataset.n_batches(self.batch_size)
        bad = [i for i in indices if not 0 <= i < n_batches]
        if bad:
            raise ApiError(
                400,
                f"batch index ngoài khoảng [0, {n_batches}): {bad}. "
                f"Dataset {dataset.dataset_id} region '{dataset.region}' "
                f"có {n_batches} batch (batch_size={self.batch_size}).",
            )
        return indices

    def _validate_range(
        self, dataset: _DatasetRegion, batch_range: object
    ) -> list[int]:
        if (
            not isinstance(batch_range, (list, tuple))
            or len(batch_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in batch_range)
        ):
            raise ApiError(
                400,
                "batch_range phải là [start, end] gồm hai số nguyên, "
                f"ví dụ [100, 199]; nhận được: {batch_range!r}",
            )
        start, end = batch_range
        total = dataset.n_batches(self.batch_size)
        if not 0 <= start <= end < total:
            raise ApiError(
                400,
                f"batch_range [{start}, {end}] không hợp lệ: cần "
                f"0 <= start <= end < {total}. Dataset {dataset.dataset_id} "
                f"region '{dataset.region}' có {total} batch.",
            )
        return list(range(start, end + 1))

    def prepare_batches(
        self,
        raw_dataset_id: object,
        raw_region: object,
        batch_indices: object = None,
        batch_range: object = None,
    ) -> tuple[_DatasetRegion, list[int]]:
        """Validate trước khi gửi header stream, để lỗi trả đúng HTTP status.

        Không truyền batch_indices/batch_range: toàn bộ batch của region.
        batch_range là [start, end] gồm cả hai đầu.
        """
        dataset = self._load_dataset_region(raw_dataset_id, raw_region)
        if batch_indices is not None and batch_range is not None:
            raise ApiError(400, "Chỉ dùng một trong batch_indices hoặc batch_range.")
        if batch_indices is not None:
            indices = self._validate_indices(dataset, batch_indices)
        elif batch_range is not None:
            indices = self._validate_range(dataset, batch_range)
        else:
            indices = list(range(dataset.n_batches(self.batch_size)))
        return dataset, indices

    def _batch_at(self, dataset: _DatasetRegion, batch_index: int) -> dict:
        start = batch_index * self.batch_size
        end = min(start + self.batch_size, dataset.n_pairs)
        pairs = [
            {
                "row_index": row_index,
                "id1": dataset.id1[row_index],
                "id2": dataset.id2[row_index],
                "text": self.posts.pair_text(dataset.id1[row_index], dataset.id2[row_index]),
            }
            for row_index in range(start, end)
        ]
        return {
            "dataset_id": dataset.dataset_id,
            "region": dataset.region,
            "batch_index": batch_index,
            "total_batches": dataset.n_batches(self.batch_size),
            "batch_size": self.batch_size,
            "n_pairs": len(pairs),
            "total_pairs": dataset.n_pairs,
            "pairs": pairs,
        }

    def iter_batches(
        self, dataset: _DatasetRegion, indices: Iterable[int]
    ) -> Iterator[dict]:
        for index in indices:
            yield self._batch_at(dataset, index)

def make_handler(service: ScoringDataService, api_key: str | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SERScoringAPI/1.0"

        # -- helpers ------------------------------------------------------
        def log_message(self, format: str, *args) -> None:  # noqa: A002 - tên của stdlib
            sys.stderr.write(f"{self.address_string()} - {format % args}\n")

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_json(self, status: int, payload: dict) -> None:
            self._send_bytes(
                status,
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def _send_error(self, error: ApiError) -> None:
            self._send_json(error.status, {"error": error.message})

        def _authorized(self) -> bool:
            if not api_key:
                return True
            supplied = self.headers.get("X-API-Key", "")
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                supplied = auth[7:].strip()
            return hmac.compare_digest(supplied, api_key)

        def _require_auth(self) -> None:
            if not self._authorized():
                raise ApiError(401, "Thiếu hoặc sai API key (header X-API-Key).")

        def _stream_batches(self, dataset: _DatasetRegion, indices: list[int]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for batch in service.iter_batches(dataset, indices):
                    line = (json.dumps(batch, ensure_ascii=False) + "\n").encode("utf-8")
                    self.wfile.write(f"{len(line):X}\r\n".encode("ascii"))
                    self.wfile.write(line)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Client ngắt giữa chừng: dừng sinh batch, không coi là lỗi server.
                self.close_connection = True

        def _read_json_body(self) -> dict:
            length = self.headers.get("Content-Length")
            if length is None:
                raise ApiError(400, "Thiếu Content-Length cho request body JSON.")
            try:
                size = int(length)
            except ValueError as exc:
                raise ApiError(400, "Content-Length không hợp lệ.") from exc
            if size < 0 or size > _MAX_BODY_BYTES:
                raise ApiError(413, f"Request body vượt quá {_MAX_BODY_BYTES} byte.")
            raw = self.rfile.read(size)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, "Body phải là JSON hợp lệ.") from exc
            if not isinstance(payload, dict):
                raise ApiError(400, "Body JSON phải là một object.")
            return payload

        # -- routes ---------------------------------------------------------
        def do_GET(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                if path == "/health":
                    if parsed.query:
                        raise ApiError(400, "Endpoint này không nhận query parameter.")
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "batch_size": service.batch_size,
                            "n_posts": len(service.posts),
                            "unlabeled_dir": str(service.unlabeled_dir),
                        },
                    )
                    return
                self._require_auth()
                if path == "/system-prompt":
                    if parsed.query:
                        raise ApiError(400, "Endpoint này không nhận query parameter.")
                    self._send_bytes(
                        200,
                        service.system_prompt.encode("utf-8"),
                        "text/plain; charset=utf-8",
                    )
                    return
                match = re.fullmatch(r"/datasets/([^/]+)/batches", path)
                if match:
                    query = parse_qs(parsed.query)
                    if (
                        not {"region"} <= set(query) <= {"region", "range"}
                        or len(query["region"]) != 1
                        or len(query.get("range", [])) > 1
                    ):
                        raise ApiError(
                            400,
                            "Query cần region=train hoặc region=test, có thể kèm "
                            "range=START-END (gồm cả hai đầu), ví dụ: "
                            "/datasets/dataset_01/batches?region=train&range=100-199",
                        )
                    batch_range = None
                    if "range" in query:
                        raw_range = query["range"][0]
                        match_range = re.fullmatch(r"(\d+)-(\d+)", raw_range)
                        if not match_range:
                            raise ApiError(
                                400,
                                f"range phải có dạng START-END, ví dụ range=100-199; "
                                f"nhận được: {raw_range!r}",
                            )
                        batch_range = [
                            int(match_range.group(1)),
                            int(match_range.group(2)),
                        ]
                    dataset, indices = service.prepare_batches(
                        unquote(match.group(1)),
                        query["region"][0],
                        batch_range=batch_range,
                    )
                    self._stream_batches(dataset, indices)
                    return
                raise ApiError(404, f"Không có endpoint GET {path}.")
            except ApiError as error:
                self._send_error(error)

        def do_POST(self) -> None:
            try:
                parsed = urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                if parsed.query:
                    raise ApiError(400, "Endpoint này không nhận query parameter.")
                self._require_auth()
                if path != "/batches":
                    raise ApiError(404, f"Không có endpoint POST {path}.")
                payload = self._read_json_body()
                unknown = set(payload) - {"dataset_id", "region", "batch_indices", "batch_range"}
                if unknown:
                    raise ApiError(400, f"Trường không được hỗ trợ: {sorted(unknown)}")
                if not {"dataset_id", "region"} <= set(payload) or (
                    "batch_indices" in payload
                ) == ("batch_range" in payload):
                    raise ApiError(
                        400,
                        "Body cần dataset_id, region và đúng một trong "
                        "batch_indices / batch_range, ví dụ: "
                        '{"dataset_id": "dataset_01", "region": "train", '
                        '"batch_range": [100, 199]}',
                    )
                dataset, indices = service.prepare_batches(
                    payload["dataset_id"],
                    payload["region"],
                    batch_indices=payload.get("batch_indices"),
                    batch_range=payload.get("batch_range"),
                )
                self._stream_batches(dataset, indices)
            except ApiError as error:
                self._send_error(error)

    return Handler


def create_server(
    service: ScoringDataService,
    host: str = API_HOST,
    port: int = API_PORT,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(service, api_key))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Host local API lấy system prompt và batch cặp bài viết cho LLM chấm điểm."
    )
    parser.add_argument("--host", default=API_HOST, help=f"Mặc định {API_HOST}.")
    parser.add_argument("--port", type=int, default=API_PORT, help=f"Mặc định {API_PORT}.")
    parser.add_argument(
        "--documents-path",
        type=Path,
        default=RAW_PATH,
        help="Đường dẫn documents.parquet (mặc định data/cleaned_posts/documents.parquet).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=API_MAX_CHARS,
        help=f"Trần ký tự title+body+comments mỗi bài (mặc định {API_MAX_CHARS}).",
    )
    parser.add_argument(
        "--api-key-env",
        default="SER_API_KEY",
        help="Tên biến môi trường chứa API key; để trống biến này nếu chỉ chạy local tin cậy.",
    )
    args = parser.parse_args(argv)
    if args.max_chars <= 0:
        parser.error("--max-chars phải > 0.")
    if not 0 <= args.port <= 65535:
        parser.error("--port phải nằm trong [0, 65535].")

    posts = PostStore(args.documents_path, max_chars=args.max_chars)
    service = ScoringDataService(
        posts  # dataset chỉ lấy từ UNLABELED_DIR (data/unlabeled) trong config
    )
    api_key = os.environ.get(args.api_key_env) or None
    server = create_server(service, host=args.host, port=args.port, api_key=api_key)

    print(f"SER scoring API: http://{args.host}:{args.port}")
    print(f"  posts={len(posts)}  batch_size={API_BATCH_SIZE} (src/config.py)  unlabeled_dir={UNLABELED_DIR}")
    print("  GET  /system-prompt")
    print("  GET  /datasets/{dataset_id}/batches?region=train|test[&range=START-END]  (stream NDJSON)")
    print('  POST /batches  {"dataset_id": "...", "region": "train", "batch_range": [100, 199]}')
    if api_key:
        print(f"  Auth: bật (header X-API-Key, key lấy từ ${args.api_key_env})")
    else:
        print(
            f"  Auth: TẮT (chưa đặt ${args.api_key_env}). "
            "Hãy đặt API key trước khi expose qua tunnel/internet."
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng API.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
