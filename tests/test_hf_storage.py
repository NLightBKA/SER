import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.common.hf_storage import (
    get_hf_token,
    repo_path_for,
    resolve_hf_repo_id,
    sync_paths_to_hf,
    upload_file_to_hf,
    upload_files_to_hf,
)


class HfStorageTests(unittest.TestCase):
    def test_repo_path_for_maps_relative_posix_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "data" / "labeled" / "train.parquet"
            target.parent.mkdir(parents=True)
            target.touch()
            self.assertEqual(repo_path_for(target, root=root), "data/labeled/train.parquet")

    def test_repo_path_for_preserves_symlink_path_inside_root(self):
        with tempfile.TemporaryDirectory() as root_tmp, tempfile.TemporaryDirectory() as drive_tmp:
            root = Path(root_tmp)
            drive_target = Path(drive_tmp) / "unlabeled"
            drive_target.mkdir(parents=True)
            data_dir = root / "data"
            data_dir.mkdir()
            link = data_dir / "unlabeled"
            try:
                link.symlink_to(drive_target, target_is_directory=True)
            except OSError:
                self.skipTest("Symlinks not permitted in this environment")
            target = link / "dataset_01" / "train.parquet"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"ok")
            self.assertEqual(
                repo_path_for(target, root=root),
                "data/unlabeled/dataset_01/train.parquet",
            )

    def test_repo_path_for_rejects_path_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            outside = Path(tmp2) / "file.parquet"
            outside.touch()
            with self.assertRaises(ValueError):
                repo_path_for(outside, root=Path(tmp1))

    def test_get_hf_token_reads_hugging_face_hf_token_from_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("hugging_face_hf_token=hf_test_123\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(get_hf_token(env_path=env_file), "hf_test_123")

    def test_resolve_hf_repo_id_prefers_argument_then_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("HF_REPO_ID=user/from-env\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_hf_repo_id("user/from-arg", env_path=env_file), "user/from-arg")
                self.assertEqual(resolve_hf_repo_id(None, env_path=env_file), "user/from-env")
        with tempfile.TemporaryDirectory() as tmp:
            empty_env = Path(tmp) / ".env"
            empty_env.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(resolve_hf_repo_id(None, env_path=empty_env), "NLightVN/SER")

    def test_upload_file_to_hf_uses_equivalent_repo_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "data" / "labeled" / "test.parquet"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"abc")

            mock_api = MagicMock()
            with patch("src.common.hf_storage._get_api", return_value=mock_api):
                rel = upload_file_to_hf(
                    f,
                    repo_id="user/ser-data",
                    token="hf_tok",
                    root=root,
                )

            self.assertEqual(rel, "data/labeled/test.parquet")
            mock_api.create_repo.assert_called_once_with(
                repo_id="user/ser-data",
                repo_type="model",
                private=True,
                exist_ok=True,
            )
            mock_api.upload_file.assert_called_once_with(
                path_or_fileobj=str(f),
                path_in_repo="data/labeled/test.parquet",
                repo_id="user/ser-data",
                repo_type="model",
                commit_message="Upload data/labeled/test.parquet",
            )

    def test_upload_files_to_hf_uploads_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "data" / "labeled" / "train.parquet"
            p2 = root / "data" / "labeled" / "train.meta.json"
            p1.parent.mkdir(parents=True)
            p1.write_bytes(b"1")
            p2.write_text("{}", encoding="utf-8")

            mock_api = MagicMock()
            with patch("src.common.hf_storage._get_api", return_value=mock_api):
                uploaded = upload_files_to_hf(
                    [p1, p2],
                    repo_id="user/ser-data",
                    token="hf_tok",
                    root=root,
                )

            self.assertEqual(uploaded, ["data/labeled/train.parquet", "data/labeled/train.meta.json"])
            self.assertEqual(mock_api.upload_file.call_count, 2)

    def test_sync_paths_to_hf_noop_when_flag_false(self):
        args = argparse.Namespace(save_hf=False, hf_repo="user/ser-data")
        with patch("src.common.hf_storage.upload_files_to_hf") as mock_upload:
            sync_paths_to_hf(["nonexistent.parquet"], args)
            mock_upload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
