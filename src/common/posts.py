import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import HOLDOUT_FRAC, ORDER_PATH, RAW_PATH


def _is_missing(val) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    return False


def _norm_str(val) -> str:
    return "" if _is_missing(val) else str(val)


def _norm_list(val) -> list[str]:
    if _is_missing(val):
        return []
    if isinstance(val, str):
        return [val] if val else []
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if not _is_missing(x)]
    return [str(val)]


def _normalize_post(row: dict) -> dict:
    return {
        "title": _norm_str(row.get("title")),
        "body": _norm_str(row.get("body")),
        "comments": _norm_list(row.get("comments")),
        "tags": _norm_list(row.get("tags")),
    }


def load_raw_posts(path: Path | str = RAW_PATH) -> list[dict]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    elif suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]
    elif suffix == ".parquet":
        raw = pd.read_parquet(path).to_dict(orient="records")
    else:
        raise ValueError(f"Định dạng file không được hỗ trợ: {suffix}")
    return [_normalize_post(row) for row in raw]


def file_sha256(path: Path | str = RAW_PATH) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_order(path: Path | str = ORDER_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy `python -m src.dataset.prepare` trước."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_order_matches(
    order_info: dict, posts: list[dict], raw_path: Path | str = RAW_PATH
) -> None:
    n_posts = len(posts)
    if order_info.get("n") != n_posts:
        raise RuntimeError(
            f"Số bài không khớp shuffle_order.json: expected={order_info.get('n')}, actual={n_posts}"
        )
    actual_sha = file_sha256(raw_path)
    if order_info.get("raw_sha256") != actual_sha:
        raise RuntimeError(
            f"SHA256 của {raw_path} không khớp shuffle_order.json "
            f"(expected={order_info.get('raw_sha256')}, actual={actual_sha})."
        )


def get_regions(n: int) -> tuple[range, range]:
    n_test = int(n * HOLDOUT_FRAC)
    n_train = n - n_test
    return range(0, n_train), range(n_train, n)


def region_of_range(start: int, end: int, n: int) -> str:
    if not (0 <= start < end <= n):
        raise ValueError(f"Khoảng [{start}, {end}) không hợp lệ với n={n}.")
    train_range, _ = get_regions(n)
    n_train = train_range.stop
    if end <= n_train:
        return "train"
    if start >= n_train:
        return "test"
    raise ValueError(
        f"Khoảng [{start}, {end}) vắt qua ranh giới train/test (n_train={n_train})."
    )


def post_ids_in_range(order: list[int], start: int, end: int) -> list[int]:
    return order[start:end]


def pool_ids_for_region(order: list[int], region: str, n: int) -> list[int]:
    train_range, test_range = get_regions(n)
    if region == "train":
        return order[train_range.start : train_range.stop]
    if region == "test":
        return order[test_range.start : test_range.stop]
    raise ValueError(f"Region không hợp lệ: {region}")


if __name__ == "__main__":
    posts = load_raw_posts()
    print(f"Loaded {len(posts)} posts from {RAW_PATH}.")
    if posts:
        expected_keys = {"title", "body", "comments", "tags"}
        sample = posts[0]
        assert set(sample.keys()) == expected_keys
        assert isinstance(sample["title"], str) and isinstance(sample["body"], str)
        assert isinstance(sample["comments"], list) and isinstance(sample["tags"], list)
        print("Schema check OK:", {k: type(v).__name__ for k, v in sample.items()})
