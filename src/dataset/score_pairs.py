import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.common.posts import load_raw_posts, read_pairs_df, write_pairs_df
from src.common.text import teacher_text
from src.config import LABELED_PATH, RAW_PATH, SCORE_CHUNK_SIZE, TEACHER_BATCH, TEACHER_MODEL


def _print_histogram(scores: np.ndarray, bins: int = 10) -> None:
    counts, edges = np.histogram(scores, bins=bins)
    max_c = max(counts) if len(counts) else 1
    print("\nPhân phối điểm teacher (cosine):")
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * max(1, int(round(30 * c / max_c))) if c > 0 else ""
        print(f"  [{lo:7.3f}, {hi:7.3f}): {c:>6}  {bar}")


def _update_meta(df: pd.DataFrame, labeled_path: Path) -> dict:
    all_scores = df["score"].dropna().to_numpy(dtype=float)
    meta_path = labeled_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.pop("ce_model", None)
    meta.update({
        "scored": bool(df["score"].notna().all()),
        "n_scored": int(df["score"].notna().sum()),
        "teacher_model": TEACHER_MODEL,
        "score_min": float(np.min(all_scores)),
        "score_max": float(np.max(all_scores)),
        "score_mean": float(np.mean(all_scores)),
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm theo lô các cặp chưa có score bằng teacher embedding model.")
    parser.add_argument("labeled_path", type=Path, nargs="?", default=LABELED_PATH, help="Đường dẫn tới file labeled.parquet")
    parser.add_argument("--chunk-size", type=int, default=SCORE_CHUNK_SIZE, help="Số cặp mỗi lô lưu checkpoint.")
    parser.add_argument("--force", action="store_true", help="Chấm lại toàn bộ dù đã có cột score.")
    args = parser.parse_args()

    labeled_path: Path = args.labeled_path
    df = read_pairs_df(labeled_path)
    todo_idx = np.arange(len(df)) if args.force else np.flatnonzero(df["score"].isna().to_numpy())
    if len(todo_idx) == 0:
        print(f"Tất cả {len(df)} cặp trong {labeled_path} đã có điểm score. Dùng --force nếu muốn chấm lại.")
        return
    todo_idx = todo_idx[np.lexsort((df["id2"].to_numpy()[todo_idx], df["id1"].to_numpy()[todo_idx]))]

    posts = load_raw_posts(RAW_PATH)
    print(f"Loading teacher model: {TEACHER_MODEL} ({len(todo_idx)}/{len(df)} cặp cần chấm, chunk={args.chunk_size})...")
    model = SentenceTransformer(TEACHER_MODEL)
    model.max_seq_length = 512
    if torch.cuda.is_available():
        model.half()

    emb_cache: dict[int, np.ndarray] = {}
    score_col = df.columns.get_loc("score")

    for i in range(0, len(todo_idx), args.chunk_size):
        chunk_rows = todo_idx[i : i + args.chunk_size]
        sub = df.iloc[chunk_rows]
        needed = sorted((set(sub["id1"].astype(int)).union(sub["id2"].astype(int))) - emb_cache.keys())
        if needed:
            texts = [teacher_text(posts[pid]) for pid in needed]
            new_embs = model.encode(
                texts,
                batch_size=TEACHER_BATCH,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
            for pid, vec in zip(needed, new_embs):
                emb_cache[pid] = vec

        e1 = np.vstack([emb_cache[int(a)] for a in sub["id1"]]).astype(np.float32)
        e2 = np.vstack([emb_cache[int(b)] for b in sub["id2"]]).astype(np.float32)
        df.iloc[chunk_rows, score_col] = np.sum(e1 * e2, axis=1).astype(float)

        write_pairs_df(df, labeled_path)
        meta = _update_meta(df, labeled_path)
        print(f"  Checkpoint lô {i // args.chunk_size + 1}: {meta['n_scored']}/{len(df)} cặp đã chấm")

    print(f"Đã cập nhật điểm vào {labeled_path}")
    _print_histogram(df["score"].dropna().to_numpy(dtype=float))


if __name__ == "__main__":
    main()
