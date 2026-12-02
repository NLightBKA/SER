import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.common.posts import load_raw_posts
from src.common.text import teacher_text
from src.config import RAW_PATH, TEACHER_BATCH, TEACHER_MODEL


def _print_histogram(scores: np.ndarray, bins: int = 10) -> None:
    counts, edges = np.histogram(scores, bins=bins)
    max_c = max(counts) if len(counts) else 1
    print("\nPhân phối điểm teacher (cosine):")
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * max(1, int(round(30 * c / max_c))) if c > 0 else ""
        print(f"  [{lo:7.3f}, {hi:7.3f}): {c:>6}  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm các cặp bằng teacher embedding model.")
    parser.add_argument("csv_path", type=Path, help="Đường dẫn tới file pairs_S_E.csv")
    parser.add_argument("--force", action="store_true", help="Chấm lại dù đã có cột score.")
    args = parser.parse_args()

    csv_path: Path = args.csv_path
    df = pd.read_csv(csv_path)
    if "score" in df.columns and df["score"].notna().any() and not args.force:
        print(f"{csv_path} đã có điểm score. Dùng --force nếu muốn chấm lại.")
        return

    posts = load_raw_posts(RAW_PATH)
    unique_ids = sorted(set(df["id1"].astype(int)).union(df["id2"].astype(int)))
    id_to_pos = {pid: idx for idx, pid in enumerate(unique_ids)}
    texts = [teacher_text(posts[pid]) for pid in unique_ids]

    print(f"Loading teacher model: {TEACHER_MODEL} ({len(unique_ids)} bài, {len(df)} cặp)...")
    model = SentenceTransformer(TEACHER_MODEL)
    model.max_seq_length = 512
    embs = model.encode(
        texts,
        batch_size=TEACHER_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    idx1 = [id_to_pos[int(a)] for a in df["id1"]]
    idx2 = [id_to_pos[int(b)] for b in df["id2"]]
    scores = np.sum(embs[idx1] * embs[idx2], axis=1).astype(float)

    df["score"] = scores
    tmp_path = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)

    meta_path = csv_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.pop("ce_model", None)
    meta.update({
        "scored": True,
        "teacher_model": TEACHER_MODEL,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Đã cập nhật điểm vào {csv_path}")
    _print_histogram(scores)


if __name__ == "__main__":
    main()
