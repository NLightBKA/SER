import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder

from src.common.posts import load_raw_posts
from src.common.text import teacher_text
from src.config import CE_BATCH, CE_MODEL, RAW_PATH


def _predict_sorted(ce: CrossEncoder, pairs: list[tuple[str, str]]) -> np.ndarray:
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    preds = ce.predict(
        [pairs[i] for i in order],
        batch_size=CE_BATCH,
        show_progress_bar=True,
        activation_fn=torch.nn.Identity(),
    )
    out = np.empty(len(pairs), dtype=float)
    for rank, orig_i in enumerate(order):
        out[orig_i] = float(preds[rank])
    return out


def _print_histogram(scores: np.ndarray, bins: int = 10) -> None:
    counts, edges = np.histogram(scores, bins=bins)
    max_c = max(counts) if len(counts) else 1
    print("\nPhân phối điểm CE (logit):")
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * max(1, int(round(30 * c / max_c))) if c > 0 else ""
        print(f"  [{lo:7.3f}, {hi:7.3f}): {c:>6}  {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm các cặp bằng cross-encoder.")
    parser.add_argument("csv_path", type=Path, help="Đường dẫn tới file pairs_S_E.csv")
    parser.add_argument("--force", action="store_true", help="Chấm lại dù đã có cột score.")
    args = parser.parse_args()

    csv_path: Path = args.csv_path
    df = pd.read_csv(csv_path)
    if "score" in df.columns and df["score"].notna().any() and not args.force:
        print(f"{csv_path} đã có điểm score. Dùng --force nếu muốn chấm lại.")
        return

    posts = load_raw_posts(RAW_PATH)
    unique_ids = set(df["id1"].astype(int)).union(df["id2"].astype(int))
    t_texts = {pid: teacher_text(posts[pid]) for pid in unique_ids}

    pairs_ab = [(t_texts[int(a)], t_texts[int(b)]) for a, b in zip(df["id1"], df["id2"])]
    pairs_ba = [(b, a) for a, b in pairs_ab]

    print(f"Loading CrossEncoder: {CE_MODEL} ({len(pairs_ab)} cặp, 2 chiều)...")
    ce = CrossEncoder(CE_MODEL, max_length=512, activation_fn=torch.nn.Identity())
    s_ab = _predict_sorted(ce, pairs_ab)
    s_ba = _predict_sorted(ce, pairs_ba)
    scores = (s_ab + s_ba) / 2.0

    df["score"] = scores
    tmp_path = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)

    meta_path = csv_path.with_suffix(".meta.json")
    meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.update({
        "scored": True,
        "ce_model": CE_MODEL,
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
