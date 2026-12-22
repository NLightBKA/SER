import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sentence_transformers import SentenceTransformer

from src.common.datasets import (
    dataset_region_path,
    normalize_dataset_id,
    resolve_latest_dataset_id,
)
from src.common.posts import load_raw_posts, read_pairs_df
from src.common.text import student_text, with_prefix
from src.config import BASE_MODEL, EMBED_BATCH, LABELED_DIR, MAX_SEQ_LENGTH, OUTPUT_DIR, RAW_PATH


def eval_model(
    model_ref: str,
    df: pd.DataFrame,
    posts: list[dict],
    include_comments: bool,
) -> float:
    unique_ids = sorted(set(df["id1"].astype(int)).union(df["id2"].astype(int)))
    id_to_pos = {pid: idx for idx, pid in enumerate(unique_ids)}
    texts = [
        with_prefix(student_text(posts[pid], include_comments=include_comments))
        for pid in unique_ids
    ]

    model = SentenceTransformer(model_ref)
    model.max_seq_length = MAX_SEQ_LENGTH
    if torch.cuda.is_available():
        model.half()
    embs = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    idx1 = [id_to_pos[int(a)] for a in df["id1"]]
    idx2 = [id_to_pos[int(b)] for b in df["id2"]]
    cos_sims = np.sum(embs[idx1].astype(np.float32) * embs[idx2].astype(np.float32), axis=1)
    rho, _ = spearmanr(cos_sims, df["score"].to_numpy(dtype=float))
    return float(rho)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Spearman correlation on the selected pair region.")
    parser.add_argument("--dataset", type=str, default=None, help="ID dataset trong data/labeled/ (mặc định: mới nhất).")
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--region", choices=["test", "train", "all"], default="test")
    parser.add_argument("--attempts", nargs="*", default=[])
    args = parser.parse_args()

    eval_data = args.eval_data
    if eval_data is None:
        dataset_id = (
            normalize_dataset_id(args.dataset)
            if args.dataset
            else resolve_latest_dataset_id(LABELED_DIR)
        )
        eval_data = dataset_region_path(LABELED_DIR, dataset_id, "test")

    df = read_pairs_df(eval_data)
    if "region" in df.columns and args.region != "all":
        df = df[df["region"] == args.region]
    if len(df) == 0:
        raise ValueError(f"Không có cặp nào để đánh giá (region={args.region}) trong {eval_data}.")
    if df["score"].isna().any():
        raise ValueError(f"{eval_data} có giá trị NaN trong cột score.")

    posts = load_raw_posts(RAW_PATH)
    systems: list[tuple[str, str, bool]] = [(f"baseline ({BASE_MODEL})", BASE_MODEL, True)]

    for att in args.attempts:
        att_dir = OUTPUT_DIR / att
        log_path = att_dir / "log.json"
        inc_comments = True
        if log_path.exists():
            with open(log_path, encoding="utf-8") as f:
                inc_comments = bool(json.load(f).get("include_comments", True))
        systems.append((att, str(att_dir / "model"), inc_comments))

    n_pairs = len(df)
    print(f"\nEval file: {eval_data} (region={args.region}, n_pairs={n_pairs})")
    print(f"{'System':<42} | {'Spearman':>8} | {'n_pairs':>7}")
    print("-" * 64)
    for name, model_ref, inc_comments in systems:
        rho = eval_model(model_ref, df, posts, inc_comments)
        print(f"{name:<42} | {rho:>8.4f} | {n_pairs:>7}")


if __name__ == "__main__":
    main()
