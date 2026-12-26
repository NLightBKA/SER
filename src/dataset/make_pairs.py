import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.common.datasets import (
    create_next_unlabeled_dataset_dir,
    dataset_region_path,
    normalize_dataset_id,
)
from src.common.hf_storage import add_hf_args, sync_paths_to_hf
from src.common.posts import (
    check_order_matches,
    get_regions,
    load_order,
    load_raw_posts,
    pool_ids_for_region,
    post_ids_in_range,
    read_pairs_df,
    region_of_range,
    write_pairs_df,
)
from src.common.text import teacher_text, with_prefix
from src.config import (
    BASE_MODEL,
    DENSE_MID_RANGE,
    EMBED_BATCH,
    MAKE_CHUNK_SIZE,
    MAX_SEQ_LENGTH,
    N_DENSE,
    N_DENSE_MID,
    N_FAR,
    N_RANDOM,
    N_TAG,
    RAW_PATH,
    SEED,
    TAG_MAX_DF_FRAC,
    UNLABELED_DIR,
)
from src.dataset.tags import build_tag_index, compute_idf, get_tag_counts, tag_candidates

_SRC_ORDER = {"dense": 0, "dense_mid": 1, "tag": 2, "random": 3, "far": 4}


def _dense_candidates(
    q_ids: list[int],
    pool: list[int],
    pool_pos: dict[int, int],
    pool_embs: torch.Tensor,
    k_top: int,
    k_far: int,
) -> tuple[list[list[int]], list[list[int]]]:
    if k_top <= 0 and k_far <= 0:
        empty = [[] for _ in q_ids]
        return empty, empty

    top_results: list[list[int]] = []
    far_results: list[list[int]] = []
    for i in range(0, len(q_ids), 1024):
        q_chunk = q_ids[i : i + 1024]
        q_idx = [pool_pos[qid] for qid in q_chunk]
        sim = pool_embs[q_idx] @ pool_embs.T
        rows = torch.arange(len(q_chunk), device=sim.device)
        cols = torch.tensor(q_idx, device=sim.device)
        sim[rows, cols] = float("-inf")
        if k_top > 0:
            _, topk_idx = torch.topk(sim, k=k_top, dim=1)
            top_results.extend(
                [[pool[idx] for idx in row_idx] for row_idx in topk_idx.cpu().tolist()]
            )
        else:
            top_results.extend([[] for _ in q_chunk])

        if k_far > 0:
            sim[rows, cols] = float("inf")
            _, far_idx = torch.topk(sim, k=k_far, dim=1, largest=False)
            far_results.extend(
                [[pool[idx] for idx in row_idx] for row_idx in far_idx.cpu().tolist()]
            )
        else:
            far_results.extend([[] for _ in q_chunk])
    return top_results, far_results


def _random_partners(q_id: int, pool: list[int], k: int, rng: random.Random) -> list[int]:
    n_pick = min(k, len(pool) - 1)
    picked: list[int] = []
    seen = {q_id}
    while len(picked) < n_pick:
        cand = pool[rng.randrange(len(pool))]
        if cand not in seen:
            seen.add(cand)
            picked.append(cand)
    return picked


def _load_existing_pairs(out_path: Path, overwrite: bool) -> dict[tuple[int, int], list]:
    pair_map: dict[tuple[int, int], list] = {}
    if out_path.exists() and not overwrite:
        old_df = read_pairs_df(out_path)
        for r in old_df.itertuples(index=False):
            a, b = int(r.id1), int(r.id2)
            key = (min(a, b), max(a, b))
            srcs = set(str(r.source).split("+")) if r.source else set()
            pair_map[key] = [a, b, srcs, r.score, str(r.region)]
        print(f"Đã tải {len(pair_map)} cặp hiện có từ {out_path} để gộp thêm.")
    return pair_map


def _save_region_pairs(
    pair_map: dict[tuple[int, int], list],
    out_path: Path,
    region: str,
    dataset_id: str,
    n_posts: int,
    args: argparse.Namespace,
) -> None:
    rows = [
        (id1, id2, "+".join(sorted(srcs, key=lambda s: _SRC_ORDER.get(s, 99))), score, reg)
        for id1, id2, srcs, score, reg in pair_map.values()
    ]
    random.Random(f"{SEED}-{region}").shuffle(rows)
    df = pd.DataFrame(rows, columns=["id1", "id2", "source", "score", "region"])
    write_pairs_df(df, out_path)

    meta = {
        "dataset_id": dataset_id,
        "region": region,
        "n_posts": n_posts,
        "n_pairs": len(df),
        "source_counts": dict(Counter(df["source"])),
        "per_query": {
            "dense": args.n_dense,
            "dense_mid": args.n_dense_mid,
            "tag": args.n_tag,
            "random": args.n_random,
            "far": args.n_far,
        },
        "scored": bool(df["score"].notna().all()) if len(df) else False,
        "n_scored": int(df["score"].notna().sum()),
        "teacher_model": None,
        "updated": datetime.now().isoformat(),
    }
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    sync_paths_to_hf([out_path, out_path.with_suffix(".meta.json")], args)


def _build_region_pairs(
    posts: list[dict],
    order: list[int],
    region: str,
    dataset_id: str,
    start: int,
    end: int,
    args: argparse.Namespace,
    model: SentenceTransformer,
    out_path: Path,
) -> int:
    n = len(posts)
    q_ids = post_ids_in_range(order, start, end)
    pool = pool_ids_for_region(order, region, n)
    if len(pool) < 2:
        return 0

    pair_map = _load_existing_pairs(out_path, args.overwrite)
    t_texts = {pid: teacher_text(posts[pid]) for pid in pool}
    pool_inputs = [with_prefix(t_texts[pid]) for pid in pool]
    print(f"Encoding {len(pool)} bài vùng '{region}' cho [{start}, {end}) bằng {BASE_MODEL}...")
    pool_embs = model.encode(
        pool_inputs,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_tensor=True,
    )

    pool_pos = {pid: idx for idx, pid in enumerate(pool)}
    k_top = min(max(DENSE_MID_RANGE[1], args.n_dense), len(pool) - 1)
    k_far = min(args.n_far, len(pool) - 1)
    tag_counts = get_tag_counts([posts[pid] for pid in pool])
    idf = compute_idf(tag_counts, len(pool))
    tag_index = build_tag_index(posts, pool)
    max_df = max(10, TAG_MAX_DF_FRAC * len(pool))
    mid_lo, mid_hi = DENSE_MID_RANGE

    for offset in range(0, len(q_ids), args.chunk_size):
        q_chunk = q_ids[offset : offset + args.chunk_size]
        rng = random.Random(f"{SEED}-{start + offset}-{start + offset + len(q_chunk)}")
        dense_ranked, far_ranked = _dense_candidates(
            q_chunk, pool, pool_pos, pool_embs, k_top, k_far
        )

        for q_id, ranked, far_cands in zip(q_chunk, dense_ranked, far_ranked):
            dense_cands = ranked[: args.n_dense]
            dense_set = set(dense_cands)
            mid_pool = [pid for pid in ranked[mid_lo:mid_hi] if pid not in dense_set]
            mid_cands = rng.sample(mid_pool, min(args.n_dense_mid, len(mid_pool)))
            tag_cands = tag_candidates(q_id, posts, tag_index, idf, max_df, args.n_tag, rng)
            rand_cands = _random_partners(q_id, pool, args.n_random, rng)

            for src, cands in (
                ("dense", dense_cands),
                ("dense_mid", mid_cands),
                ("tag", tag_cands),
                ("random", rand_cands),
                ("far", far_cands),
            ):
                for partner in cands:
                    if partner == q_id or t_texts[q_id] == t_texts[partner]:
                        continue
                    key = (min(q_id, partner), max(q_id, partner))
                    if key not in pair_map:
                        pair_map[key] = [q_id, partner, {src}, np.nan, region]
                    else:
                        pair_map[key][2].add(src)

        _save_region_pairs(pair_map, out_path, region, dataset_id, n, args)
        print(f"  Checkpoint vùng '{region}' [{start + offset}, {start + offset + len(q_chunk)}): {len(pair_map)} cặp -> {out_path}")

    return len(pair_map)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sinh cặp câu hỏi theo lô và lưu vào data/unlabeled/dataset_<id>/{train,test}.parquet."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="ID dataset để ghi tiếp/gộp thêm (vd: dataset_01 hoặc 01). Mặc định tạo dataset_<id> mới.",
    )
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=MAKE_CHUNK_SIZE)
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè lại từ đầu thay vì gộp với file hiện có.")
    parser.add_argument("--n-dense", type=int, default=N_DENSE)
    parser.add_argument("--n-dense-mid", type=int, default=N_DENSE_MID)
    parser.add_argument("--n-tag", type=int, default=N_TAG)
    parser.add_argument("--n-random", type=int, default=N_RANDOM)
    parser.add_argument("--n-far", type=int, default=N_FAR, help=f"Số ứng viên xa nhất theo cosine E5 mỗi query (mặc định {N_FAR}, 0 = tắt).")
    add_hf_args(parser)
    args = parser.parse_args()

    if (args.start is None) != (args.end is None):
        raise ValueError("Cần truyền cả --start và --end, hoặc bỏ trống cả hai để chạy toàn bộ.")
    if args.n_far < 0:
        raise ValueError("--n-far phải >= 0.")

    posts = load_raw_posts(RAW_PATH)
    order_info = load_order()
    check_order_matches(order_info, posts, RAW_PATH)

    n = len(posts)
    order = order_info["order"]
    if args.start is not None:
        jobs = [(region_of_range(args.start, args.end, n), args.start, args.end)]
    else:
        train_r, test_r = get_regions(n)
        jobs = [("train", train_r.start, train_r.stop), ("test", test_r.start, test_r.stop)]

    if args.dataset:
        dataset_id = normalize_dataset_id(args.dataset)
        dataset_dir = UNLABELED_DIR / dataset_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        print(f"Dùng thư mục dataset hiện có: {dataset_dir}")
    else:
        dataset_id, dataset_dir = create_next_unlabeled_dataset_dir()
        print(f"Tạo dataset mới: {dataset_dir}")

    model = SentenceTransformer(BASE_MODEL)
    model.max_seq_length = MAX_SEQ_LENGTH
    if torch.cuda.is_available():
        model.half()

    for region, s, e in jobs:
        out_path = dataset_region_path(UNLABELED_DIR, dataset_id, region)
        count = _build_region_pairs(posts, order, region, dataset_id, s, e, args, model, out_path)
        print(f"Hoàn tất {dataset_id} vùng '{region}': {count} cặp lưu tại {out_path}")


if __name__ == "__main__":
    main()
