import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime

import torch
from sentence_transformers import SentenceTransformer

from src.common.posts import (
    check_order_matches,
    load_order,
    load_raw_posts,
    pool_ids_for_region,
    post_ids_in_range,
    region_of_range,
)
from src.common.text import teacher_text, with_prefix
from src.config import (
    BASE_MODEL,
    DENSE_MID_RANGE,
    EMBED_BATCH,
    MAX_SEQ_LENGTH,
    N_DENSE,
    N_DENSE_MID,
    N_RANDOM,
    N_TAG,
    PAIRS_DIR,
    RAW_PATH,
    SEED,
    TAG_MAX_DF_FRAC,
)
from src.dataset.tags import build_tag_index, compute_idf, get_tag_counts, tag_candidates

_SRC_ORDER = {"dense": 0, "dense_mid": 1, "tag": 2, "random": 3}


def _dense_top_k(
    q_ids: list[int],
    pool: list[int],
    pool_pos: dict[int, int],
    pool_embs: torch.Tensor,
    k_top: int,
) -> list[list[int]]:
    if k_top <= 0:
        return [[] for _ in q_ids]
    results: list[list[int]] = []
    chunk_size = 1024
    for i in range(0, len(q_ids), chunk_size):
        q_chunk = q_ids[i : i + chunk_size]
        q_idx = [pool_pos[qid] for qid in q_chunk]
        sim = pool_embs[q_idx] @ pool_embs.T
        rows = torch.arange(len(q_chunk), device=sim.device)
        cols = torch.tensor(q_idx, device=sim.device)
        sim[rows, cols] = float("-inf")
        _, topk_idx = torch.topk(sim, k=k_top, dim=1)
        for row_idx in topk_idx.cpu().tolist():
            results.append([pool[idx] for idx in row_idx])
    return results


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh cặp câu hỏi cho khoảng [start, end).")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n-dense", type=int, default=N_DENSE)
    parser.add_argument("--n-dense-mid", type=int, default=N_DENSE_MID)
    parser.add_argument("--n-tag", type=int, default=N_TAG)
    parser.add_argument("--n-random", type=int, default=N_RANDOM)
    args = parser.parse_args()

    posts = load_raw_posts(RAW_PATH)
    order_info = load_order()
    check_order_matches(order_info, posts, RAW_PATH)

    n = len(posts)
    order = order_info["order"]
    region = region_of_range(args.start, args.end, n)
    q_ids = post_ids_in_range(order, args.start, args.end)
    pool = pool_ids_for_region(order, region, n)

    out_csv = PAIRS_DIR / f"pairs_{args.start}_{args.end}.csv"
    out_meta = PAIRS_DIR / f"pairs_{args.start}_{args.end}.meta.json"
    if out_csv.exists() and not args.overwrite:
        print(f"{out_csv} đã tồn tại. Dùng --overwrite nếu muốn ghi đè.")
        return

    rng = random.Random(f"{SEED}-{args.start}-{args.end}")

    t_texts = {pid: teacher_text(posts[pid]) for pid in pool}
    pool_inputs = [with_prefix(t_texts[pid]) for pid in pool]
    print(f"Encoding {len(pool)} bài trong vùng '{region}' bằng {BASE_MODEL}...")
    model = SentenceTransformer(BASE_MODEL)
    model.max_seq_length = MAX_SEQ_LENGTH
    pool_embs = model.encode(
        pool_inputs,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_tensor=True,
    )

    pool_pos = {pid: idx for idx, pid in enumerate(pool)}
    k_top = min(max(DENSE_MID_RANGE[1], args.n_dense), max(0, len(pool) - 1))
    dense_ranked = _dense_top_k(q_ids, pool, pool_pos, pool_embs, k_top)

    tag_counts = get_tag_counts([posts[pid] for pid in pool])
    idf = compute_idf(tag_counts, len(pool))
    tag_index = build_tag_index(posts, pool)
    max_df = max(10, TAG_MAX_DF_FRAC * len(pool))

    pair_map: dict[tuple[int, int], tuple[int, int, set[str]]] = {}
    mid_lo, mid_hi = DENSE_MID_RANGE

    for q_id, ranked in zip(q_ids, dense_ranked):
        dense_cands = ranked[: args.n_dense]
        dense_set = set(dense_cands)
        mid_pool = [pid for pid in ranked[mid_lo:mid_hi] if pid not in dense_set]
        mid_cands = rng.sample(mid_pool, min(args.n_dense_mid, len(mid_pool)))
        tag_cands = tag_candidates(q_id, posts, tag_index, idf, max_df, args.n_tag, rng)
        rand_cands = _random_partners(q_id, pool, args.n_random, rng)

        groups = [
            ("dense", dense_cands),
            ("dense_mid", mid_cands),
            ("tag", tag_cands),
            ("random", rand_cands),
        ]
        for src, cands in groups:
            for partner in cands:
                if partner == q_id or t_texts[q_id] == t_texts[partner]:
                    continue
                key = (min(q_id, partner), max(q_id, partner))
                if key not in pair_map:
                    pair_map[key] = (q_id, partner, {src})
                else:
                    pair_map[key][2].add(src)

    rows = [
        (id1, id2, "+".join(sorted(srcs, key=lambda s: _SRC_ORDER[s])), "")
        for id1, id2, srcs in pair_map.values()
    ]
    rng.shuffle(rows)

    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id1", "id2", "source", "score"])
        writer.writerows(rows)

    source_counts = dict(Counter(r[2] for r in rows))
    meta = {
        "start": args.start,
        "end": args.end,
        "region": region,
        "seed": SEED,
        "n_posts": n,
        "n_pairs": len(rows),
        "per_query": {
            "dense": args.n_dense,
            "dense_mid": args.n_dense_mid,
            "tag": args.n_tag,
            "random": args.n_random,
        },
        "source_counts": source_counts,
        "scored": False,
        "teacher_model": None,
        "created": datetime.now().isoformat(),
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Region: {region} | Queries: {len(q_ids)} | Pairs: {len(rows)}")
    print(f"Source counts: {source_counts}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
