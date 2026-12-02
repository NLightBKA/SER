import math
import random
from collections import Counter, defaultdict


def get_tag_counts(data: list[dict]) -> dict[str, int]:
    counter = Counter()
    for post in data:
        counter.update(set(post.get("tags", [])))
    return dict(counter.most_common())


def compute_idf(tag_counts: dict[str, int], n_posts: int) -> dict[str, float]:
    return {
        tag: math.log(n_posts / count)
        for tag, count in tag_counts.items()
        if count > 0
    }


def pair_similarity(tags_a: list[str], tags_b: list[str], idf: dict[str, float]) -> float:
    shared = set(tags_a) & set(tags_b)
    return sum(idf.get(t, 0.0) for t in shared)


def build_tag_index(posts: list[dict], pool_ids: list[int]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = defaultdict(list)
    for pid in pool_ids:
        for tag in set(posts[pid].get("tags", [])):
            index[tag].append(pid)
    return dict(index)


def tag_candidates(
    q_id: int,
    posts: list[dict],
    tag_index: dict[str, list[int]],
    idf: dict[str, float],
    max_df: float,
    k: int,
    rng: random.Random,
) -> list[int]:
    if k <= 0:
        return []
    tags_q = posts[q_id].get("tags", [])
    rare_tags = [t for t in set(tags_q) if 0 < len(tag_index.get(t, [])) <= max_df]
    if not rare_tags:
        return []

    cand_set: set[int] = set()
    for tag in rare_tags:
        cand_set.update(tag_index[tag])
    cand_set.discard(q_id)
    if not cand_set:
        return []

    cands = list(cand_set)
    rng.shuffle(cands)
    cands.sort(
        key=lambda cid: pair_similarity(tags_q, posts[cid].get("tags", []), idf),
        reverse=True,
    )
    return cands[:k]
