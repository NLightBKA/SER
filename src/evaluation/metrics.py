from collections.abc import Mapping, Sequence

import numpy as np


def evaluate_rankings(
    labels_by_query: Mapping[int, Mapping[int, float]],
    scores_by_query: Mapping[int, Mapping[int, float]],
    ks: Sequence[int],
    relevance_threshold: float = 0.8,
) -> dict[int, dict[str, float | int]]:
    """Compute macro Precision, Recall, and graded NDCG at each K.

    Recall is averaged over queries with at least one relevant candidate.
    Precision uses K as its denominator, even when a query has fewer than K
    candidates. NDCG uses the teacher score directly as its gain.
    """
    normalized_ks = sorted(set(ks))
    if not normalized_ks or any(k <= 0 for k in normalized_ks):
        raise ValueError("K values must be positive integers.")
    if set(labels_by_query) != set(scores_by_query):
        raise ValueError("Labels and ranking scores must contain the same queries.")

    totals: dict[int, dict[str, float | int]] = {
        k: {
            "n_queries": len(labels_by_query),
            "n_recall_queries": 0,
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
        }
        for k in normalized_ks
    }
    recall_sums = {k: 0.0 for k in normalized_ks}
    ndcg_sums = {k: 0.0 for k in normalized_ks}

    if not labels_by_query:
        raise ValueError("No queries with candidates are available to evaluate.")

    for query_id, labels in labels_by_query.items():
        scores = scores_by_query[query_id]
        if set(labels) != set(scores):
            raise ValueError(f"Candidate IDs differ for query {query_id}.")
        if not labels:
            continue

        ranked_ids = sorted(labels, key=lambda candidate_id: (-scores[candidate_id], candidate_id))
        ranked_relevance = np.asarray([labels[candidate_id] for candidate_id in ranked_ids], dtype=float)
        all_gains = np.maximum(np.asarray(list(labels.values()), dtype=float), 0.0)
        n_relevant = int(np.sum(ranked_relevance >= relevance_threshold))

        for k in normalized_ks:
            top = ranked_relevance[:k]
            hits = int(np.sum(top >= relevance_threshold))
            totals[k]["precision"] = float(totals[k]["precision"]) + hits / k

            if n_relevant:
                recall_sums[k] += hits / n_relevant
                totals[k]["n_recall_queries"] = int(totals[k]["n_recall_queries"]) + 1

            discounts = np.log2(np.arange(2, len(top) + 2, dtype=float))
            dcg = float(np.sum(np.maximum(top, 0.0) / discounts))
            ideal = np.sort(all_gains)[::-1][:k]
            ideal_discounts = np.log2(np.arange(2, len(ideal) + 2, dtype=float))
            idcg = float(np.sum(ideal / ideal_discounts))
            ndcg_sums[k] += dcg / idcg if idcg > 0 else 0.0

    for k in normalized_ks:
        totals[k]["precision"] = float(totals[k]["precision"]) / len(labels_by_query)
        n_recall_queries = int(totals[k]["n_recall_queries"])
        totals[k]["recall"] = recall_sums[k] / n_recall_queries if n_recall_queries else 0.0
        totals[k]["ndcg"] = ndcg_sums[k] / len(labels_by_query)

    return totals
