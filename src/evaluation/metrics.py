from collections.abc import Mapping, Sequence

import numpy as np


def _per_query_metrics(
    labels_by_query: Mapping[int, Mapping[int, float]],
    scores_by_query: Mapping[int, Mapping[int, float]],
    ks: Sequence[int],
    relevance_threshold: float,
) -> dict[int, dict[int, dict[str, float | None]]]:
    result: dict[int, dict[int, dict[str, float | None]]] = {}
    for query_id, labels in labels_by_query.items():
        scores = scores_by_query[query_id]
        query_result: dict[int, dict[str, float | None]] = {}
        if labels:
            ranked_ids = sorted(
                labels,
                key=lambda candidate_id: (-scores[candidate_id], candidate_id),
            )
            ranked_relevance = np.asarray(
                [labels[candidate_id] for candidate_id in ranked_ids],
                dtype=float,
            )
            all_gains = np.maximum(np.asarray(list(labels.values()), dtype=float), 0.0)
            n_relevant = int(np.sum(ranked_relevance >= relevance_threshold))
        else:
            ranked_relevance = np.asarray([], dtype=float)
            all_gains = np.asarray([], dtype=float)
            n_relevant = 0

        for k in ks:
            top = ranked_relevance[:k]
            hits = int(np.sum(top >= relevance_threshold))
            discounts = np.log2(np.arange(2, len(top) + 2, dtype=float))
            dcg = float(np.sum(np.maximum(top, 0.0) / discounts))
            ideal = np.sort(all_gains)[::-1][:k]
            ideal_discounts = np.log2(np.arange(2, len(ideal) + 2, dtype=float))
            idcg = float(np.sum(ideal / ideal_discounts))
            query_result[k] = {
                "precision": hits / k,
                "recall": hits / n_relevant if n_relevant else None,
                "ndcg": dcg / idcg if idcg > 0 else 0.0,
            }
        result[query_id] = query_result
    return result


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

    if not labels_by_query:
        raise ValueError("No queries with candidates are available to evaluate.")

    for query_id, labels in labels_by_query.items():
        scores = scores_by_query[query_id]
        if set(labels) != set(scores):
            raise ValueError(f"Candidate IDs differ for query {query_id}.")

    per_query = _per_query_metrics(
        labels_by_query,
        scores_by_query,
        normalized_ks,
        relevance_threshold,
    )

    for k in normalized_ks:
        precision_values = [
            float(values[k]["precision"]) for values in per_query.values()
        ]
        recall_values = [
            float(values[k]["recall"])
            for values in per_query.values()
            if values[k]["recall"] is not None
        ]
        ndcg_values = [float(values[k]["ndcg"]) for values in per_query.values()]
        totals[k]["n_recall_queries"] = len(recall_values)
        totals[k]["precision"] = float(np.mean(precision_values))
        totals[k]["recall"] = float(np.mean(recall_values)) if recall_values else 0.0
        totals[k]["ndcg"] = float(np.mean(ndcg_values))

    return totals


def bootstrap_rankings(
    labels_by_query: Mapping[int, Mapping[int, float]],
    scores_by_system: Mapping[str, Mapping[int, Mapping[int, float]]],
    ks: Sequence[int],
    reference_system: str,
    relevance_threshold: float = 0.8,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[list[dict[str, str | int | float]], list[dict[str, str | int | float]]]:
    """Estimate query-bootstrap CIs and paired metric differences vs a reference.

    Recall is resampled from queries with at least one relevant candidate, in
    line with the denominator used by ``evaluate_rankings``.
    """
    if not scores_by_system:
        raise ValueError("At least one system is required for bootstrap evaluation.")
    if reference_system not in scores_by_system:
        raise ValueError(f"Reference system {reference_system!r} is not available.")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be a positive integer.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0 and 1.")

    normalized_ks = sorted(set(ks))
    point_metrics: dict[str, dict[int, dict[str, float | int]]] = {}
    per_system: dict[str, dict[int, dict[int, dict[str, float | None]]]] = {}
    for system, scores in scores_by_system.items():
        point_metrics[system] = evaluate_rankings(
            labels_by_query,
            scores,
            normalized_ks,
            relevance_threshold=relevance_threshold,
        )
        per_system[system] = _per_query_metrics(
            labels_by_query,
            scores,
            normalized_ks,
            relevance_threshold,
        )

    query_ids = list(labels_by_query)
    recall_query_ids = [
        query_id
        for query_id, labels in labels_by_query.items()
        if any(score >= relevance_threshold for score in labels.values())
    ]
    metric_names = ("precision", "recall", "ndcg")
    system_names = list(scores_by_system)
    reference_index = system_names.index(reference_system)
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence_level) / 2.0
    confidence_rows: list[dict[str, str | int | float]] = []
    difference_rows: list[dict[str, str | int | float]] = []

    for metric in metric_names:
        population = recall_query_ids if metric == "recall" else query_ids
        if population:
            values_by_system = {
                system: np.asarray(
                    [
                        [
                            float(per_system[system][query_id][k][metric])
                            for k in normalized_ks
                        ]
                        for query_id in population
                    ],
                    dtype=float,
                )
                for system in system_names
            }
            sample_means = np.empty(
                (n_bootstrap, len(system_names), len(normalized_ks)),
                dtype=float,
            )
            for sample_index in range(n_bootstrap):
                sampled_indices = rng.integers(0, len(population), size=len(population))
                for system_index, system in enumerate(system_names):
                    sample_means[sample_index, system_index] = np.mean(
                        values_by_system[system][sampled_indices],
                        axis=0,
                    )
        else:
            sample_means = np.full(
                (n_bootstrap, len(system_names), len(normalized_ks)),
                np.nan,
                dtype=float,
            )

        for system_index, system in enumerate(system_names):
            for k_index, k in enumerate(normalized_ks):
                if population:
                    lower, upper = np.quantile(
                        sample_means[:, system_index, k_index],
                        [alpha, 1.0 - alpha],
                    )
                else:
                    lower, upper = float("nan"), float("nan")
                confidence_rows.append(
                    {
                        "system": system,
                        "metric": metric,
                        "k": k,
                        "estimate": float(point_metrics[system][k][metric]),
                        "ci_low": float(lower),
                        "ci_high": float(upper),
                    }
                )

                if system == reference_system:
                    continue
                differences = (
                    sample_means[:, system_index, k_index]
                    - sample_means[:, reference_index, k_index]
                )
                if population:
                    delta_lower, delta_upper = np.quantile(
                        differences,
                        [alpha, 1.0 - alpha],
                    )
                else:
                    delta_lower, delta_upper = float("nan"), float("nan")
                difference_rows.append(
                    {
                        "system": system,
                        "reference": reference_system,
                        "metric": metric,
                        "k": k,
                        "estimate": float(
                            point_metrics[system][k][metric]
                            - point_metrics[reference_system][k][metric]
                        ),
                        "ci_low": float(delta_lower),
                        "ci_high": float(delta_upper),
                    }
                )

    return confidence_rows, difference_rows
