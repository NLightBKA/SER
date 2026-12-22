import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.datasets import (
    dataset_region_path,
    normalize_dataset_id,
    resolve_latest_dataset_id,
)
from src.common.posts import load_raw_posts, read_pairs_df
from src.config import BASE_MODEL, LABELED_DIR, OUTPUT_DIR, RAW_PATH, SEED
from src.evaluation.metrics import bootstrap_rankings, evaluate_rankings
from src.evaluation.retrieval import (
    bm25_candidate_scores,
    build_candidate_graph,
    dense_candidate_scores,
    random_candidate_scores,
)


def _attempt_config(attempt: str) -> tuple[str, bool]:
    attempt_dir = OUTPUT_DIR / attempt
    model_path = attempt_dir / "model"
    if not model_path.exists():
        raise FileNotFoundError(f"Model for {attempt} not found at {model_path}.")

    include_comments = True
    log_path = attempt_dir / "log.json"
    if log_path.exists():
        with open(log_path, encoding="utf-8") as file:
            include_comments = bool(json.load(file).get("include_comments", True))
    return str(model_path), include_comments


def _format_row(name: str, metrics: dict[int, dict[str, float | int]], ks: list[int]) -> dict:
    row: dict[str, str | int | float] = {"system": name}
    for metric_name in ("precision", "recall", "ndcg"):
        for k in ks:
            row[f"{metric_name}@{k}"] = float(metrics[k][metric_name])
    row["n_queries"] = int(metrics[ks[0]]["n_queries"])
    row["n_recall_queries"] = int(metrics[ks[0]]["n_recall_queries"])
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval with Precision@K, Recall@K, and NDCG@K."
    )
    parser.add_argument("--dataset", type=str, default=None, help="ID dataset trong data/labeled/ (mặc định: mới nhất).")
    parser.add_argument("--eval-data", type=Path, default=None)
    parser.add_argument("--region", choices=["test", "train", "all"], default="test")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--relevance-threshold", type=float, default=0.8)
    parser.add_argument("--attempts", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, help="Optional CSV path for the metric table.")
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Number of query-level bootstrap samples; use 0 to disable.",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for percentile bootstrap intervals.",
    )
    parser.add_argument(
        "--bootstrap-output",
        type=Path,
        help="Optional CSV path for metric intervals and paired differences.",
    )
    args = parser.parse_args()

    if not args.k or any(k <= 0 for k in args.k):
        raise ValueError("All K values must be positive integers.")
    if args.bootstrap_samples < 0:
        raise ValueError("--bootstrap-samples must be zero or a positive integer.")
    if not 0.0 < args.confidence_level < 1.0:
        raise ValueError("--confidence-level must be between 0 and 1.")
    if args.bootstrap_output and args.bootstrap_samples == 0:
        raise ValueError("--bootstrap-output requires --bootstrap-samples greater than zero.")

    eval_data = args.eval_data
    if eval_data is None:
        dataset_id = (
            normalize_dataset_id(args.dataset)
            if args.dataset
            else resolve_latest_dataset_id(LABELED_DIR)
        )
        eval_data = dataset_region_path(LABELED_DIR, dataset_id, "test")

    pairs = read_pairs_df(eval_data)
    graph = build_candidate_graph(pairs, region=args.region)
    posts = load_raw_posts(RAW_PATH)

    results: list[dict] = []
    ranking_scores_by_system: dict[str, dict[int, dict[int, float]]] = {}

    def add_result(name: str, ranking_scores: dict[int, dict[int, float]]) -> None:
        ranking_scores_by_system[name] = ranking_scores
        metrics = evaluate_rankings(
            graph,
            ranking_scores,
            args.k,
            relevance_threshold=args.relevance_threshold,
        )
        results.append(_format_row(name, metrics, sorted(set(args.k))))

    print(
        f"Eval file: {eval_data} (region={args.region}, "
        f"queries={len(graph)}, relevance score >= {args.relevance_threshold})"
    )
    print("Candidate pool: observed labeled pairs only; pairs are treated as bidirectional.")

    add_result(
        f"BM25 (title/body)",
        bm25_candidate_scores(graph, posts, include_comments=False),
    )
    add_result("Random", random_candidate_scores(graph, seed=args.seed))
    add_result(
        f"E5 base ({BASE_MODEL})",
        dense_candidate_scores(BASE_MODEL, graph, posts, include_comments=True),
    )

    for attempt in args.attempts:
        model_ref, include_comments = _attempt_config(attempt)
        add_result(
            attempt,
            dense_candidate_scores(model_ref, graph, posts, include_comments=include_comments),
        )

    table = pd.DataFrame(results)
    metric_columns = [
        f"{metric}@{k}"
        for k in sorted(set(args.k))
        for metric in ("precision", "recall", "ndcg")
    ]
    columns = ["system", "n_queries", "n_recall_queries", *metric_columns]
    print(table[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        table[columns].to_csv(args.output, index=False)
        print(f"Saved metrics to {args.output}")

    if args.bootstrap_samples:
        reference_system = f"E5 base ({BASE_MODEL})"
        confidence_rows, difference_rows = bootstrap_rankings(
            graph,
            ranking_scores_by_system,
            args.k,
            reference_system=reference_system,
            relevance_threshold=args.relevance_threshold,
            n_bootstrap=args.bootstrap_samples,
            confidence_level=args.confidence_level,
            seed=args.seed,
        )
        confidence_table = pd.DataFrame(confidence_rows)
        print(
            f"\nQuery-bootstrap percentile {args.confidence_level:.0%} CIs "
            f"({args.bootstrap_samples} samples)"
        )
        print(
            confidence_table.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        difference_table = pd.DataFrame(difference_rows)
        if not difference_table.empty:
            difference_table["ci_excludes_zero"] = (
                (difference_table["ci_low"] > 0) | (difference_table["ci_high"] < 0)
            )
            print(f"\nPaired bootstrap differences (system - {reference_system})")
            print(
                difference_table.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.4f}",
                )
            )

        if args.bootstrap_output:
            bootstrap_table = pd.concat(
                [
                    confidence_table.assign(kind="metric_ci", reference=""),
                    difference_table.assign(kind="paired_difference"),
                ],
                ignore_index=True,
                sort=False,
            )
            output_columns = [
                "kind",
                "system",
                "reference",
                "metric",
                "k",
                "estimate",
                "ci_low",
                "ci_high",
            ]
            args.bootstrap_output.parent.mkdir(parents=True, exist_ok=True)
            bootstrap_table[output_columns].to_csv(args.bootstrap_output, index=False)
            print(f"Saved bootstrap results to {args.bootstrap_output}")


if __name__ == "__main__":
    main()
