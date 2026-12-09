import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.posts import load_raw_posts, read_pairs_df
from src.config import BASE_MODEL, LABELED_PATH, OUTPUT_DIR, RAW_PATH, SEED
from src.evaluation.metrics import evaluate_rankings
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
    parser.add_argument("--eval-data", type=Path, default=LABELED_PATH)
    parser.add_argument("--region", choices=["test", "train", "all"], default="test")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--relevance-threshold", type=float, default=0.8)
    parser.add_argument("--attempts", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, help="Optional CSV path for the metric table.")
    args = parser.parse_args()

    if not args.k or any(k <= 0 for k in args.k):
        raise ValueError("All K values must be positive integers.")

    pairs = read_pairs_df(args.eval_data)
    graph = build_candidate_graph(pairs, region=args.region)
    posts = load_raw_posts(RAW_PATH)

    results: list[dict] = []

    def add_result(name: str, ranking_scores: dict[int, dict[int, float]]) -> None:
        metrics = evaluate_rankings(
            graph,
            ranking_scores,
            args.k,
            relevance_threshold=args.relevance_threshold,
        )
        results.append(_format_row(name, metrics, sorted(set(args.k))))

    print(
        f"Eval file: {args.eval_data} (region={args.region}, "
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


if __name__ == "__main__":
    main()
