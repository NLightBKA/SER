import unittest

import pandas as pd

from src.evaluation.metrics import bootstrap_rankings, evaluate_rankings
from src.evaluation.retrieval import (
    bm25_candidate_scores,
    build_candidate_graph,
    random_candidate_scores,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_metrics_use_threshold_and_teacher_score_gains(self):
        labels = {10: {20: 0.9, 30: 0.7, 40: 0.8}}
        rankings = {10: {20: 0.1, 30: 0.9, 40: 0.8}}

        result = evaluate_rankings(labels, rankings, [1, 2], relevance_threshold=0.8)

        self.assertEqual(result[1]["precision"], 0.0)
        self.assertEqual(result[1]["recall"], 0.0)
        self.assertEqual(result[2]["precision"], 0.5)
        self.assertEqual(result[2]["recall"], 0.5)
        self.assertLess(result[2]["ndcg"], 1.0)

    def test_perfect_ranking_has_perfect_recall_and_ndcg(self):
        labels = {10: {20: 0.9, 30: 0.7, 40: 0.8}}
        rankings = {10: {20: 0.9, 30: 0.7, 40: 0.8}}

        result = evaluate_rankings(labels, rankings, [2], relevance_threshold=0.8)

        self.assertEqual(result[2]["precision"], 1.0)
        self.assertEqual(result[2]["recall"], 1.0)
        self.assertAlmostEqual(result[2]["ndcg"], 1.0)

    def test_recall_averages_only_queries_with_relevant_candidates(self):
        labels = {
            1: {2: 0.9, 3: 0.2},
            4: {5: 0.3},
        }
        rankings = {
            1: {2: 1.0, 3: 0.0},
            4: {5: 1.0},
        }

        result = evaluate_rankings(labels, rankings, [1], relevance_threshold=0.8)

        self.assertEqual(result[1]["n_queries"], 2)
        self.assertEqual(result[1]["n_recall_queries"], 1)
        self.assertEqual(result[1]["recall"], 1.0)

    def test_paired_bootstrap_reports_confidence_intervals_and_deltas(self):
        labels = {10: {20: 0.9, 30: 0.1}}
        systems = {
            "E5": {10: {20: 0.0, 30: 1.0}},
            "attempt": {10: {20: 1.0, 30: 0.0}},
        }

        confidence_rows, difference_rows = bootstrap_rankings(
            labels,
            systems,
            [1],
            reference_system="E5",
            n_bootstrap=25,
            seed=7,
        )

        precision_ci = next(
            row
            for row in confidence_rows
            if row["system"] == "attempt" and row["metric"] == "precision"
        )
        precision_delta = next(
            row
            for row in difference_rows
            if row["system"] == "attempt" and row["metric"] == "precision"
        )
        self.assertEqual(precision_ci["estimate"], 1.0)
        self.assertEqual(precision_ci["ci_low"], 1.0)
        self.assertEqual(precision_ci["ci_high"], 1.0)
        self.assertEqual(precision_delta["estimate"], 1.0)
        self.assertEqual(precision_delta["ci_low"], 1.0)
        self.assertEqual(precision_delta["ci_high"], 1.0)

    def test_candidate_graph_is_symmetric_and_region_filtered(self):
        pairs = pd.DataFrame(
            {
                "id1": [10, 11],
                "id2": [20, 21],
                "score": [0.9, 0.6],
                "region": ["test", "train"],
            }
        )

        graph = build_candidate_graph(pairs, region="test")

        self.assertEqual(graph, {10: {20: 0.9}, 20: {10: 0.9}})

    def test_random_scores_are_reproducible_and_bm25_prefers_overlap(self):
        graph = {0: {1: 0.0, 2: 0.0}}
        posts = [
            {"title": "python list sort", "body": "", "comments": [], "tags": []},
            {"title": "python list sorting", "body": "", "comments": [], "tags": []},
            {"title": "garden plants", "body": "", "comments": [], "tags": []},
        ]

        self.assertEqual(random_candidate_scores(graph, seed=7), random_candidate_scores(graph, seed=7))
        scores = bm25_candidate_scores(graph, posts)
        self.assertGreater(scores[0][1], scores[0][2])


if __name__ == "__main__":
    unittest.main()
