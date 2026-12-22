import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.dataset.score_pairs import _QWEN_PROMPT, _score_chunk_qwen


class _DummyBatch(dict):
    def to(self, _device):
        return self


class _DummyTokenizer:
    chat_template = None

    def __call__(self, texts, add_special_tokens=True, truncation=False, padding=False, return_tensors=None):
        if isinstance(texts, str):
            return {"input_ids": texts.split()}
        return _DummyBatch({"input_ids": [t.split() for t in texts]})


class _DummyModel:
    device = torch.device("cpu")

    def __init__(self):
        self.seen_batch_sizes = []

    def __call__(self, input_ids, **_kwargs):
        self.seen_batch_sizes.append(len(input_ids))
        # Always strongly favor digit index 5 -> normalized score 1.0
        logits = torch.full((len(input_ids), 1, 6), -10.0)
        logits[:, -1, 5] = 10.0
        return SimpleNamespace(logits=logits)


class ScorePairsQwenOverflowTests(unittest.TestCase):
    def test_drops_comments_then_skips_pairs_over_max_seq_length(self):
        base_tokens = len(_QWEN_PROMPT.format(text_a="", text_b="").split()) + 6
        posts = [
            {"title": "t0", "body": "a " * 5, "comments": [], "tags": []},
            {"title": "t1", "body": "b " * 5, "comments": ["c " * 30], "tags": []},
            {"title": "t2", "body": "d " * 80, "comments": [], "tags": []},
        ]
        sub = pd.DataFrame(
            [
                {"id1": 0, "id2": 1},  # fits after dropping comment on post 1
                {"id1": 0, "id2": 2},  # exceeds cap even without comments -> skip
            ]
        )

        model = _DummyModel()
        tok = _DummyTokenizer()
        scores, skipped = _score_chunk_qwen(
            model,
            tok,
            digit_ids=[0, 1, 2, 3, 4, 5],
            sub=sub,
            posts=posts,
            include_comments=True,
            batch_size=8,
            max_seq_length=base_tokens + 20,
        )

        self.assertEqual(skipped, 1)
        self.assertEqual(model.seen_batch_sizes, [1])
        self.assertAlmostEqual(float(scores[0]), 1.0, places=4)
        self.assertTrue(np.isnan(scores[1]))


if __name__ == "__main__":
    unittest.main()
