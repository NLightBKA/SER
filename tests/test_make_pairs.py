import unittest

import torch

from src.dataset.make_pairs import _dense_candidates


class DenseCandidateTests(unittest.TestCase):
    def test_far_candidates_have_lowest_cosine_and_exclude_query(self):
        pool = [10, 20, 30, 40]
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.8, 0.6],
                [-1.0, 0.0],
                [0.0, 1.0],
            ]
        )

        nearest, farthest = _dense_candidates(
            [10],
            pool,
            {post_id: index for index, post_id in enumerate(pool)},
            embeddings,
            k_top=2,
            k_far=1,
        )

        self.assertEqual(nearest[0][0], 20)
        self.assertEqual(farthest, [[30]])
        self.assertNotIn(10, farthest[0])

        nearest_only, no_far = _dense_candidates(
            [10],
            pool,
            {post_id: index for index, post_id in enumerate(pool)},
            embeddings,
            k_top=2,
            k_far=0,
        )
        self.assertEqual(len(nearest_only[0]), 2)
        self.assertEqual(no_far, [[]])


if __name__ == "__main__":
    unittest.main()
