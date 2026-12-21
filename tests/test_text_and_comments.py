import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.common.posts import load_raw_posts
from src.common.text import post_prompt_text, student_text


class TextAndCommentOrderingTests(unittest.TestCase):
    def test_long_post_is_preserved_without_comments(self):
        post = {
            "title": "Long title",
            "body": "x" * 120,
            "comments": ["first comment"],
        }
        out = student_text(post, include_comments=True, max_chars=50)
        self.assertEqual(out, f"Long title. {'x' * 120}")
        self.assertNotIn("first comment", out)

    def test_comments_are_atomic_and_never_split_mid_comment(self):
        post = {
            "title": "Title",
            "body": "Body",
            "comments": ["ALPHA_ONE", "BETA_TWO_TOO_LONG", "GAMMA"],
        }
        # base = "Title. Body" (11 chars) + " ALPHA_ONE" (10 chars) = 21 <= 26
        # adding " BETA_TWO_TOO_LONG" (18 chars) -> 39 > 26 -> stops atomically
        out = student_text(post, include_comments=True, max_chars=26)
        self.assertEqual(out, "Title. Body ALPHA_ONE")
        self.assertNotIn("BETA", out)

    def test_post_prompt_text_has_title_content_comment_and_respects_atomic_limit(self):
        post = {
            "title": "How to sort dict",
            "body": "Need value sort.",
            "comments": ["Use sorted()", "TOO_LONG_SECOND_COMMENT"],
        }
        full = post_prompt_text(post, include_comments=True, max_chars=200)
        self.assertEqual(
            full,
            "Title: How to sort dict\nContent: Need value sort.\nComment:\n- Use sorted()\n- TOO_LONG_SECOND_COMMENT",
        )
        capped = post_prompt_text(post, include_comments=True, max_chars=80)
        self.assertEqual(
            capped,
            "Title: How to sort dict\nContent: Need value sort.\nComment:\n- Use sorted()",
        )
        no_cmt = post_prompt_text(post, include_comments=False, max_chars=200)
        self.assertEqual(no_cmt, "Title: How to sort dict\nContent: Need value sort.")

    def test_load_raw_posts_sorts_comments_by_score_descending(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            docs_path = root / "documents.parquet"
            cmts_path = root / "comments.parquet"
            pd.DataFrame([
                {
                    "question_id": 101,
                    "title": "Q1",
                    "body": "B1",
                    "comments": ["old low"],
                    "tags": ["python"],
                }
            ]).to_parquet(docs_path, index=False)
            pd.DataFrame([
                {"question_id": 101, "post_type": "question", "text": "low vote", "score": 1, "creation_date": "2020-01-01", "is_low_info": False},
                {"question_id": 101, "post_type": "question", "text": "top vote", "score": 15, "creation_date": "2021-01-01", "is_low_info": False},
                {"question_id": 101, "post_type": "question", "text": "spam", "score": 99, "creation_date": "2021-01-01", "is_low_info": True},
                {"question_id": 101, "post_type": "answer", "text": "ans cmt", "score": 50, "creation_date": "2021-01-01", "is_low_info": False},
                {"question_id": 101, "post_type": "question", "text": "mid vote", "score": 5, "creation_date": "2020-05-01", "is_low_info": False},
            ]).to_parquet(cmts_path, index=False)

            posts = load_raw_posts(docs_path)
            self.assertEqual(posts[0]["comments"], ["top vote", "mid vote", "low vote"])


if __name__ == "__main__":
    unittest.main()
