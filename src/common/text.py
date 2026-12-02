import html
import re

from src.config import E5_PREFIX, MAX_WORDS

_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(s: str) -> str:
    if not s:
        return ""
    text = _TAG_RE.sub(" ", str(s))
    text = html.unescape(text)
    return " ".join(text.split())


def truncate_words(s: str, max_words: int = MAX_WORDS) -> str:
    return " ".join(s.split()[:max_words])


def teacher_text(post: dict) -> str:
    title = clean_text(post.get("title", ""))
    body = clean_text(post.get("body", ""))
    return truncate_words(f"{title}. {body}".strip())


def student_text(post: dict, include_comments: bool = True) -> str:
    title = clean_text(post.get("title", ""))
    body = clean_text(post.get("body", ""))
    text = f"{title}. {body}".strip()
    if include_comments:
        comments = " ".join(clean_text(c) for c in post.get("comments", []) if c)
        if comments:
            text = f"{text} {comments}".strip()
    return truncate_words(text)


def with_prefix(s: str) -> str:
    return f"{E5_PREFIX}{s}"
