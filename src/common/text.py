import html
import re

from src.config import E5_PREFIX, MAX_CHARS, MAX_WORDS

_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(s: str) -> str:
    if not s:
        return ""
    text = _TAG_RE.sub(" ", str(s))
    text = html.unescape(text)
    return " ".join(text.split())


def truncate_words(s: str, max_words: int = MAX_WORDS) -> str:
    return " ".join(s.split()[:max_words])


def _pack_atomic_comments(
    base: str,
    raw_comments: list[str],
    max_chars: int,
    first_sep: str,
    next_sep: str,
) -> str:
    if len(base) >= max_chars:
        return base
    out = base
    first = True
    for raw_comment in raw_comments:
        comment = clean_text(raw_comment)
        if not comment:
            continue
        sep = first_sep if first else next_sep
        candidate = f"{out}{sep}{comment}" if out else comment
        if len(candidate) > max_chars:
            break
        out = candidate
        first = False
    return out


def teacher_text(
    post: dict,
    include_comments: bool = False,
    max_chars: int = MAX_CHARS,
) -> str:
    return student_text(post, include_comments=include_comments, max_chars=max_chars)


def student_text(
    post: dict,
    include_comments: bool = True,
    max_chars: int = MAX_CHARS,
) -> str:
    title = clean_text(post.get("title", ""))
    body = clean_text(post.get("body", ""))
    base = f"{title}. {body}".strip() if (title and body) else (title or body)
    if not include_comments:
        return base
    return _pack_atomic_comments(
        base,
        post.get("comments", []),
        max_chars,
        first_sep=" ",
        next_sep=" ",
    )


def post_prompt_text(
    post: dict,
    include_comments: bool = True,
    max_chars: int = MAX_CHARS,
) -> str:
    title = clean_text(post.get("title", ""))
    body = clean_text(post.get("body", ""))
    base = f"Title: {title}\nContent: {body}"
    if not include_comments:
        return base
    return _pack_atomic_comments(
        base,
        post.get("comments", []),
        max_chars,
        first_sep="\nComment:\n- ",
        next_sep="\n- ",
    )


def with_prefix(s: str) -> str:
    return f"{E5_PREFIX}{s}"
