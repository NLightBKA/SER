from collections import Counter, defaultdict
import re

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.common.text import student_text, with_prefix
from src.config import EMBED_BATCH, MAX_SEQ_LENGTH, SEED

CandidateGraph = dict[int, dict[int, float]]
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def build_candidate_graph(df: pd.DataFrame, region: str = "test") -> CandidateGraph:
    """Build a symmetric query-candidate graph from labeled pair rows.

    Retrieval metrics are therefore measured only over the observed candidate
    pairs, not over every document in the corpus.
    """
    required = {"id1", "id2", "score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing)}")

    if region != "all":
        if "region" not in df.columns:
            raise ValueError("Evaluation data must contain a 'region' column.")
        df = df[df["region"] == region]
    if df.empty:
        raise ValueError(f"No labeled pairs found for region={region}.")
    if df[["id1", "id2", "score"]].isna().any().any():
        raise ValueError("Evaluation pairs contain missing IDs or scores.")

    pair_scores: dict[tuple[int, int], float] = {}
    for row in df[["id1", "id2", "score"]].itertuples(index=False, name=None):
        id1, id2, score = int(row[0]), int(row[1]), float(row[2])
        if id1 == id2:
            raise ValueError(f"Self-pair found for post ID {id1}.")
        if not np.isfinite(score):
            raise ValueError(f"Non-finite score found for pair ({id1}, {id2}).")
        key = (min(id1, id2), max(id1, id2))
        previous = pair_scores.get(key)
        if previous is not None and not np.isclose(previous, score):
            raise ValueError(f"Conflicting scores found for pair {key}.")
        pair_scores[key] = score

    graph: defaultdict[int, dict[int, float]] = defaultdict(dict)
    for (id1, id2), score in pair_scores.items():
        graph[id1][id2] = score
        graph[id2][id1] = score
    return {
        query_id: {candidate_id: labels[candidate_id] for candidate_id in sorted(labels)}
        for query_id, labels in sorted(graph.items())
    }


def random_candidate_scores(graph: CandidateGraph, seed: int = SEED) -> CandidateGraph:
    """Return reproducible random scores for a same-candidate-pool baseline."""
    scores: CandidateGraph = {}
    for query_id, candidates in graph.items():
        rng = np.random.default_rng(seed + query_id)
        scores[query_id] = {
            candidate_id: float(value)
            for candidate_id, value in zip(candidates, rng.random(len(candidates)))
        }
    return scores


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def bm25_candidate_scores(
    graph: CandidateGraph,
    posts: list[dict],
    include_comments: bool = False,
    k1: float = 1.5,
    b: float = 0.75,
) -> CandidateGraph:
    """Score only observed candidate pairs with a corpus-wide BM25 index."""
    post_ids = sorted(
        {query_id for query_id in graph}
        | {candidate_id for candidates in graph.values() for candidate_id in candidates}
    )
    if any(post_id < 0 or post_id >= len(posts) for post_id in post_ids):
        raise ValueError("Evaluation pair contains a post ID outside the raw posts data.")

    tokenized = {
        post_id: _tokens(student_text(posts[post_id], include_comments=include_comments))
        for post_id in post_ids
    }
    term_frequencies = {post_id: Counter(tokens) for post_id, tokens in tokenized.items()}
    document_frequencies: Counter[str] = Counter()
    for tokens in tokenized.values():
        document_frequencies.update(set(tokens))

    n_docs = len(tokenized)
    average_length = (
        sum(len(tokens) for tokens in tokenized.values()) / n_docs if n_docs else 0.0
    )
    average_length = max(average_length, 1.0)
    idf = {
        term: float(np.log1p((n_docs - frequency + 0.5) / (frequency + 0.5)))
        for term, frequency in document_frequencies.items()
    }

    scores: CandidateGraph = {}
    for query_id, candidates in graph.items():
        query_terms = Counter(tokenized[query_id])
        query_scores: dict[int, float] = {}
        for candidate_id in candidates:
            candidate_tf = term_frequencies[candidate_id]
            doc_length = len(tokenized[candidate_id])
            score = 0.0
            for term, query_frequency in query_terms.items():
                tf = candidate_tf.get(term, 0)
                if tf == 0:
                    continue
                denominator = tf + k1 * (1.0 - b + b * doc_length / average_length)
                score += query_frequency * idf[term] * (tf * (k1 + 1.0)) / denominator
            query_scores[candidate_id] = score
        scores[query_id] = query_scores
    return scores


def dense_candidate_scores(
    model_ref: str,
    graph: CandidateGraph,
    posts: list[dict],
    include_comments: bool = True,
) -> CandidateGraph:
    """Encode graph posts and score only the observed candidate pairs."""
    post_ids = sorted(
        {query_id for query_id in graph}
        | {candidate_id for candidates in graph.values() for candidate_id in candidates}
    )
    if any(post_id < 0 or post_id >= len(posts) for post_id in post_ids):
        raise ValueError("Evaluation pair contains a post ID outside the raw posts data.")

    texts = [
        with_prefix(student_text(posts[post_id], include_comments=include_comments))
        for post_id in post_ids
    ]
    model = SentenceTransformer(model_ref)
    model.max_seq_length = MAX_SEQ_LENGTH
    if torch.cuda.is_available():
        model.half()
    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    id_to_pos = {post_id: index for index, post_id in enumerate(post_ids)}

    return {
        query_id: {
            candidate_id: float(
                np.dot(embeddings[id_to_pos[query_id]], embeddings[id_to_pos[candidate_id]])
            )
            for candidate_id in candidates
        }
        for query_id, candidates in graph.items()
    }
