"""Synthetic corpus and query generation for the retrieval benchmark."""

from __future__ import annotations

from bisect import bisect_left
import random
from typing import Iterable


def _make_cdf(vocab_size: int, power: float = 1.05) -> tuple[list[float], float]:
    cdf: list[float] = []
    total = 0.0
    for rank in range(vocab_size):
        total += 1.0 / ((rank + 1) ** power)
        cdf.append(total)
    return cdf, total


def generate_corpus(
    n_docs: int = 20000,
    vocab_size: int = 6000,
    doc_len: int = 80,
    seed: int = 42,
) -> list[list[int]]:
    """Generate a Zipfian synthetic corpus of integer token ids.

    The Zipf-like distribution creates realistic long posting lists and makes
    BM25 scoring CPU-bound, while keeping the benchmark fully reproducible and
    dependency-free.
    """
    rng = random.Random(seed)
    cdf, total = _make_cdf(vocab_size)
    docs: list[list[int]] = []
    for _ in range(n_docs):
        doc = []
        for _ in range(doc_len):
            doc.append(bisect_left(cdf, rng.random() * total))
        docs.append(doc)
    return docs


def generate_queries(
    docs: list[list[int]],
    n_queries: int = 1200,
    query_len: int = 5,
    seed: int = 123,
) -> list[list[int]]:
    """Create queries by sampling terms from random documents."""
    rng = random.Random(seed)
    queries: list[list[int]] = []
    for _ in range(n_queries):
        doc = rng.choice(docs)
        queries.append([rng.choice(doc) for _ in range(query_len)])
    return queries


def corpus_stats(docs: Iterable[list[int]]) -> dict[str, float]:
    docs = list(docs)
    total_tokens = sum(len(d) for d in docs)
    return {
        "n_docs": len(docs),
        "total_tokens": total_tokens,
        "avg_doc_len": total_tokens / len(docs) if docs else 0.0,
    }
