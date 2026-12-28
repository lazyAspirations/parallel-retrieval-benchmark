"""In-memory inverted index with BM25 ranking."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Iterable, Sequence


@dataclass
class InvertedIndex:
    """Inverted index storing term frequencies and document lengths."""

    postings: dict[int, list[tuple[int, int]]]
    doc_len: list[int]
    n_docs: int
    avgdl: float
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(
        cls,
        docs: Sequence[Sequence[int]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "InvertedIndex":
        postings: dict[int, list[tuple[int, int]]] = {}
        doc_len = [len(doc) for doc in docs]
        for doc_id, doc in enumerate(docs):
            term_freq: dict[int, int] = {}
            for token in doc:
                term_freq[token] = term_freq.get(token, 0) + 1
            for token, tf in term_freq.items():
                postings.setdefault(token, []).append((doc_id, tf))
        n_docs = len(docs)
        avgdl = (sum(doc_len) / n_docs) if n_docs else 0.0
        return cls(postings=postings, doc_len=doc_len, n_docs=n_docs, avgdl=avgdl, k1=k1, b=b)

    def search(self, query: Iterable[int], top_k: int = 10) -> list[tuple[int, float]]:
        """Return up to ``top_k`` (doc_id, score) pairs, highest score first."""
        scores: dict[int, float] = {}
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl or 1.0
        doc_len = self.doc_len
        n_docs = self.n_docs
        for term in set(query):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in plist:
                denom = tf + k1 * (1.0 - b + b * doc_len[doc_id] / avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (k1 + 1.0)) / denom
        if not scores:
            return []
        # Deterministic tie-break: higher score, then lower document id.
        return heapq.nlargest(top_k, scores.items(), key=lambda item: (item[1], -item[0]))


def search_batch(
    index: InvertedIndex,
    queries: Sequence[Sequence[int]],
    top_k: int = 10,
) -> list[list[tuple[int, float]]]:
    """Serial baseline: score a list of queries against one index."""
    return [index.search(query, top_k=top_k) for query in queries]
