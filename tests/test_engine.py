"""Unit tests for the parallel retrieval benchmark."""

import unittest

from retrieval.corpus import corpus_stats, generate_corpus, generate_queries
from retrieval.index import InvertedIndex, search_batch
from retrieval.parallel import search_parallel_processes, search_parallel_threads


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate_corpus(n_docs=120, vocab_size=80, doc_len=20, seed=1)
        cls.queries = generate_queries(cls.docs, n_queries=24, query_len=4, seed=2)
        cls.index = InvertedIndex.build(cls.docs)
        cls.serial = search_batch(cls.index, cls.queries, top_k=5)

    def test_corpus_stats(self):
        stats = corpus_stats(self.docs)
        self.assertEqual(stats["n_docs"], 120)
        self.assertEqual(stats["avg_doc_len"], 20.0)

    def test_search_returns_sorted_top_k(self):
        for result in self.serial:
            self.assertLessEqual(len(result), 5)
            scores = [score for _, score in result]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_thread_parity(self):
        result = search_parallel_threads(self.index, self.queries, top_k=5, workers=2)
        self.assertEqual(result["results"], self.serial)

    def test_process_parity(self):
        result = search_parallel_processes(
            self.index, self.queries, top_k=5, workers=2, context="spawn"
        )
        self.assertEqual([len(r) for r in result["results"]], [len(r) for r in self.serial])
        self.assertEqual(len(result["results"]), len(self.serial))
        for got, expected in zip(result["results"], self.serial):
            self.assertEqual([d for d, _ in got], [d for d, _ in expected])
            for (_, gs), (_, es) in zip(got, expected):
                self.assertAlmostEqual(gs, es, places=10)


if __name__ == "__main__":
    unittest.main()
