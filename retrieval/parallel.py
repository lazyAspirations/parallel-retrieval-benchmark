"""Process- and thread-based parallel wrappers for batch BM25 search."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import multiprocessing as mp
import time
from typing import Any, Sequence

from .index import InvertedIndex, search_batch

_WORKER_INDEX: InvertedIndex | None = None
_WORKER_TOP_K: int = 10


def _init_worker(index: InvertedIndex, top_k: int) -> None:
    global _WORKER_INDEX, _WORKER_TOP_K
    _WORKER_INDEX = index
    _WORKER_TOP_K = top_k


def _worker_ping(_: int) -> int:
    return 1


def _worker_search(chunk: list[list[int]]) -> list[list[tuple[int, float]]]:
    if _WORKER_INDEX is None:  # pragma: no cover - defensive
        raise RuntimeError("Worker index was not initialised")
    return search_batch(_WORKER_INDEX, chunk, top_k=_WORKER_TOP_K)


def _chunk_queries(queries: Sequence[Sequence[int]], n_chunks: int) -> list[list[list[int]]]:
    n = len(queries)
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    size = max(1, math.ceil(n / n_chunks))
    chunks = [list(queries[i : i + size]) for i in range(0, n, size)]
    return chunks[:n_chunks]


def _flatten(chunk_results: list[list[list[tuple[int, float]]]]) -> list[list[tuple[int, float]]]:
    return [result for chunk in chunk_results for result in chunk]


def search_parallel_processes(
    index: InvertedIndex,
    queries: Sequence[Sequence[int]],
    top_k: int = 10,
    workers: int = 2,
    context: str = "spawn",
) -> dict[str, Any]:
    """Search a query batch with a process pool.

    Returns a dict with results, query wall time, and pool startup time. The
    workers are warmed up before timing so the reported query time excludes
    lazy worker initialisation; startup is reported separately.
    """
    workers = max(1, min(workers, len(queries)))
    # More chunks than workers gives the pool dynamic load balancing across
    # queries whose posting-list lengths (and therefore costs) vary widely.
    chunks = _chunk_queries(queries, max(1, workers * 4))
    ctx = mp.get_context(context)
    t0 = time.perf_counter()
    pool = ctx.Pool(processes=workers, initializer=_init_worker, initargs=(index, top_k))
    try:
        # Warm-up ensures every worker has loaded the index before timing.
        pool.map(_worker_ping, range(workers))
        startup_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        chunk_results = pool.map(_worker_search, chunks)
        query_s = time.perf_counter() - t1
    finally:
        pool.close()
        pool.join()
    return {
        "results": _flatten(chunk_results),
        "query_seconds": query_s,
        "startup_seconds": startup_s,
        "workers": workers,
    }


def search_parallel_threads(
    index: InvertedIndex,
    queries: Sequence[Sequence[int]],
    top_k: int = 10,
    workers: int = 2,
) -> dict[str, Any]:
    """Thread-pool variant included to illustrate the CPython GIL effect."""
    workers = max(1, min(workers, len(queries)))
    chunks = _chunk_queries(queries, max(1, workers * 4))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        # Bind the index explicitly so this also works with interactive/manual tests.
        futures = [ex.submit(search_batch, index, chunk, top_k) for chunk in chunks]
        chunk_results = [f.result() for f in futures]
    return {
        "results": _flatten(chunk_results),
        "query_seconds": time.perf_counter() - t0,
        "startup_seconds": 0.0,
        "workers": workers,
    }
