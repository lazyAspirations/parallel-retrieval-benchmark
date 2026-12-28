"""Benchmark serial vs process/thread parallel BM25 batch retrieval.

Usage:
    python run_benchmark.py
    python run_benchmark.py --docs 20000 --queries 1200 --workers 1,2,4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

from retrieval.corpus import corpus_stats, generate_corpus, generate_queries
from retrieval.index import InvertedIndex, search_batch
from retrieval.parallel import search_parallel_processes, search_parallel_threads


def _check_parity(serial, parallel) -> bool:
    if len(serial) != len(parallel):
        return False
    for s_list, p_list in zip(serial, parallel):
        if len(s_list) != len(p_list):
            return False
        for (sd, ss), (pd, ps) in zip(s_list, p_list):
            if sd != pd or abs(ss - ps) > 1e-9:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=6000)
    parser.add_argument("--vocab", type=int, default=6000)
    parser.add_argument("--doc-len", type=int, default=80)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--query-len", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--workers", type=str, default=None)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    max_workers = min(4, os.cpu_count() or 1)
    if args.workers:
        worker_counts = [int(x) for x in args.workers.split(",") if x.strip()]
    else:
        worker_counts = sorted(set([1, 2, max_workers]))

    print("Generating synthetic corpus ...")
    t0 = time.perf_counter()
    docs = generate_corpus(args.docs, args.vocab, args.doc_len, seed=42)
    queries = generate_queries(docs, args.queries, args.query_len, seed=123)
    gen_s = time.perf_counter() - t0
    stats = corpus_stats(docs)

    print("Building inverted index ...")
    t0 = time.perf_counter()
    index = InvertedIndex.build(docs)
    build_s = time.perf_counter() - t0
    print(
        f"  docs={stats['n_docs']:,} tokens={stats['total_tokens']:,} "
        f"unique_terms={len(index.postings):,} build={build_s:.2f}s"
    )

    print("Running serial baseline ...")
    t0 = time.perf_counter()
    serial = search_batch(index, queries, top_k=args.top_k)
    serial_s = time.perf_counter() - t0
    print(f"  serial: {serial_s:.2f}s for {len(queries):,} queries")

    rows = [
        {
            "executor": "serial",
            "workers": 1,
            "startup_seconds": 0.0,
            "query_seconds": serial_s,
            "speedup": 1.0,
            "efficiency": 1.0,
            "parity_ok": True,
        }
    ]

    for executor, fn in (
        ("process", search_parallel_processes),
        ("thread", search_parallel_threads),
    ):
        for workers in worker_counts:
            print(f"Running {executor} pool with {workers} worker(s) ...")
            # Warm-up call for processes is inside fn; one benchmark run is enough.
            result = fn(index, queries, top_k=args.top_k, workers=workers)
            query_s = result["query_seconds"]
            speedup = serial_s / query_s if query_s > 0 else float("inf")
            parity = _check_parity(serial, result["results"])
            rows.append(
                {
                    "executor": executor,
                    "workers": workers,
                    "startup_seconds": round(result["startup_seconds"], 4),
                    "query_seconds": round(query_s, 4),
                    "speedup": round(speedup, 3),
                    "efficiency": round(speedup / workers, 3),
                    "parity_ok": parity,
                }
            )
            print(
                f"  query={query_s:.2f}s startup={result['startup_seconds']:.2f}s "
                f"speedup={speedup:.2f}x parity={parity}"
            )

    with (outdir / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "corpus": stats,
        "index_unique_terms": len(index.postings),
        "n_queries": len(queries),
        "top_k": args.top_k,
        "generation_seconds": round(gen_s, 3),
        "index_build_seconds": round(build_s, 3),
        "serial_query_seconds": round(serial_s, 3),
        "cpu_count": os.cpu_count(),
    }
    with (outdir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with (outdir / "sample_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            [
                {"query_index": i, "query": list(queries[i]), "top_k": serial[i]}
                for i in range(min(3, len(queries)))
            ],
            f,
            indent=2,
        )
    print("\n=== Benchmark table ===")
    for row in rows:
        print(
            f"{row['executor']:>7} {row['workers']}w | query={row['query_seconds']:.3f}s "
            f"| speedup={row['speedup']:.2f}x | efficiency={row['efficiency']:.2f} "
            f"| parity={row['parity_ok']}"
        )
    print(f"Results written to {outdir.resolve()}")

    if not args.no_plots:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover
            print(f"[warn] matplotlib unavailable, skipping plots: {exc}")
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        for executor, color, marker in (("process", "#2f9e44", "o"), ("thread", "#e03131", "s")):
            subset = [r for r in rows if r["executor"] == executor]
            if not subset:
                continue
            ax.plot(
                [r["workers"] for r in subset],
                [r["speedup"] for r in subset],
                marker=marker,
                color=color,
                label=f"{executor.capitalize()} pool",
            )
        max_w = max(worker_counts)
        ax.plot([1, max_w], [1, max_w], "k--", alpha=0.4, label="Ideal linear speedup")
        ax.set_xlabel("Number of workers")
        ax.set_ylabel("Speedup vs serial (T1 / Tw)")
        ax.set_title(f"BM25 batch retrieval scaling ({len(queries):,} queries, {args.top_k}-NN)")
        ax.set_xticks(sorted(set([1] + worker_counts)))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "speedup.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
