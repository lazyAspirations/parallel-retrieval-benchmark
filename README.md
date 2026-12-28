# Parallel BM25 Retrieval Benchmark

A reproducible benchmark comparing serial, process-parallel, and
thread-parallel batch retrieval with BM25. The implementation uses only the
Python standard library (plus optional `matplotlib` for the scaling plot) and
verifies that every parallel configuration returns exactly the same top-k
results as the serial baseline.

## What is in the repository

```text
parallel-retrieval-benchmark/
├── retrieval/
│   ├── __init__.py
│   ├── corpus.py        # Zipfian synthetic corpus + query generator
│   ├── index.py         # Inverted index and BM25 scoring, serial baseline
│   └── parallel.py      # multiprocessing.Pool and ThreadPoolExecutor wrappers
├── tests/
│   └── test_engine.py
├── run_benchmark.py     # Scaling experiment, parity check, CSV/JSON/plot
├── requirements.txt     # matplotlib (optional, for plots)
└── results/             # Generated outputs included for reproducibility
```

## Method

1. **Synthetic corpus:** 6,000 documents, 80 tokens per document, 6,000-word
   vocabulary; token frequencies follow a Zipf-like distribution (exponent
   1.05), producing realistic long posting lists.
2. **Queries:** 300 queries of 5 terms sampled from random documents.
3. **Index:** standard inverted index storing per-term document frequencies;
   BM25 with `k1 = 1.5`, `b = 0.75`.
4. **Baselines and variants**
   - serial: one process scores all queries;
   - `process`: `multiprocessing` `spawn` context, a warmed pool with each
     worker holding a read-only copy of the index; queries are split into
     `4 × workers` chunks for dynamic load balancing;
   - `thread`: `ThreadPoolExecutor` with the same chunking.
5. **Correctness:** for every configuration, the script checks that the top-k
   document ids and scores match the serial baseline within `1e-9`.
6. **Timing:** pool startup (including index distribution) is measured and
   reported separately; query time starts after the pool is warmed up.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -v
python run_benchmark.py --docs 6000 --queries 300 --workers 1,2,4
```

Change `--docs`, `--queries`, `--workers`, or `--top-k` to explore other
workloads. On Windows, the `if __name__ == "__main__":` guard in
`run_benchmark.py` is required for the `spawn` process context; keep it if you
extend the script.

## Observed results

Run with Python 3.13 on the same Windows laptop (Intel Core i5-7Y54: **2
physical cores / 4 logical processors**), 6,000 documents, 300 queries,
top-10 BM25:

| Executor | Workers | Query time (s) | Speedup | Efficiency | Startup (s) | Parity |
|---|---:|---:|---:|---:|---:|---|
| Serial | 1 | 2.554 | 1.00× | 1.00 | — | — |
| Process | 1 | 2.051 | 1.25× | 1.25 | 0.48 | Yes |
| Process | 2 | 1.667 | **1.53×** | 0.77 | 0.88 | Yes |
| Process | 4 | 1.720 | 1.49× | 0.37 | 1.87 | Yes |
| Thread | 1 | 2.644 | 0.97× | 0.97 | — | Yes |
| Thread | 2 | 2.705 | 0.94× | 0.47 | — | Yes |
| Thread | 4 | 2.796 | 0.91× | 0.23 | — | Yes |

### Interpretation

- A process pool reaches about **1.5×** query-throughput speedup with 2–4
  workers. The machine has only **2 physical cores**, so 4 processes exceed
  the physical cores and efficiency drops; this is expected hardware
  saturation, not a correctness problem.
- Threads give no speedup and are slightly slower than serial. Pure-Python
  BM25 scoring is CPU-bound and holds the GIL, so threads cannot execute
  Python bytecode in parallel; they only add scheduling overhead.
- Pool startup is not free: it includes creating worker processes and
  distributing the read-only index (about 0.5–1.9 s here). It is reported
  separately so query-scaling numbers are not mixed with one-off startup.
- The absolute timings and speedup depend on the CPU, Python build, thermal
  state, and background load. Re-run the script on your machine to measure
  your own hardware.

## Why this is a parallel-programming project, not just an IR script

- Clear separation between serial baseline, process pool, and thread pool.
- Explicit treatment of worker initialisation, data distribution, chunking
  and load balancing.
- Correctness verification (exact top-k parity) alongside performance
  metrics (speedup, efficiency, startup overhead).
- Demonstrates understanding of CPython's GIL (threads vs. processes),
  Amdahl's law, and the gap between logical and physical cores.

## Notes for discussion

Be ready to explain: why processes help while threads do not; why the
inverted index is read-only inside workers; why the benchmark uses `spawn`
on Windows; how `4 × workers` chunks improve load balancing for queries of
different cost; what the startup column means; and how you would scale this
to multiple machines (e.g., sharded indexes with MPI or a distributed
key-value store).
