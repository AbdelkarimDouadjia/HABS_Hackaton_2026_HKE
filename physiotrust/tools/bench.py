"""Measure engine fit time, prediction latency and peak Python-tracked memory on the synthetic cohort (CPU).

    python -m physiotrust.tools.bench [--people 40] [--repeats 50] [--out bench.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
import tracemalloc
import warnings

import numpy as np
from threadpoolctl import threadpool_limits

from physiotrust import engine as E, synthetic as S


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--people", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--out")
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    with threadpool_limits(limits=1):
        train = S.cohort(n_people=args.people)
        new = S.cohort(n_people=1, seed=99, id_prefix="new")
        t = time.perf_counter()  # timing pass: no allocation tracing (tracemalloc slows numpy-heavy code several-fold)
        eng = E.Engine()
        eng.fit(train)
        fit_s = time.perf_counter() - t
        lat = {}
        for b in (0, 5, 10):
            req = S.request_from(new, "new000", b)
            times = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                eng.predict(req)
                times.append(1000 * (time.perf_counter() - t))
            lat[str(b)] = {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95))}
        tracemalloc.start()  # separate memory pass
        mem = E.Engine()
        mem.fit(train)
        _, peak_fit = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        mem.predict(S.request_from(new, "new000", 5))
        _, peak_pred = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    out = {"synthetic_people": args.people, "training_rows": len(train), "fit_seconds": round(fit_s, 2),
           "predict_latency_one_session_4_queries": lat, "peak_traced_mb_fit": round(peak_fit / 2**20, 1),
           "peak_traced_mb_predict": round(peak_pred / 2**20, 1), "blas_threads": 1,
           "cpu_count": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
           "note": "CPU only. Latency is per request (one session, 4 query clips) on an already fitted engine; it "
                   "is not a real-time streaming latency. Memory is Python-tracked allocations (tracemalloc)."}
    text = json.dumps(out, indent=2)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
