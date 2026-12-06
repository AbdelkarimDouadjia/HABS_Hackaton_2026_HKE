"""LEVIATHAN §27: component latency, process memory and information-time causality (synthetic input only).

    python -B research/arena/challenger_a/leviathan/latency_causality.py

Extends ../dominion/latency_benchmark.py (whose committed numbers are not overwritten) with:
  * the E32A prediction step (modality-wise partial pooling, illustrative weights) as a separate component;
  * PROCESS memory: peak working set / resident set of this Python process (psutil), not only the Python heap;
  * information-time causality checks: a prediction made with acquisition budget k must be bit-identical when
    (a) any query target (structural: the function has no target argument), (b) any support slot after the
    first k physical slots, or (c) any other session processed in between is changed.
Writes LATENCY_CAUSALITY.json. NOT measured: BDF reading, filtering, feature extraction, and the observation time
itself (a 10-second window cannot be summarised before it has been recorded).
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "e32a"))
from physiotrust import e31c_ambiguity as A  # noqa: E402
from physiotrust import reference_stability as RS  # noqa: E402
import e32a_pooling as E  # noqa: E402

RULES = ([("normal", 5.0), ("huber", 3.0), ("laplace", 2.0), ("zero", 1.0)] * 3)[:A.J]
LAM_ILLUSTRATIVE = np.array([0.7, 0.3, 0.0, 0.3])     # per modality; illustrative only, not a fitted E32A result
REPEATS, WARMUP, SEED = 300, 20, 20261206


def session(rng):
    V = rng.normal(0.2, 1.0, (A.K, A.J))
    V[rng.random(V.shape) < 0.1] = np.nan
    return V, rng.normal(0, 0.3, A.J)


def predict_e32a(V: np.ndarray, prior: np.ndarray, k: int = A.K) -> np.ndarray:
    """Prediction with acquisition budget k: only the earliest k physical support slots are read."""
    th = A.base_estimates(V[:k], prior, RULES)
    return E.predict(th, E.MOD_OF, LAM_ILLUSTRATIVE)


def components(V, prior) -> dict[str, float]:
    t0 = time.perf_counter()
    th = A.base_estimates(V, prior, RULES)
    t1 = time.perf_counter()
    for j in range(A.J):
        v = V[:, j][np.isfinite(V[:, j])]
        if v.size:
            RS.envelope(v, 1, prior=float(prior[j]), lam=RULES[j][1], kind=RULES[j][0])
    t2 = time.perf_counter()
    E.predict(th, E.MOD_OF, LAM_ILLUSTRATIVE)
    t3 = time.perf_counter()
    return {"estimate": (t1 - t0) * 1e3, "envelope": (t2 - t1) * 1e3, "e32a_pooling": (t3 - t2) * 1e3,
            "total": (t3 - t0) * 1e3}


def benchmark() -> dict:
    rng = np.random.default_rng(SEED)
    data = [session(rng) for _ in range(REPEATS + WARMUP)]
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    rec: dict[str, list[float]] = {}
    for i, (V, pr) in enumerate(data):
        t = components(V, pr)
        if i >= WARMUP:
            for k, v in t.items():
                rec.setdefault(k, []).append(v)
    mi = proc.memory_info()
    peak = getattr(mi, "peak_wset", None)
    return {"repeats": REPEATS, "batch_sessions": 1,
            "ms": {k: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95))} for k, v in rec.items()},
            "process_memory_mib": {"rss_before": rss0 / 2**20, "rss_after": mi.rss / 2**20,
                                   "peak_working_set": None if peak is None else peak / 2**20,
                                   "note": "whole Python process incl. numpy/scipy/pandas imports, not the "
                                           "calibration layer alone"}}


def causality(trials: int = 200) -> dict:
    rng = np.random.default_rng(SEED + 1)
    checks = {"later_slots_changed": 0, "later_sessions_changed": 0}
    fails = {k: 0 for k in checks}
    for _ in range(trials):
        V, pr = session(rng)
        k = int(rng.integers(1, A.K + 1))
        base = predict_e32a(V, pr, k)
        # (b) any support slot recorded after the first k physical slots
        if k < A.K:
            W = V.copy()
            W[k:] = rng.normal(0, 50, W[k:].shape)
            checks["later_slots_changed"] += 1
            fails["later_slots_changed"] += int(not np.array_equal(predict_e32a(W, pr, k), base, equal_nan=True))
        # (c) another session processed in between (no state carried across sessions)
        V3, pr3 = session(rng)
        predict_e32a(V3, pr3, A.K)
        checks["later_sessions_changed"] += 1
        fails["later_sessions_changed"] += int(not np.array_equal(predict_e32a(V, pr, k), base, equal_nan=True))
    # (d) negative control: changing an EARLY slot must be able to change the prediction (the test has power).
    V, pr = session(rng)
    V[0] = 1.0
    W = V.copy()
    W[0] = 9.0
    power = not np.array_equal(predict_e32a(V, pr, 1), predict_e32a(W, pr, 1), equal_nan=True)
    import inspect
    structural = sorted(inspect.signature(predict_e32a).parameters) == ["V", "k", "prior"]
    return {"query_targets": "structural: predict_e32a(V, prior, k) has no target argument"
                             + ("" if structural else " -- SIGNATURE CHANGED"),
            "trials": checks, "failures": fails, "negative_control_detects_early_slot_change": bool(power),
            "passed": all(v == 0 for v in fails.values()) and power and structural,
            "scope": "the calibration layer's information set; the physiological feature extractor is not tested"}


def main() -> int:
    res = {"what": "component latency, process memory and information-time causality of the calibration layer",
           "evidence_class": "local measurement on synthetic extracted features",
           "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                        "numpy": np.__version__, "psutil": psutil.__version__},
           "load_note": "run with no other benchmark or test suite active in this session",
           "seed": SEED, "benchmark": benchmark(), "causality": causality(),
           "dominion_reference": "../dominion/LATENCY_BENCHMARK.json (22.3968 ms median, 31.5144 ms p95 end-to-end; "
                                 "unchanged)"}
    (HERE / "LATENCY_CAUSALITY.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    b = res["benchmark"]
    print({k: round(v["median"], 4) for k, v in b["ms"].items()}, "p95 total", round(b["ms"]["total"]["p95"], 4))
    print("memory", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in b["process_memory_mib"].items()
                     if k != "note"})
    print("causality", res["causality"]["failures"], "power", res["causality"]["negative_control_detects_early_slot_change"])
    return 0 if res["causality"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
