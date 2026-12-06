"""Local computational-latency benchmark of the calibration decision path (synthetic input only).

Measures, per stage, the COMPUTATION time of turning already-extracted support features into a calibrated prediction:
  parse      JSON support payload -> arrays
  estimate   per-coordinate reference estimates (POP, PERSONAL = M18 EB rule, TRIM1)       physiotrust.e31c_ambiguity
  envelope   exact b = 1 deletion envelope per coordinate                                  physiotrust.reference_stability
  mixture    convex combination with fixed weights (an illustrative weight vector, not a learned E31C result)
  decision   envelope width vs threshold, fallback flag and output record
  end_to_end all of the above
NOT measured: raw BDF reading, filtering, artefact handling or feature extraction (the physiological pipeline), and
the observation latency itself: a feature over a 10-second window cannot exist before those 10 seconds have been
recorded. This is a computational bound for the calibration layer, not a real-time physiological pipeline benchmark.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physiotrust import e31c_ambiguity as A  # noqa: E402
from physiotrust import reference_stability as RS  # noqa: E402

OUT = Path(__file__).resolve().parent / "LATENCY_BENCHMARK.json"
RULES = [("normal", 5.0), ("huber", 3.0), ("laplace", 2.0), ("zero", 1.0)] * 3
W_ILLUSTRATIVE = np.array([0.3, 0.6, 0.1])     # (POP, PERSONAL, TRIM1): illustrative only
TAU = 0.5
REPEATS, WARMUP, SEED = 300, 20, 20261206


def payload(rng: np.random.Generator, batch: int) -> str:
    sessions = []
    for _ in range(batch):
        V = rng.normal(0.2, 1.0, (A.K, A.J))
        V[rng.random(V.shape) < 0.1] = np.nan
        sessions.append({"support": [[None if np.isnan(x) else float(x) for x in row] for row in V],
                         "prior": rng.normal(0, 0.3, A.J).tolist()})
    return json.dumps({"sessions": sessions})


def stages(text: str) -> tuple[dict[str, float], list[dict]]:
    t = {}
    s0 = time.perf_counter()
    doc = json.loads(text)
    data = [(np.array([[np.nan if x is None else x for x in row] for row in s["support"]], float),
             np.array(s["prior"], float)) for s in doc["sessions"]]
    s1 = time.perf_counter()
    rules = RULES[:A.J]
    ests = [A.base_estimates(V, pr, rules) for V, pr in data]
    s2 = time.perf_counter()
    widths = [[RS.envelope(V[:, j][np.isfinite(V[:, j])], 1, prior=float(pr[j]), lam=rules[j][1],
                           kind=rules[j][0]).width if np.isfinite(V[:, j]).any() else 0.0 for j in range(A.J)]
              for V, pr in data]
    s3 = time.perf_counter()
    preds = [W_ILLUSTRATIVE @ th for th in ests]
    s4 = time.perf_counter()
    out = [{"prediction": p.tolist(), "fallback": [bool(w > TAU) for w in ws],
            "status": "degraded" if any(w > TAU for w in ws) else "ok"} for p, ws in zip(preds, widths)]
    s5 = time.perf_counter()
    t.update(parse=s1 - s0, estimate=s2 - s1, envelope=s3 - s2, mixture=s4 - s3, decision=s5 - s4, end_to_end=s5 - s0)
    return t, out


def run(batch: int) -> dict:
    rng = np.random.default_rng([SEED, batch])
    texts = [payload(rng, batch) for _ in range(REPEATS + WARMUP)]
    rec: dict[str, list[float]] = {}
    for i, txt in enumerate(texts):
        t, _ = stages(txt)
        if i >= WARMUP:
            for k, v in t.items():
                rec.setdefault(k, []).append(v * 1e3)
    tracemalloc.start()
    stages(texts[0])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"batch_sessions": batch, "repeats": REPEATS,
            "ms": {k: {"median": float(np.median(v)), "p95": float(np.quantile(v, .95))} for k, v in rec.items()},
            "end_to_end_ms_per_session_median": float(np.median(rec["end_to_end"])) / batch,
            "peak_python_heap_mib": peak / 2**20}


def main() -> int:
    res = {"what": "computational latency of the calibration layer on synthetic extracted features",
           "not_measured": ["raw BDF preprocessing and feature extraction", "physiological observation time"],
           "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                        "numpy": np.__version__},
           "shape": {"support_clips": A.K, "coordinates": A.J, "modalities": len(A.MOD_IDX),
                     "missing_fraction": 0.1, "rules": "normal/huber/laplace/zero cycled"},
           "threading": "single process, default BLAS threads", "seed": SEED,
           "results": [run(b) for b in (1, 16, 64)]}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for r in res["results"]:
        print(r["batch_sessions"], {k: round(v["median"], 3) for k, v in r["ms"].items()},
              "p95 e2e", round(r["ms"]["end_to_end"]["p95"], 3), "peak MiB", round(r["peak_python_heap_mib"], 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
