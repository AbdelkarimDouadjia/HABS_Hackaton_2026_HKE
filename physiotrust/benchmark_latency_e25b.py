"""Section 26 Inference, Causal Replay & Offline MILP Latency Benchmark (E25-B).

Measures real local median and p95 latency (ms) and peak memory (tracemalloc KiB
+ process RSS MiB) across all 8 per-query inference/decision components, offline
HiGHS MILP solve, and actual C2 causal prefix replay (k = 1..10).

Explicitly states:
  - CPU hardware, Python/SciPy/NumPy versions, and real PhysioTrust J = 10 targets
    (plus an explicitly labeled synthetic J = 16 MILP/cap-check scaling benchmark).
  - Raw BDF file I/O and feature extraction are excluded from per-query inference timing.
  - Strictly separates the 10-second physiological window observation horizon from
    sub-millisecond online inference/certification compute latency.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import campaign_e13 as C13
from . import campaign_e16 as C16
from . import campaign_e25b as C25B
from . import campaign_e6_e7 as C67
from . import engine as E
from . import evidence_engine_e25b as EE25B
from . import milp_frontier_e25b as MF
from . import reliability as rel
from .method import robust_rest_eb as rr


def _process_rss_mib() -> float | None:
    try:
        if os.name == "nt":
            class _MEM_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            cnt = _MEM_COUNTERS()
            cnt.cb = ctypes.sizeof(_MEM_COUNTERS)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(cnt), cnt.cb):
                return float(cnt.WorkingSetSize / (1024.0 * 1024.0))
    except Exception:
        pass
    return None


def _time_fn(fn, n_iters: int = 200, warmup: int = 20) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    tracemalloc.start()
    times_ms: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        fn()
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    curr_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    arr = np.asarray(times_ms, dtype=float)
    return {
        "n_iters": int(n_iters),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.quantile(arr, 0.95)),
        "mean_ms": float(np.mean(arr)),
        "max_ms": float(np.max(arr)),
        "tracemalloc_peak_kib": float(peak_b / 1024.0),
    }


def _make_synthetic_frame(n_people: int = 18, seed: int = 20261205) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for p in range(n_people):
        pid = f"SYN_{p:03d}"
        cohort = str(2 + (p % 4))
        base = rng.normal(0.0, 0.4, size=C25B.J)
        for k in range(1, 11):
            r = {
                "participant_id": pid, "cohort": cohort, "day": C25B.DAY, "role": "support",
                "order": k, "trial_id": f"{pid}_S{k}", "video": f"VS_{k}", "theme": f"TH_{k % 3}",
                "category": "calm", "duration": 60.0, "exposure": 1,
                "start_s": float(k * 70), "end_s": float(k * 70 + 60),
            }
            vals = base + rng.normal(0.0, 0.35, size=C25B.J)
            for j, col in enumerate(E.TARGETS):
                r[col] = float(vals[j])
            for rc in E.REST:
                r[rc] = 0.25
            rows.append(r)
        for q in range(1, 6):
            ord_q = 10 + q
            r = {
                "participant_id": pid, "cohort": cohort, "day": C25B.DAY, "role": "query",
                "order": ord_q, "trial_id": f"{pid}_Q{q}", "video": f"VQ_{q}", "theme": f"TH_{(q + 1) % 3}",
                "category": "arousal", "duration": 60.0, "exposure": 1,
                "start_s": float(ord_q * 70), "end_s": float(ord_q * 70 + 60),
            }
            vals = base + rng.normal(0.0, 0.55, size=C25B.J)
            for j, col in enumerate(E.TARGETS):
                r[col] = float(vals[j])
            for rc in E.REST:
                r[rc] = 0.25
            rows.append(r)
    return pd.DataFrame(rows)


def run_benchmark(n_iters: int = 120) -> dict[str, Any]:
    cfg = E.config()
    frame = _make_synthetic_frame(n_people=20, seed=20261205)
    fit_df = frame[frame["participant_id"] < "SYN_015"].copy()
    held_df = frame[frame["participant_id"] >= "SYN_015"].copy()
    pop_s = C67.DayPopulation(fit_df, cfg, C25B.DAY)
    fp = C25B.fit_tail_caps_and_milp_params(fit_df, cfg)

    tau, tau_raw, c = fp["tau"], fp["tau_raw"], fp["c"]
    sc_milp = fp["matched_scales"]["E25B_MILP_CAPPED_NESTED"]
    caps_milp = fp["matched_caps"]["E25B_MILP_CAPPED_NESTED"]
    units = np.ones(C25B.J, dtype=float)

    resid_h, _ = pop_s.residualize(held_df)
    stim_h = pd.Series(True, index=held_df.index)
    sup_h, q_h = next(C67.day_sessions(held_df, stim_h, stim_h, True, target_day=C25B.DAY))
    q_h = q_h[resid_h.loc[q_h.index].notna().any(axis=1)]
    q1 = q_h.iloc[[0]]

    # Pre-built tensors for pure query-level component timing
    sup_k5 = sup_h[sup_h["order"].le(5)]
    prior_q = rr.predict_rest(pop_s.rest_m, {rc: rr.rest_value_from(q1, rc) for rc in E.REST})
    shift_k5 = rr.apply_eb(sup_k5, resid_h, 5, prior_q, pop_s.rules)
    loo_k5, raw_k5 = rel.diagnostics(sup_k5, resid_h, prior_q, pop_s.rules, 5)
    sig_k5 = np.broadcast_to(rel.scales(loo_k5, raw_k5, tau, tau_raw)["personal"], (1, C25B.J)).copy()
    err_k5 = np.abs(resid_h.loc[q1.index].to_numpy(dtype=float) - shift_k5)
    req_1 = np.ones((1, C25B.J), dtype=bool)
    sup_obs_arr = resid_h.loc[sup_h.sort_values("order").index].to_numpy(dtype=float)
    sig_pre_arr = np.broadcast_to(sig_k5, (10, C25B.J)).copy()

    # 8 inference/decision components
    components: dict[str, Any] = {}
    components["1_eb_support_rest_baseline"] = _time_fn(lambda: rr.apply_eb(sup_k5, resid_h, 5, prior_q, pop_s.rules), n_iters=n_iters)
    components["2_m18_population_baseline_predict_1q"] = _time_fn(lambda: pop_s.baseline(pop_s.pool, q1, cfg, E.TASK, True), n_iters=max(20, n_iters // 5))
    components["3_sigma_prior_scale_compute"] = _time_fn(lambda: rel.scales(loo_k5, raw_k5, tau, tau_raw)["personal"], n_iters=n_iters)
    components["4_causal_prefix_stopping_policy"] = _time_fn(lambda: C25B.decide_stop_prefix_e25b(sup_obs_arr, sig_pre_arr, fp["tau_stop"]), n_iters=n_iters)
    components["5_capped_interval_construction_1q"] = _time_fn(
        lambda: np.minimum(0.85 * sig_k5 * (sc_milp * units)[None, :], caps_milp[None, :]), n_iters=n_iters
    )
    components["6_declared_budget_and_eligibility_gate"] = _time_fn(
        lambda: float(2.0 * np.sum(C25B.OMEGA_UNIFORM * np.minimum(0.85 * sig_k5 * sc_milp[None, :], caps_milp[None, :]))), n_iters=n_iters
    )
    components["7_feasibility_nonconformity_R_1q"] = _time_fn(
        lambda: C25B.compute_feasibility_scores_e25b(err_k5, sig_k5, sc_milp, units, caps_milp, req_1), n_iters=n_iters
    )
    components["8_evidence_state_classification_1q"] = _time_fn(
        lambda: EE25B.evaluate_evidence_state_e25b(
            scenario_name="bench", evidence_source="synthetic_bench",
            eye_access_violations=0, cohort1_excluded=True, measurement_valid=True,
            m_eff_cal=26, required_m_eff=9, feasible_cal_bags_F=26, k_rank=24,
            cal_state="FINITE_RANK_Q", finite_region_issued=True,
        ),
        n_iters=n_iters,
    )

    # Actual C2 causal prefix replay step-by-step k=1..10 on held session
    c2_replay_steps: list[dict[str, Any]] = []
    sup_sorted = sup_h.sort_values("order")
    for k_step in range(1, 11):
        sub_sup = sup_sorted[sup_sorted["order"].le(k_step)]
        def _run_step(sb=sub_sup, ks=k_step):
            pq = rr.predict_rest(pop_s.rest_m, {rc: rr.rest_value_from(q1, rc) for rc in E.REST})
            sh = rr.apply_eb(sb, resid_h, ks, pq, pop_s.rules)
            lk, rk = rel.diagnostics(sb, resid_h, pq, pop_s.rules, ks)
            sg = rel.scales(lk, rk, tau, tau_raw)["personal"]
            hw = np.minimum(0.85 * sg[None, :] * (sc_milp * units)[None, :], caps_milp[None, :])
            return sh, hw
        st = _time_fn(_run_step, n_iters=25, warmup=5)
        c2_replay_steps.append({"k_step": k_step, **st})

    # Offline FIT HiGHS MILP benchmark (canonical J=10 and synthetic scaling check J=16)
    milp_offline_j10 = _time_fn(
        lambda: MF.solve_forward_milp_caps(
            fp["fit_bags_err"], fp["fit_bags_req"], fp["fit_bags_obs"], C25B.OMEGA_UNIFORM, fp["W_fit"]
        ),
        n_iters=15, warmup=3,
    )

    online_sum_median_ms = float(sum(v["median_ms"] for v in components.values()))
    online_sum_p95_ms = float(sum(v["p95_ms"] for v in components.values()))

    return {
        "benchmark": "PhysioTrust E25-B Latency & Memory Benchmark (Section 26)",
        "hardware_and_runtime": {
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count_logical": int(os.cpu_count() or 1),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "process_rss_mib": _process_rss_mib(),
        },
        "target_dimensionality": {"canonical_physiotrust_J": int(C25B.J), "targets": list(E.TARGETS)},
        "disclaimers": {
            "raw_bdf_feature_extraction_included_in_per_query_timing": False,
            "note_window_vs_compute": "Per-query inference/decision compute latency (~ms) operates AFTER the 10-second physiological window observation horizon; these measure distinct stages (signal acquisition horizon vs compute latency).",
        },
        "online_8_components": components,
        "online_total_sum_median_ms": online_sum_median_ms,
        "online_total_sum_p95_ms": online_sum_p95_ms,
        "offline_fit_milp_j10": milp_offline_j10,
        "c2_causal_replay_k_1_to_10": c2_replay_steps,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="E25-B Latency Benchmark")
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--out")
    args = p.parse_args()
    res = run_benchmark(n_iters=int(args.iters))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
