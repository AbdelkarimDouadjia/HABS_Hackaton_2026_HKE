# Latency & Memory Benchmark — Section 26 (E25-B, Neon / CHALLENGER_B)

**Module:** [`physiotrust/benchmark_latency_e25b.py`](../../physiotrust/benchmark_latency_e25b.py) · **Machine-Readable Data:** [`LATENCY_BENCHMARK.json`](./LATENCY_BENCHMARK.json)

---

## Hardware, Scope & Stage-Separation Disclosures

- **Measured CPU Hardware & Runtime:** `Windows-11-10.0.26300-SP0`, `Intel64 Family 6 Model 142 Stepping 10, GenuineIntel` (`8` logical CPUs), `Python 3.12.1`, `NumPy 2.4.6`, SciPy HiGHS MILP (`1.17.1`).
- **Canonical Target Dimensionality:** **`J = 10`** real PhysioTrust targets (`4` EEG + `2` ECG + `2` EDA + `2` Respiration).
- **Extraction vs Inference Boundary:** Raw BDF file decoding and signal feature extraction are **excluded** from per-query inference timing.
- **Window Horizon vs Compute Latency:** The `10`-second physiological sliding window is an *observation acquisition horizon*; the sub-millisecond conformal/gating stack (`0.44 ms` sum median) and `~343 ms` full prediction stack execute *after* window features arrive.

---

## 1. Per-Query Online Stack (All 8 Components) & Offline HiGHS MILP

| Component | Iterations | Median Latency (`ms`) | p95 Latency (`ms`) | Max (`ms`) | `tracemalloc` Peak (`KiB`) |
|---|---|---|---|---|---|
| `1_eb_support_rest_baseline` | `150` | `5.504` | `10.449` | `14.427` | `35.74` |
| `2_m18_population_baseline_predict_1q` | `30` | `337.335` | `518.799` | `544.453` | `520.16` |
| `3_sigma_prior_scale_compute` | `150` | `0.087` | `0.091` | `0.161` | `5.06` |
| `4_causal_prefix_stopping_policy` | `150` | `0.084` | `0.088` | `0.100` | `4.45` |
| `5_capped_interval_construction_1q` | `150` | `0.010` | `0.013` | `0.034` | `3.16` |
| `6_declared_budget_and_eligibility_gate` | `150` | `0.021` | `0.022` | `0.026` | `3.98` |
| `7_feasibility_nonconformity_R_1q` | `150` | `0.214` | `0.256` | `0.428` | `6.91` |
| `8_evidence_state_classification_1q` | `150` | `0.031` | `0.063` | `0.140` | `2.80` |
| **Total 8-Component Sum** | — | **`343.287 ms`** | **`529.782 ms`** | — | — |
| **Conformal + Gating + Evidence Subset (`3..8`)** | `150` | **`0.447 ms`** | **`0.533 ms`** | — | — |
| **`offline_fit_milp_j10` (FIT HiGHS MILP)** | `15` | **`167.929 ms`** | **`295.579 ms`** | `299.080` | `2,042.68` |

---

## 2. Live `C2` Causal Prefix Replay (`k = 1 .. 10`, `25` iterations each)

| Prefix Step `k` | Median (`ms`) | p95 (`ms`) | `tracemalloc` Peak (`KiB`) |
|---|---|---|---|
| `1` | `4.985` | `6.137` | `44.11` |
| `2` | `9.148` | `11.296` | `59.06` |
| `3` | `14.521` | `22.916` | `51.93` |
| `4` | `18.797` | `22.765` | `78.39` |
| `5` | `46.434` | `50.957` | `81.39` |
| `6` | `29.866` | `59.069` | `66.90` |
| `7` | `34.757` | `43.892` | `89.60` |
| `8` | `73.530` | `94.076` | `80.91` |
| `9` | `41.479` | `54.982` | `91.65` |
| `10` | `84.866` | `92.378` | `99.44` |
