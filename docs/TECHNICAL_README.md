> Earlier project README (stable `main` at `da196cc`, 6 December 2026). It documents the engine modules, the
> frozen studies E3 to E18 and the negative results in more detail than the main README. Links point to the
> current tree.

# PhysioTrust: Eye-Free Prospective Physiological Prediction with Calibrated Pre-Query Reliability

**HABS Neuro-AI Hackathon 2026 · Team 30 · Multimodal AI**  
Canonical repository: [`AbdelkarimDouadjia/HABS_Hackaton_2026_HKE`](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE)

> **Main Scientific Question:** For a new participant in a HABS recording session, how much early four-modality calibration (EEG, ECG, EDA, Respiration — **zero eye-tracking data**) is needed before a prospective physiological predictor can quantify how far to trust its own predictions, and enforce explicit scientific applicability boundaries through an executable **Evidence-to-Decision Gateway**?

---

## 1. What Is Known Before Prediction (Strict Pre-Video Boundary)

PhysioTrust predicts **10 normalized four-modality physiological coordinates** (4 EEG, 2 ECG, 2 EDA, 2 Respiration) for a session's later video clips (`order > 10`, first exposures) using **only** information available prior to those clips:

- **Resting-state four-modality features** (same-visit pre-video rest where available).
- **Early chronological calibration clips** (`order <= budget`, first exposures only, strictly ending before query onset).
- **Pre-video stimulus context** (video, theme, category, clip timing, order).

**Strictly excluded and programmatically refused:** eye-tracking or gaze signals (enforced at raw BDF extraction by `physiotrust/raw/guard.py` and at API/engine input validation), participant identifiers, post-video ratings, query-window quality metrics, future clips, and unsupported configurations.

---

## 2. Core Eye-Free Method & Software System

| Component | Module | Purpose |
|---|---|---|
| Guarded 4-modality raw extractor | [`physiotrust/raw/`](../physiotrust/raw/) | Per-channel guarded BDF reader for EEG, ECG, EDA, Respiration only (0 eye-channel reads; MNE removed). |
| Prospective point predictor (M18) | [`physiotrust/engine.py`](../physiotrust/engine.py), [`physiotrust/method/`](../physiotrust/method/) | Eye-free median-baseline + multimodal resting priors + out-of-fold robust Empirical Bayes personalization. |
| Pre-query reliability layer | [`physiotrust/reliability.py`](../physiotrust/reliability.py) | Participant-cluster split-conformal 80% / 90% prediction intervals, session reliability score, and 75th-percentile caution flag. |
| Reliability Passport | [`physiotrust/engine.py`](../physiotrust/engine.py) (`physiotrust.passport/1`) | Machine-readable provenance and evidence status bound strictly to the frozen evaluated configuration and calibration health. |
| Evidence-to-Decision Gateway | [`physiotrust/gateway.py`](../physiotrust/gateway.py) (`physiotrust.decision/1`) | Executable research-use contract (`RETAIN`, `FLAG_CAUTION`, `EXPLORATORY`, `REFUSE`) plus fixed-budget batch selective retention. |
| Evidence registry & capabilities | [`physiotrust/evidence.json`](../physiotrust/evidence.json), [`physiotrust/capabilities.json`](../physiotrust/capabilities.json) | 33 aggregate claims with source SHA-256 hashes (including negative results, E6–E8, E10 and E13–E18) and frozen capability gating. |
| Local API & synthetic Studio | [`physiotrust/server.py`](../physiotrust/server.py), [`physiotrust/studio/`](../physiotrust/studio/) | Standard-library HTTP API (`/api/predict`, `/api/decide`, `/api/evidence`, `/api/capabilities`) fitted on visibly synthetic data. |
| Frozen cloud studies & scorers | [`physiotrust/cloud.py`](../physiotrust/cloud.py), [`physiotrust/campaign_e6_e7.py`](../physiotrust/campaign_e6_e7.py), [`physiotrust/campaign_e8.py`](../physiotrust/campaign_e8.py), [`physiotrust/campaign_e10.py`](../physiotrust/campaign_e10.py), [`physiotrust/campaign_e13.py`](../physiotrust/campaign_e13.py), [`physiotrust/campaign_e14.py`](../physiotrust/campaign_e14.py), [`physiotrust/campaign_e15.py`](../physiotrust/campaign_e15.py), [`physiotrust/campaign_e16.py`](../physiotrust/campaign_e16.py), [`physiotrust/campaign_e17.py`](../physiotrust/campaign_e17.py), [`physiotrust/campaign_e18.py`](../physiotrust/campaign_e18.py) | Fail-closed HABS studies, each run once and scored by its frozen scorer: E3–E5 ([`FREEZE_E3_E5.md`](../physiotrust/FREEZE_E3_E5.md)), E6–E7 ([`FREEZE_E6_E7.md`](../physiotrust/FREEZE_E6_E7.md)), E8 ([`FREEZE_E8.md`](../physiotrust/FREEZE_E8.md)) E10 ([`FREEZE_E10.md`](../physiotrust/FREEZE_E10.md)) E13 ([`FREEZE_E13.md`](../physiotrust/FREEZE_E13.md)) E14 ([`FREEZE_E14.md`](../physiotrust/FREEZE_E14.md)) E15 ([`FREEZE_E15.md`](../physiotrust/FREEZE_E15.md)) E16 ([`FREEZE_E16.md`](../physiotrust/FREEZE_E16.md)) E17 ([`FREEZE_E17.md`](../physiotrust/FREEZE_E17.md)) and E18 ([`FREEZE_E18.md`](../physiotrust/FREEZE_E18.md)). |

---

## 3. Strongest Measured Eye-Free H100 Results (Exposed Development, Not Independent Holdout)

Executed once on the HABS H100 host (CPU scientific pathway, 463 s total / 259 s raw extraction; workflow run [`45691026926`](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE/actions/runs/45691026926), job `20261125T200319-2db263`, source commit `787e845`; eighth exposed non-C1 look; scored under frozen rules after verified Linux-equivalent provenance check where all 31 per-file SHA-256 hashes matched identically). Every number below is extracted by code in [`physiotrust/evidence.json`](../physiotrust/evidence.json).

### E3 — Eye-Free Raw Extraction Parity
- **Population:** 109 recorded Day-2 IDs, 4,195 queries, identical query-key fingerprint (`5f56efa2…`).
- **Numerical parity:** `identical` (max absolute discrepancy `5.2e-14`), **0 recorded eye-access violations** across 324 planned recordings (322 extracted, 14,600 rows across 203 IDs).

### E4 — Eye-Free Calibration-Budget Frontier (109 Day-2 IDs, 4,195 matched queries)

| Nominal slots | Mean usable clips | Sessions below nominal | Point MAE | 90% personal coverage | 90% interval-score gain vs global | AURC gain vs random | Frozen rules (C / P / F) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.000 | 0 | 0.965270 | 91.32% | — | −2.461% | pass / — / — |
| 1 | 0.936 | 7 | 0.961197 | 91.24% | +2.476% (CI95 > 0) | +10.093% | pass / pass / pass |
| 3 | 2.844 | 15 | 0.942485 | 91.15% | +3.137% (unresolved) | +12.289% | pass / **fail** / pass |
| 5 | 4.743 | 24 | 0.931744 | 91.25% | +5.216% (CI95 > 0) | +12.671% | pass / pass / pass |
| 10 | 9.523 | 43 | 0.918964 | 91.11% | +7.997% (CI95 > 0) | +15.407% | pass / pass / pass |

- **Primary E4 one-slot contrast (`H100-EYEFREE-E4`):** Personal 90% interval-score gain at 1 slot was positive (`+0.1985`, 95% CI `[0.0770, 0.3732]`), but point-accuracy equivalence within the frozen ±0.01 margin was **not established** (`−0.0041`, 90% CI `[−0.0107, +0.0026]`). Frozen overall E4 label: **`inconclusive`**.
- **Selective prediction (`REL-H100-B5`, budget 5):** Retaining the more reliable half yields `13.073%` lower subset MAE (`0.8099` vs `0.9317`, 95% CI `[0.0617, 0.1933]`). This is a retention-versus-error trade-off on the selected subset, not a whole-population error reduction.

### E5 — Leave-One-Cohort-Out Generalization (Day-2 Protocol, Shared Stimuli)

| Held-out cohort | Evaluable Day-2 IDs | Cold-start 90% coverage | Budget-5 personal 90% coverage | Budget-5 personal 90% interval-score gain (95% CI) |
|---|---:|---:|---:|---:|
| Cohort 2 | 88 | 93.55% | 94.19% | +0.5947 `[+0.0118, +1.1621]` |
| Cohort 3 | 21 | 92.03% | 90.92% | +0.2514 `[+0.0783, +0.4157]` |
| Cohorts 4 & 5 | 0 | — | — | Not evaluable under Day-2 protocol (all 49 C4 & 14 C5 recordings are Day-1 / Day-3) |

*Limitations:* Observed coverage under cohort shift carries no exact guarantee; all held-out query videos were seen in training; only budgets 0 and 5 were judged; the caution threshold was not tested under cohort shift. These exact Day-2 coverage gaps motivate the frozen Day-1 / 4-cohort LOCO + modality-mechanism campaign [`FREEZE_E6_E7.md`](../physiotrust/FREEZE_E6_E7.md).

---

## 4. Key Negative Results (Explicitly Preserved)

- **Uncertainty-guided acquisition failed (`NEG-GUIDED-ACQUISITION`):** Knowing a session has high uncertainty does **not** identify who benefits from additional calibration clips (pre-registered rule A1 failed on both local C2 and H100; the Gateway actively refuses `action="guided_acquisition"`).
- **Leave-one-out scale did not beat raw support magnitude for ranking (`NEG-LOO-SUPERIORITY`):** Rule S2 failed on H100 (`raw` and `personal` AURC were statistically indistinguishable).
- **M13 failed its strict advancement gate (`NEG-M13-GATE`):** M13 achieved the lowest historical strict no-eye MAE (`1.014935` vs M7 `1.045945` and M0 `1.213914`), but M7 remains the formally retained historical strict champion.
- **Previous-visit video profiles did not help (`NEG-VIDEO-PROFILE`):** Recalibrating each session outperforms transferring prior-day video response profiles; resting-state physiology carries roughly half (`0.489`) of its zero-shot benefit across visits (`REST-CROSSVISIT`), while wrong-person rest degrades accuracy.
- **Subjective emotion prediction did not establish superiority:** Neither CatBoost nor TabPFN with or without physiology improved over the historical context reference (`2.230577` MAE). PhysioTrust does **not** predict emotion, attention, memory, ad performance, or clinical status.

---

## 5. Quick Reviewer Reproduction (No Private HABS Data Required)

Using Python 3.12 with `numpy`, `pandas`, `scipy`, `scikit-learn`, `threadpoolctl`, and `pyedflib`:

```powershell
# 1. Verify aggregate evidence, print central H100 tables, and exercise the live synthetic Gateway
python -m physiotrust.tools.reproduce

# 2. Verify generated eye-free forks match their generators byte for byte
python -m physiotrust.tools.vendor_method --check
python -m physiotrust.tools.vendor_raw --check

# 3. Run the fast contract, hardening, gateway, and C1 algebraic-identity test suites
python -B -m unittest -v physiotrust.tests.test_c1_anomaly physiotrust.tests.test_hardening_and_gateway

# 4. Run the full PhysioTrust suite (engine parity, raw eye-guard, E3-E5 cloud fixture, E6-E7 fixture)
python -B -m unittest discover -s physiotrust/tests -t . -v

# 5. Launch the local Studio & HTTP API (synthetic cohort; binds to 127.0.0.1:8765)
python -m physiotrust.server --port 8765
```

**Authorized full-data reproduction (HABS host `/data` mount only):**
- **Hand-in `/data` route (`process.py`):** the frozen eye-free study E3–E5, `physiotrust.cloud.process`. It is
  frozen in [`physiotrust/FREEZE_E3_E5.md`](../physiotrust/FREEZE_E3_E5.md) and scored by `python -m physiotrust.score_cloud`.
  It is designed to reproduce the headline reliability results; it was last executed at `787e845`. A fresh run would be a new exposed
  look (it needs owner approval); its E3 parity against the pinned historical targets is scored, not assumed.
- **Completed campaigns, each run once and preserved:**
  - E6–E7: [`campaign_e6_e7.py`](../physiotrust/campaign_e6_e7.py), commit `6d3db43`.
  - E8: [`campaign_e8.py`](../physiotrust/campaign_e8.py), commit `e9d6239`.
  - E10: [`campaign_e10.py`](../physiotrust/campaign_e10.py), commit `b670df3`.
  - E13: [`campaign_e13.py`](../physiotrust/campaign_e13.py), commit `d74a5aa`.
  - E14: [`campaign_e14.py`](../physiotrust/campaign_e14.py), commit `ce9c285`.
  - E15: [`campaign_e15.py`](../physiotrust/campaign_e15.py), commit `d2104e3`.
  - E16: [`campaign_e16.py`](../physiotrust/campaign_e16.py), commit `a285275`.
  - E17: [`campaign_e17.py`](../physiotrust/campaign_e17.py), commit `7ec0fd9`.
  - E18: [`campaign_e18.py`](../physiotrust/campaign_e18.py), commit `e7ffb22`.

  Each receipt can be rescored only from a worktree at its dispatched commit.

---

## 6. Documentation & Historical Research Archive

- **PhysioTrust package & API reference:** [`physiotrust/README.md`](../physiotrust/README.md)
- **Conformal assumptions audit:** [`physiotrust/docs/CONFORMAL_ASSUMPTIONS_AUDIT.md`](../physiotrust/docs/CONFORMAL_ASSUMPTIONS_AUDIT.md)
- **Leakage route mapping:** [`physiotrust/docs/LEAKAGE_LESSONS.md`](../physiotrust/docs/LEAKAGE_LESSONS.md)
- **Local E1/E2 parity & budget results:** [`physiotrust/docs/RESULTS_E1_E2.md`](../physiotrust/docs/RESULTS_E1_E2.md)
- **Historical C1 five-modality conditional study archive (preserved, not eye-free):** [`docs/HISTORICAL_C1_README.md`](../docs/HISTORICAL_C1_README.md) · [`DATASET.md`](../DATASET.md)

The HABS recordings and participant-level derivatives are governed by [organizer access terms](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion). No HABS recordings, participant-level rows, or HABS-trained model weights are distributed in this repository.
