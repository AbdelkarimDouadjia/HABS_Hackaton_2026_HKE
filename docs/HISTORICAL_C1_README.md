> **Historical Archive Note:** This document preserves the earlier root README describing the historical reserved Cohort-1 (C1) conditional five-modality study (EEG, ECG, EDA, Respiration, Pupil; using post-video ratings and query-window quality). It is preserved as historical scientific evidence and is **not** a prospective eye-free four-modality result. For the current PhysioTrust eye-free four-modality system, see the repository root [`README.md`](../README.md).

---

# Selective Calibration of Multimodal Physiological Profiles During Emotional-Video Viewing

HABS Neuro-AI Hackathon 2026 · Team 30 · Multimodal AI

**When does early EEG and peripheral physiology help predict later measured physiological properties?** Our reserved C1 study tests a conditional predictor of 12 physiological features from EEG, ECG, electrodermal activity, respiration and pupil diameter. It uses observed post-video ratings, event context and recording quality derived from the query window. The setting has access to those observations when estimating the physiological features.

| Frozen C1 comparison | Normalized physiological MAE |
| --- | ---: |
| Common response | 1.261710 |
| Full personalization | 1.243343 |
| Adaptive personalization | 1.210564 |

**2.64% lower error than full personalization** on 31 separately reserved recorded IDs and 1,088 matched later trials. The paired gain was +0.0328 [0.0081, 0.0672], with 20 improved, eight worse and three tied. The common reference is participant-balanced Ridge fit to eligible development observations. Full adds the chronological early-session residual profile with support shrinkage. Adaptive scales that correction by five development-frozen modality weights.

> **Algebraic Identity Note (audited 2026-11-26):** In [`VERIFIED_AGGREGATE_RECEIPT.json`](physiology/VERIFIED_AGGREGATE_RECEIPT.json), the paired `B - D` (Full minus Adaptive) contrast is algebraically identical between `overall` (`GROUPS`) and `within_video` (`CHANGES`) because the frozen weights for EEG, ECG, and Respiration are each `1.0` (so `B == D` identically on those three modalities), while EDA and Pupil consist exclusively of within-video change coordinates (`GROUPS[m] == CHANGES[m]`). See `physiotrust/tests/test_c1_anomaly.py` for the synthetic algebraic verification.

![Aggregate reserved C1 results](physiology/figures/01_reserved_confirmation.png)

Development calibration improved physiological levels through 15 early clips on matched queries. Within-video changes were harder to improve, and the reserved adaptive-versus-common change interval includes zero. C1/C2 donor controls and literal frozen C1→C2 transfer are supporting development evidence. The latter uses early C2 physiology. Separate pre-video development comparisons favor full early calibration over common on held C1 development IDs (8 IDs, 298 queries) and in C2 transfer (24 IDs, 839 queries). Their gains concentrate in levels, and additional adaptive gains remain uncertain. The C3 matched-donor interval includes zero. Sensor fit, quality, stimulus composition and recording conditions remain confounded. No independent gain in self-reported arousal or valence was demonstrated.

## Run historical C1 verification locally

```powershell
py -3.12 -m venv .venv-review
$Python = '.\.venv-review\Scripts\python.exe'
& $Python -m pip install -r research/physiology/requirements.txt
& $Python -B -m unittest -v test_reference research.physiology.test_protocol
& $Python -B -m research.physiology smoke
& $Python -B -m research.physiology reproduce --mode statistics --archive $Archive --out "$Out/statistics.json"
& $Python -B -m research.physiology reproduce --mode predictions --archive $Archive --development $Development --labels $Labels --out "$Out/predictions.json"
& $Python -B -m research.physiology figures --result "$Out/predictions.json" --output-dir "$Out/figures"
```

Links: [Required files and reproducibility levels](physiology/REPRODUCTION_CLI.md) · [Historical Paper](physiology/SCIENTIFIC_PAPER_FINAL_REVIEW.pdf) · [Pre-video development scope](physiology/PRE_VIDEO_DEVELOPMENT.md) · [Expected aggregate receipt](physiology/VERIFIED_AGGREGATE_RECEIPT.json)
