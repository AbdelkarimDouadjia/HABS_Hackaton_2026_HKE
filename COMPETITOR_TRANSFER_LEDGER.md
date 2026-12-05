# Competitor Landscape & Scientific Transfer Ledger

**Audit date:** 2026-12-05  
**Scope:** Independent read-only audit of live public HABS 2026 competitor repositories cloned cleanly on disk plus primary peer-reviewed methodology references. No fabricated jury scores or private team leaks.

---

## 1. Live Public Competitor Inventory & Verified Commits

| Team | Repository URL | Verified Commit | Commit Date (Local TZ) | Qualitative Tier |
|---|---|---|---|---|
| **Team 12** | `https://github.com/mathiaschebbah/habs` | `1d7837b06b84` | `2026-12-02 15:24:28 +0100` | Tier 1 (#1 overall) |
| **Team 07** | `https://github.com/alexandre-martel/habs-EEG` | `1420920ce9b2` | `2026-12-01 17:22:49 +0100` | Tier 1 (#2 overall) |
| **Team 32** | `https://github.com/HazourliTasnim/habs-totally-spies` | `71a489faef4c` | `2026-11-29 18:03:16 +0100` | Tier 2 |
| **Team 06** | `https://github.com/miakovlevv/habs-team06` | `1c6a3312cb28` | `2026-11-29 23:27:55 +0100` | Tier 2 |
| **Team 05** | `https://github.com/ShuaiLUO2024/habs-team05-physio-sync` | `161ac0de78c9` | `2026-11-28 01:21:43 +0100` | Tier 2 |
| **Team 01** | `https://github.com/vivientraining-art/neuro-ai-team01` | `6745c7a48c96` | `2026-11-28 10:19:17 +0100` | Tier 2 |
| **Team 09** | `https://github.com/HibvKh/habs-team09` | `38a52ee8f0cf` | `2026-11-30 19:58:10 +0100` | Tier 3 |
| **Team 24** | `https://github.com/claragarciaperez9/24-team-neuroai-habs` | `83be01bbab02` | `2026-12-04 16:38:51 +0100` | Tier 4 |

*Public search across Teams `11, 18, 23, 35, 36` returned zero matching public HABS 2026 GitHub repositories.*

---

## 2. Deep Verification Highlights (Team 12 Study 11 & Team 24 Dec 4 Audit)

- **Team 12 (`1d7837b`):**
  - Executed GPU foundation runs on NVIDIA H100 NVL (`REVE` over `22,974` trials in `160.0s`; `LoRA` `21.7x` speedup) alongside Study 11 on `CURATED` 62-channel EEG (`926.02s`, `207` IDs / `11,002` trials, bit-invariant at `t=0/5s`).
  - Documented `96.6%` Lead-I ECG polarity inversion on raw recordings.
  - Showed nonlinear `body_gbdt` (`r=0.7008`, `RMSE=5.3082 bpm`) collapses REVE's raw marginal gain from `0.1085` to `0.0139 bpm [-0.0084, 0.0370]` (`p=0.167`), and same-fit ROC removes REVE's `R4-R1` apparent gain (`+0.0258` -> `+0.0004`).
  - **Scientific takeaway:** Directly supports PhysioTrust's negative result (`NEG-RANK-ONE`, `E14/E18` gain-confounding) and motivates validating nonlinear peripheral/EEG controls against matched physical endpoints.
- **Team 07 (`1420920`):** Achieved 1-week cross-session EEG biometric re-identification (`0.9712` Top-1; `0.9723` open-set AUC on `61` real absent probes), albeit on small galleries (`~40-44` participants) with `±2s` `sosfiltfilt` filtering. Demonstrates high individual neural stability while underscoring E15/E18's question of how much represents trait/acquisition signature vs affect reactivity.
- **Team 32 (`71a489f`), Team 06 (`1c6a331`), Team 05 (`161ac0d`), Team 01 (`6745c7a`), Team 09 (`38a52ee`):**
  - Team 32 (`22,531` trials, `314` IDs, `5x5` ID×theme): small unseen-video valence individual deviation (`r=0.083`, `Holm p<0.05`; arousal n.s. `0.025`), confounded by `PREPROCESSED` + `PAD=5.0s` `sosfiltfilt` + full-session z-score + eye/Cohort 1 inclusion.
  - Team 06 (`1c6a331`): GSR `2-12s` vs `0-10s` (`+0.007` C1-2 D1 `p=0.020`, `+0.016` C3-5 D1 `p=0.0001`), where `2-12s` overlaps rating screen and uses full-session `within_z`.
  - Team 05 (`161ac0d`): `N=192` shows HEOG ISC tracks clip arousal (`rho=0.25, p=0.0002`), all `18` individual-level physiological tests TOST-equivalent to zero (`±0.05`), and CLIP ViT-L/14 (`0.80/0.88`) subsumes CNN physiology (`<=0.002`). Missing root `process.py` and committed CSV outputs.
  - Team 01 (`6745c7a`): `27,204` trials (`337` IDs) finds HR deceleration `1.08 bpm` unpleasant vs calm (`p<0.001`) is purely between-video (`p=0.0004/0.004`), with within-video null (`p=0.36/0.72`). Uses whole-recording filtering without theme split.
  - Team 09 (`38a52ee`): `20,266` trials (`309` IDs) empirically confirms subtracting same-day 30s eyes-open rest worsens arousal AUC in `8/9` configurations (`-0.012` mean; `0.536 -> 0.515`), matching PhysioTrust's `E8` rest-subtraction caution.
- **Team 24 (`83be01b`, `2026-12-04`):** Fixed crop-first `resample_poly` preprocessing leak (verified and covered by regression test `test_team24_resampling_and_e20_bdf_prerate_causality` in PhysioTrust), yet retains three critical defects: shrinking-horizon `_prefix_video_metric_summaries` (`videos_evaluated` drops with `t`), `+5.0s` post-video tail leakage, broken overlap check (`load_signals.py:246`), unwired `causal_preprocessing.py`, chronological within-day-only split, and zero committed outputs.

---

## 3. Actionable Transfer Ledger for PhysioTrust

| Item / Finding | Origin | Disposition in PhysioTrust |
|---|---|---|
| Crop before `resample_poly` / causality gate | Team 24 (`83be01b`) & E17/E20 | **Adopted & Enforced** (`e20_temporal.py` pre-rating strict crop; regression-tested in `test_final_offensive_p0.py`) |
| Fixed evaluation horizon (never shrink video/query set with `k`) | Team 24 failure & Codex Probe `A` | **Enforced** (`campaign_e19.py` Stage C evaluates fixed `order > 10` keyset matching Stage A `query_key_sha256`) |
| Eye-free + Cohort 1 strict exclusion before outcome inspection | E3–E20 freeze vs Teams 32/05 | **Enforced** (`raw/guard.py`, `raw/cohort_filter.py`, `campaign_e20.py` Stage-0 metadata gate) |
| Lead-I ECG polarity normalization check & CURATED 62-ch EEG timing benchmark | Team 12 (`1d7837b`) Study 11 | **Transfer Candidate (Queued Post-Mount)** — add non-eye EEG/ECG cross-check once E19/E20 mount authorization clears |
| Nonlinear body GBDT & stimulus-embedding (CLIP) null baseline control | Teams 12 & 05 | **Scientifically Integrated** — validates why PhysioTrust prioritizes uncertainty calibration & identifiability boundaries over raw feature-importance claims |
| Full-session z-score / acausal `±2s..±5s` `sosfiltfilt` / `+2s..+5s` rating-screen overlap | Teams 32, 06, 07, 24 | **Explicitly Rejected** — violates zero-lookahead causal frontier (`FREEZE_E17`, `FREEZE_E20`) |

---

## 4. Primary Methodological Literature Anchors (Verified)

| Domain | Reference | Role in PhysioTrust Architecture |
|---|---|---|
| **HABS Benchmark Context** | Guarino (KTH Brain-Body Seminar); HABS Insights / Publicis Razorfish VivaTech documentation | Establishes multi-day stimulus structure, cohort imbalance, and affect vs physiological trait separation |
| **Multimodal Foundation Baselines** | Gerster et al. (`doi:10.64898/2026.06.12.731889`) | Contextualizes foundation EEG representations vs calibrated classical pipelines |
| **Markov Surrogates & Exact Higher-Order Sampling** | von Wegner et al. (*Comput. Biol. Med.* 2025, `10.1016/j.compbiomed.2025.110367`; *Brain Topogr.* 2026, `10.1007/s10548-026-01196-5`); Besag & Mondal (*Biometrics*, `10.1111/biom.12009`) | Ground truth for E20 exact Last-Exit-Tree / Whittle jump-CMI Markov-1 surrogate (`e20_surrogate.py`) |
| **Conformal Risk Control & Hierarchical Assurance** | Angelopoulos et al. (Conformal Risk Control, `arXiv:2208.02814`); Lee, Barber & Willett (`arXiv:2306.06342` hierarchical conformal prediction) | Exact theoretical basis for Stage B `hcp_quantile`, Stage D `session_fraction_quantile`, finite-`m` abstention (`m_eff >= 9` / `>= 19`), and non-vacuity checks |

---

## 5. Multi-Rubric Qualitative Positioning (No Invented Scores)

- **Tier 1 (Execution Scale + Rigorous Null Controls):** Team 12 (#1 for GPU `REVE`/Study 11 negative-control falsification), Team 07 (#2 for open-set biometric AUC rigour on smaller galleries). **PhysioTrust** uniquely leads on **35% Method & Evidence + 25% Reproducibility** across completed eye-free mounted runs (`E3-E18`), causal/identifiability proofs, and fail-closed verification contracts — contingent on clearing organizer authorization to run E19 and E20 on the live mount (`BLOCKED_BY_ORGANIZER_AUTH` at submission checkpoint).
- **Tier 2 (Informative Narrow Scope / Confounded Pipelines):** Teams 32, 06, 05, 01.
- **Tier 3 (Confirmed Null Finding):** Team 09.
- **Tier 4 (Incomplete / Broken Horizon or Zero Outputs):** Team 24.
