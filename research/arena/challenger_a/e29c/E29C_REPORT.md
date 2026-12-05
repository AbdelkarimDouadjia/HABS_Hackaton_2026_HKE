# E29C report: reference integrity under deterministic synthetic interventions

**Evidence class: SYNTHETIC.**

- **What it is:** a simulated generative model with known interventions on the reference (support) set. No
  participant data, organizer mount, C1 reserve, masked target or eye stream was read.
- **What it is not:** real-data evidence about HABS recordings. These are measurement-level properties of *our
  implemented estimators*.
- **Population:** none. No downstream real-data endpoint was run (§6).

## Provenance

| Item | Value |
|---|---|
| Freeze | `FREEZE_E29C.md`, LF sha256 `c450a92ec5580b2b76e5b8c2c87242d3777829e4a18d88d8d2d15e1e19a51354`. Written before any E29C code; not edited afterwards. |
| Code | `e29c_witness.py` (imports, does not copy, the estimators below) and `test_e29c.py` |
| Results | `E29C_RESULTS.json` (sha256 `f5ed8ff4a96f2e86bfccee136fb273e1f71caa63f5cdc55e6f4b75979dae164f`) and `E29C_SUMMARY.json` (sha256 `c510db2044c2819fc6b0650afdd6ab3c0ecce9351ca5f72f52818d68628805f0`) |
| Branch / HEAD | `research/arena-claude-20261205` @ `4712c234a65b6152be7cb90adc968a35616e5772` (E29C files uncommitted) |
| Environment | Python 3.12 (system), numpy 1.26.4, pandas 2.2.3, scipy 1.14.1, scikit-learn 1.5.2. `PYTHONDONTWRITEBYTECODE=1` and `-B`, so no cache was written into `physiotrust/`. |

Commands:

```
cd research/arena/challenger_a/e29c
python -B e29c_witness.py          # exit 0, 46.9 s; 28 prediction checks, 2 mismatches
python -B -m unittest -v test_e29c # Ran 10 tests in 43.4 s, OK, exit 0
```

## 1. Reference estimators actually in our pipeline

| Role | Implementation | File:line | Blob at HEAD |
|---|---|---|---|
| PERSONAL (headline session-aware calibration) | `correction()`: per-coordinate sum of support residuals / (n + 5), i.e. the mean shrunk toward the population with κ = 5; available-case or strict complete-case | `physiotrust/method/calibration.py:98`, return at `:110`; applied at `:236` | `23a62948498c54dc0accc276f8dce328b68d9cd2` |
| GLOBAL (population reference) | `common()`: ridge population prediction. Residuals are `outcome/scale − prediction` in training-population SD units. | `physiotrust/method/calibration.py:28`, `:130–133` | same |
| Vendored source | `research/h100/calibration.py` (same `summed / (counts + 5.)` at `:110`) | — | `cc3afecadef647774bb219a6ee611c7a252546c5` |
| Robust rest reference | `laplace_eb_1d()` (exact shrunk median) and `huber_eb_1d()`, used for rest priors | `physiotrust/method/robust_rest_eb.py:44`, `:57` | `35cf7d46063e7ca96ff1e31d4abb9b0ffe6931bb` |
| Rest measurement | resting respiration amplitude, with chronology, identity and unit checks | `physiotrust/raw/session_rest.py` | `daf65a72edcde500c652e2c135330c2a4b261484` |
| Stimulus norm (E24C/E27C rating reference, not physiology) | `fold_norms()`: training-participant video means, leave-own-participant-out | `physiotrust/e24c_ordinal.py:56` | `1a37eedaf839dc7f4ccb9f980ed4289063a78791` |

E29C exercises `correction` through its real DataFrame interface, and `laplace_eb_1d` as ROBUST. No wrapper
re-implements either one. The tests check that PERSONAL equals sum/(n + 5), that zero support gives exactly 0, and the
channel-locality behaviour of both `missingness` settings.

## 2. Results

- **Metric:** RMSE of θ̂ − b (excess error of the normalised task value), with P = 400 simulated participants and 10
  coordinates.
- **GLOBAL:** RMSE 0.614 throughout (0.613 or 0.622 on the W4 slices), labelled `reference_unused`.
- **Labels:** frozen rule: `harmful` if E > 1.05·GLOBAL; `degraded` if E > 1.25·(the arm's own W0 RMSE); else
  `robust`.
- **GATED open:** the share of participant × coordinate cells where GATED used PERSONAL.

| Witness | PERSONAL (κ = 5 mean) | ROBUST (shrunk median) | GATED | PERSONAL strict CC | GATED open |
|---|---|---|---|---|---|
| W0 clean | 0.295 robust | 0.336 robust | 0.382 robust | 0.295 robust | 0.817 |
| W1 location +1 | 0.731 **harmful** | 0.747 **harmful** | 0.714 **harmful** | 0.731 harmful | 0.817 |
| W2 reference SD × 3 | 0.673 **harmful** | 0.607 degraded | 0.620 degraded | 0.673 harmful | 0.119 |
| W3 sparse +8 (10%) | 0.801 **harmful** | 0.377 robust | 0.537 degraded | 0.801 harmful | 0.307 |
| W4 channel-local, coordinate 0 | 1.108 **harmful** | 1.054 **harmful** | 0.998 **harmful** | 1.108 harmful | 0.830 |
| W4 channel-local, coordinates 1–9 | 0.296 robust (bit-identical to W0) | 0.337 robust (identical) | 0.384 robust (identical) | 0.296 robust (identical) | 0.816 |
| W4b channel missing, coordinate 0 | 0.405 degraded | 0.426 degraded | 0.493 degraded | 0.405 degraded | 0.585 |
| W4b channel missing, coordinates 1–9 | 0.296 robust (identical) | 0.337 robust (identical) | 0.384 robust (identical) | **0.389 degraded (NOT identical)** | 0.816 |
| W5 skewed reference | 0.296 robust | 0.362 robust | 0.486 degraded | 0.296 robust | 0.474 |
| W6 n = 0 | 0.614 (= GLOBAL exactly) | 0.614 | 0.614 | 0.614 | 0 |
| W6 n = 1 | 0.537 (not harmful) | 0.551 | 0.614 (falls back) | 0.537 | 0 |
| W6 n = 2 | 0.482 (not harmful) | 0.508 | 0.614 (falls back) | 0.482 | 0 |

**Monte Carlo uncertainty.** Participant bootstrap, 200 draws, of RMSE(arm) − RMSE(GLOBAL):

- **Cleanly signed:** every harmful or protective sign quoted above has an interval that excludes 0. Examples: W1
  PERSONAL +0.103 to +0.132; W3 PERSONAL +0.168 to +0.211; W3 ROBUST −0.249 to −0.222.
- **Sign undetermined:** the W2 ROBUST interval is [−0.023, +0.008] and the W2 GATED interval is [−0.001, +0.013].
  Both are near GLOBAL. This uncertainty is about the simulation only.

**Frozen predictions.** 28 checks, 26 matched. The 2 mismatches are reported, not re-labelled:

1. **W2 ROBUST:** predicted `harmful`, observed `degraded` (0.607 vs GLOBAL 0.614). Under a noisier reference, the
   Laplace MAP shrinks harder automatically: its data term grows only linearly in the residual, while the prior
   curvature λ is fixed. So with a noisy reference it falls back toward GLOBAL by itself.
2. **W5 ROBUST:** predicted `degraded`, observed `robust` (0.362 vs its own clean value 0.336, ratio 1.08 < 1.25). The
   median bias under Exp(1) − 1 noise is real but small after shrinkage.

## 3. Findings: implementation properties, synthetic

1. **No reference-only diagnostic can see a reference/task location mismatch (W1).**
   - Every personal arm becomes worse than not personalising.
   - The gate stays open exactly as often as when clean (0.817).
   - Implication: a reference taken from a *different* session or day must not be trusted by default. This is
     consistent with Team 19's other-day result and with E15's session-specific share (§4). The pipeline's chronological
     same-session support (`support_and_queries`, `calibration.py:61`) is the matching design choice.
2. **The headline mean-based PERSONAL arm is not robust to sparse high-amplitude reference artefacts (W3) or to a
   noisy reference (W2).**
   - It relies on upstream quality masks; E14 identifies the 150 µV peak-to-peak gate as the operative EEG mask.
   - The shrunk median (ROBUST) resists sparse artefacts: 0.377 vs 0.801.
   - Robust location is a *bounded candidate* for a future, separately frozen real-data campaign. **No gain on real
     data is claimed.**
3. **No arm dominates.**
   - PERSONAL is best on clean, skewed (W5) and low-support (W6) references.
   - ROBUST is best on W3.
   - GLOBAL is best on W1 and on the corrupted channel in W4.
   - GATED buys protection against W2/W3 with a 29% higher RMSE on clean data (0.382 vs 0.295): its tail check closes
     about 18% of clean cells. It does not protect against W1 or W4.
4. **The strict complete-case endpoint couples channels (W4b).**
   - A channel flagged missing in half the reference rows removes those rows from *every* coordinate under
     `missingness=False`. Coordinates 1–9 then lose support: 0.296 → 0.389.
   - The available-case endpoint keeps them bit-identical to W0.
   - The pipeline reports both endpoints. This property should be disclosed wherever strict-complete-case numbers are
     quoted.
5. **Shrinkage is safe at low support (W6).**
   - n = 0 gives exactly the population reference (the real zero-support path of `correction`).
   - n = 1 and n = 2 are never harmful.
6. **Corruption stays local to its channel (W4).** It does not leak into other coordinates: coordinates 1–9 are
   bit-identical to W0 for every per-coordinate arm.

## 4. Connection to prior campaigns (real data; exposed population; explanatory)

| Campaign | Record | What it showed about reference or calibration | E29C link |
|---|---|---|---|
| E13 | `physiotrust/evidence.json` claim `HABS-E13-IDENTIFIABILITY`; `physiotrust/FREEZE_E13.md` (blob `c5c68763…`) | On 20 real recordings re-extracted at gains 0.5–2: 3 of 10 targets gain-invariant, 1 log-additive (resp_log_amplitude), 6 gain-sensitive. A declared gain range keeps respiration-amplitude coverage ≥ 0.938, against 0.397 without it. | A gain difference between reference and task becomes, for the log-additive target, exactly a W1 location shift. A location-only reference absorbs a gain only when reference and task share it (same session). |
| E14 | claim `HABS-E14-EEG-GAIN-MECHANISM`; `FREEZE_E14.md` (blob `8e7365ba…`) | EEG targets lose gain invariance only through the absolute quality mask (150 µV peak-to-peak gate). A scale-free gate detects a 4× noisy channel better (0.820 vs 0.135 net) but changes features at natural gain in 63% of trials. | The quality mask is the upstream protection that the mean-based PERSONAL arm depends on (W2/W3). Changing the gate is a reference-integrity trade-off, not a free improvement. |
| E15 | claim `HABS-E15-INDIVIDUAL-PERSISTENCE`; `FREEZE_E15.md` (blob `fedc280f…`) | 8 of 10 targets carry a person-stable Day 1 → Day 2 signal (ρ 0.27–0.76). Within-session reliability exceeds the cross-day value for 7 of the 8 (up to 0.97), so part of individuality is session-specific. | This is the real-data reason why a cross-day reference behaves like W1: a session-specific location shift that no reference-only diagnostic can detect. |
| E16 | claim `HABS-E16-SPLIT-CONFORMAL`; `FREEZE_E16.md` (blob `5daa33c0…`) | A proper participant split covers 0.908 at 90% but costs +22.8% interval score [+13.1, +36.3]. Marginal intervals jointly cover only 52%. | Validity costs width. E29C does not touch intervals, but any reference corruption that biases θ̂ (W1/W3) would also undermine interval centring. |
| E19 | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` → `mounted_executions.E19`; `FREEZE_E19.md` (blob `ff2ff969…`) | Session-level assurance accepted, 0.9083 [0.8532, 0.9541]. Width ratio 2.32 vs Stage A. Adaptive support 7.44 vs K10 9.52. See `E19_FRONTIER.md`. | Fewer support clips mean each corrupted clip weighs more in sum/(n + 5). An adaptive policy depends more on artefact control. This is a design implication, not a measured effect. |

## 5. Team 19 transfer (attributed; public evidence; no code copied)

**Source:** public repository `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing`, main
`09fc4dd59a3e7377f3d6351aa5e749733922f762`, 222 participants.

- The repository has no license, so no code was copied or adapted. Only their reported findings are used, as
  hypotheses.
- Their numbers come from the mission brief and were **not re-verified in this run**.
- They are on Team 19's own pipeline and endpoint, and are not directly comparable with our units or population.

| Source result | Limitation | Implication | Our implementation | Outcome |
|---|---|---|---|---|
| Raw-rest 30-s calibration −5.8 pt [−10.4, −1.3] | Their metric and pipeline; a single analysis | An uncleaned reference can be worse than none | Our PERSONAL reference is same-session task support, not raw rest. Rest enters only through robust EB priors (`robust_rest_eb.py`). E29C W2/W3 test our estimators against a noisy or artefacted reference. | Synthetic: the mean-based PERSONAL arm is harmful under W2 and W3; ROBUST resists W3. Real-data effect on our pipeline: **untested**. |
| Blinker-type artefacts −18.3 [−25.8, −10.8] | Eye-derived. We exclude eye streams by organizer restriction, so this cannot be replicated. | Artefact-laden references can be strongly harmful | W3 (one-sided sparse high-amplitude artefacts) is the eye-free analogue | PERSONAL 0.801 (harmful) vs GLOBAL 0.614; ROBUST 0.377; GATED 0.537. Synthetic only. |
| Exploratory clean 60-s +13.1 [+8.7, +17.6] | Labelled exploratory by Team 19; selection possible | A longer, clean reference helps | W0 and W6, the support ladder | RMSE 0.614 / 0.537 / 0.482 / 0.295 at n = 0 / 1 / 2 / 10. Monotone, and never harmful at low n. No new real-data claim. |
| Other-day reference −16 to −18 | Reported as a range; their pipeline | A cross-session reference mismatches the task | W1 location mismatch, plus E15's session-specific share | Every location reference is harmful at δ = 1 and undetectable by the reference-only gate. This supports our same-session chronological support. |
| 222 participants | A different population and extraction from our mount (203 participants in E27C) | Context only | — | Not pooled or compared numerically. |

## 6. Downstream endpoint

Not run. No bounded, documented non-C1 local dataset role was used in this worktree, and the organizer mount is out of
scope for E29C. E29C is **measurement-level only**.

## Limits

- **Synthetic only.** Gaussian latent offsets (τ = 0.6) and unit noise are modelling choices. Different τ, n_ref or
  corruption sizes would change where the "harmful" thresholds fall. Each label holds only at the frozen sizes.
- **Location-only arms.** The pipeline has no per-participant rescaling, so no arm corrects a multiplicative gain
  difference between reference and task (see E13).
- **The GATED thresholds** (n ≥ 3, MAD within [0.5, 2]·σ_pop, SD/MAD ≤ 1.5) were fixed before the run and never tuned.
  The 18% false-closure rate on clean data is a property of those thresholds at n = 10.
- **Two prediction mismatches** (W2 and W5, ROBUST) are reported as such.
- **No claim** that any arm improves real-data accuracy. That would need a new, separately frozen, non-C1, dev-only
  campaign with matched keys.
