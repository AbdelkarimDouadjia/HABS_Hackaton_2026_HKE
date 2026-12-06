# FREEZE E27C: same-horizon temporal body physiology with direct ordinal supervision

Status: frozen before any real-data or mounted outcome of E27C. This is a pre-outcome successor campaign under a new
identifier; it is not an amendment of E26C. E26C (candidate 6b1f1e8, protocol LF sha256 f14de341…) is preserved
unchanged as a historical, unexecuted candidate.

## 1. Why E26C cannot run, and what replaces it

E26C required at least 12 s of usable clip (D = min(end − onset − 0.05, 120) ≥ 12). An outcome-blind duration
audit (`research/arena/challenger_a/final/feasibility/duration_audit.py`, output `DURATION_AUDIT_E26.json`) covered
the local pinned non-C1 starter release: 100 day-1 recordings, cohorts 2 and 4, 4,941 aligned trials, 0 eye-access
violations. It read no rating value.

- Declared duration is 10.0 s for every trial (source: `protocol_csv`).
- The physical onset-to-end annotation runs from 7.08 s (min) to 11.60 s (max), with p05 9.77 s and median 10.25 s.
- **Zero** trials reach 12 s. E26C would therefore have produced `insufficient_temporal_support` with no
  information about temporal physiology.
- In 6 bins of about 1.6 s, 95.7% of valid ECG windows have at least one bin with fewer than 2 beats.
  In 2 halves, 100% have at least 2 beats per half.
- A 10-s window holds a median of 2 breath peaks (p05 1, p01 0).

E26C asked whether duration beyond the first 10 s helps. That premise is unverifiable because clips are about 10 s
long. E27C asks a different, testable question:

> Within the **same** authorized observation horizon (the historical static crop), does the temporal
> arrangement of body physiology add individual ordering information beyond (Q1) the strongest
> personal-history reference T, and (Q2) an order-insensitive representation of the very same physiological
> values?

Equal acquisition duration across arms means a temporal advantage cannot come from extra observation time.

## 2. Population, pairs, folds (unchanged from E24C Part M)

- Frame: `e22_calibration.frame` over the frozen E20 extractor's valid trials (pinned non-C1 policy, Stage 0
  ≥ 150 participants and ≥ 200 videos, eye-free guard).
- Pairs: `e24c_ordinal.pairs`, within session, pos ≥ 10, different themes, oriented earlier → later. Rating ties
  (|Δr| ≤ 1e-9) are excluded identically for every arm.
- Folds: the E22 participant folds unchanged.
- Uncertainty: crossed participant × video bootstrap (`e24c_ordinal.crossed`, 1,000 draws, seeds 20261216 for
  the full population and 20261217 for U). Theme sensitivity is descriptive.

## 3. Observation crop and information time

Every arm reads exactly the crop [onset, onset + D), where D = min(10 s, end − onset − 0.05 s). That is the
E20/E24C static crop. No sample before onset is read; the 2-s pre-onset EDA window of the static extractor is
**not** used, so no claim about a resting baseline arises. No sample at or after the end-marker guard is read, and
the rating period lies after the end marker. A pair prediction uses physiology from clips a and b, both observed by
the end of clip b. It is a **retrospective conditional prediction**, not pre-viewing forecasting.

Processing per modality:

| Modality | Processing | Causality claim |
|---|---|---|
| EDA | conductance (µS) from the calibrated voltage table; 50-ms block means; causal 2nd-order 1-Hz Butterworth low-pass (`sosfilt`), initial state = steady state at the first block | Causal at the fixed-2-s-bin level: bin k depends only on samples up to its own end. Recomputing from a prefix crop reproduces the earlier bins exactly (tested). |
| ECG | the static extractor's R-peak detector (zero-phase band-pass within the crop) | crop-first only, not streaming |
| Respiration | zero-phase band-pass within the crop | crop-first only, not streaming |

Validity (outcome-blind; no rating is read):

| Block | Valid iff |
|---|---|
| EDA | D ≥ 9.5 s; < 1% of samples outside the calibration table; ≤ 50% flat steps; conductance range ≥ 1e-6 |
| ECG | D ≥ 9.5 s; the static rule holds (≥ 5 RR intervals, ≥ 80% plausible); each half [0, 5) and [5, D) has ≥ 2 valid beats |
| Respiration | D ≥ 6 s; not flat |

The 9.5-s threshold follows from the fixed 2-s grid: the last bin [8, D) must hold at least 1.5 s. It was chosen
from the duration audit and signal-processing constraints only. In the audit, 4,709 of 4,941 aligned trials had
C − 0.05 ≥ 9.5.

## 4. Representation

| Block | Order-free summaries (S) | Bins (time-ordered in P, sorted within group in O) |
|---|---|---|
| EDA | tonic = log anchor level (mean of the first 0.5 s, which precedes typical SCR latency); mean of the bin levels; mean of the bin slopes | `e27_eda_lvl_k` = mean level − anchor and `e27_eda_drv_k` = mean slope (µS/s, a causal low-passed derivative, **not** a deconvolved sudomotor driver), for fixed bins [0,2), [2,4), [4,6), [6,8), [8,D) |
| ECG | window median HR | `e27_hr_half_0`, `e27_hr_half_1` = median HR per half. No HRV statistic is computed from short windows. |
| Respiration | `e27_rsp_excursion` = log 10–90% excursion range of the band-passed trace over the whole window. It is explicitly not a per-cycle breath amplitude, because cycles are incomplete. | none |

Each per-row feature is standardised with training-fold mean/sd over valid training rows and clipped at ±5. Per
pair, Δ = z(a) − z(b). When either clip's block is invalid, that block's Δ is 0: the arm falls back to its own
history coefficients. No imputation.

## 5. Arms (smallest sufficient family; identical observations)

| Arm | Columns | Count |
|---|---|---|
| T | E24C history `[x_norm, x_pos, x_scale, x_trend, x_taste]`; reproduces `e24c_ordinal.build` T to < 1e-12 | 5 |
| S | T + Δ(order-free summaries) | 5 + 5 |
| O | S + Δ(sorted bins within each group: 5 EDA levels, 5 EDA slopes, 2 HR halves) | 5 + 5 + 12 |
| P | S + Δ(time-ordered bins) | 5 + 5 + 12 |
| P_DONOR | T + Δ(S + time-ordered bins) of pair-specific **donor** clips | 5 + 17 |

O and P receive the same values and the same column count; only chronology differs. A sorted representation is
the strongest tractable order-insensitive comparator for a linear pair model: it exposes every order statistic,
including maxima and minima. The E26C within-clip bin permutation is dropped as a comparator, because permuted
inputs are out of distribution and their loss is not evidence of temporal specificity.

Donor rule (repairs the E26C cyclic "next retained row", which could equal target b or come after b):

- donor(a) = the latest same-session row before a whose representation is complete (EDA and ECG valid);
- donor(b) = the latest such row before b that is neither a nor donor(a);
- donors are selected from positions and validity only, never from outcomes;
- both donors lie inside the pair's horizon (before the end of b), and neither is a target clip;
- if either donor does not exist, the donor Δ is 0 (history fallback); counts are reported.

Fitting: antisymmetric (no intercept) weighted logistic regression, Newton-Raphson, with participant-equal weights.
The ridge is 1e-6 on history columns and 1e-3 on physiology columns. These are fixed, not tuned, so there is no
inner selection loop.

## 6. Support gate (outcome-blind; checked before any outcome is used)

Computed by `e27c_samehorizon.support` from pid, day, pos, theme and validity flags only, over the E24C candidate
pair set before tie exclusion. A temporal-usable pair has EDA and ECG valid in **both** target clips. Pooled
features no longer count, which corrects the E26C "any finite column" gate. The gate passes iff all three hold:

| Condition | Threshold |
|---|---|
| usable pair share | ≥ 0.5 |
| participant-balanced mean usable share | ≥ 0.5 |
| participants with ≥ 1 usable pair | ≥ 50 |

If the gate fails, the label is `insufficient_temporal_support`. That is a structural outcome and says nothing
scientific about temporal information. The receipt also reports participants, sessions, videos, themes, row
validity shares, window-duration quantiles, candidate and usable pairs, participant-balanced min/p10/mean shares,
and post-tie usable counts for both evaluated populations.

## 7. Populations, contrasts, decisions

Two populations:

| Population | Pairs | Role |
|---|---|---|
| full | every untied E24C pair, with block fallback | operational |
| u | untied pairs with a complete temporal representation in both clips | the temporal question |

The receipt reports the population change (u versus full counts and shares).

Contrasts, in both populations: P−T, S−T, O−T, P−O, P−S, O−S and P−P_DONOR. Each is reported as an accuracy
difference and a log-loss reduction, with crossed 95% CIs. A secondary decision-loss comparison uses an abstention
cost of 0.35.

Q1 label (full population, P vs T; prefix `same_horizon_physiology`) and Q2 label (u population, P vs O; prefix
`temporal_order`) apply the same rules. The practical margin is MARGIN = 0.01 accuracy.

| Suffix | Condition |
|---|---|
| `_gain_excluded` | acc CI upper < MARGIN |
| `_gain_supported` | acc mean ≥ MARGIN, acc CI lower > 0, log-loss reduction CI lower > 0, and P−P_DONOR acc CI lower > 0 (in the same population) |
| `_gain_not_trial_specific` | the supported conditions hold except the donor condition |
| `_inconclusive` | otherwise |

The headline label is Q2. Q1 and Q2 are two predeclared questions, each at 95%, with no multiplicity adjustment
(stated, not hidden). Precedence: `rejected_stage0_gate`, then `insufficient_temporal_support`, then the labels
above.

Interpretation limits:
- a Q1 gain shows that same-horizon physiology with direct ordinal supervision adds ordering information; it
  does not show temporal specificity;
- an O−S gain would be distributional, not temporal;
- only P−O isolates chronology, and only between matched linear representations;
- no physiological mechanism is claimed from these contrasts.

## 8. Scope limits and computation

- No nonlinear or neural temporal model (planned "JOB C") is part of E27C. With 10-s windows, five EDA bins and two
  ECG halves, a compact nonlinear model would add flexibility without a distinct predeclared question. Any later
  such family must be frozen separately before its outcomes.
- E27C is a CPU workload. The receipt records the visible device (`device_probe`); a GPU allocation running CPU code
  is not GPU-accelerated research.
- No C1 reserve, no masked labels, no eye streams, aggregate-only outputs.
- The judging eligibility of December results is unverified; the internal December 6 target is not an official
  extension.
