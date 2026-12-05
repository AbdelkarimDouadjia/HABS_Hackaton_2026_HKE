# FREEZE_E24C: response-scale-invariant individual stimulus ordering

**Status:** frozen 2026-12-05, before any E24C real-data outcome was computed or inspected.

**Implementation:** `physiotrust/e24c_ordinal.py`. Tests and adversarial simulations: `physiotrust/tests/test_e24c_ordinal.py`
and `physiotrust/e24c_synth.py`.

**Exposure:**

- The labels population (211 IDs) and the mounted population (203 IDs, a subset) are exposed, and E23C outcomes on
  them are known. E24C is therefore **explanatory, not confirmatory**.
- C1 reserve, masked organizer targets and eye streams are not used.

## 1. Question

E23C's double-difference (DD) estimand cancels additive participant, session and stimulus effects. It does **not**
cancel response-scale heterogeneity. If R = a_is + b_is·μ_v, then D = (b_is − b_js′)(μ_v − μ_w) ≠ 0 even when every
participant shares the same ordering of stimuli.

**Primary question, Part L (labels):** does a participant's own earlier same-theme rating history predict that
participant's *ordering* of two upcoming stimuli beyond the strongest non-taste reference? The reference consists of:

- population stimulus ordering;
- chronological position;
- personal response scale;
- personal lag-aware drift.

The target is invariant to every strictly increasing transformation of the participant's ratings within the session.

**Primary question, Part M (mounted physiology):** does clip physiology improve that ordering beyond the same
reference **plus** the rating-history (taste) term?

## 2. Mathematics (assumptions explicit)

**Notation:**

- **Ratings:** R_iv = f_is(L_iv), with f_is strictly increasing within session s.
- **Latent response:** L_iv = μ_v + ε_iv.

**H0, shared latent order:**

- (ε_iv, ε_iw) is exchangeable for v ≠ w.
- ε_iv is independent of μ and of the participant's history H (ratings of other items).
- The ε law is the same for all items.

**P1, ordinal invariance (exact).** Q_i(v,w) = 1[R_iv > R_iw] = 1[L_iv > L_iw] for every strictly increasing f_is.
Therefore Q, and any ordering metric computed from Q, is unchanged by personal offsets, scales or nonlinear maps.

**P2, Bayes ordering under H0.**

- **Claim:** P(Q = 1 | H) = P(ε_iw − ε_iv < μ_v − μ_w). Because ε_iw − ε_iv is symmetric, this probability is ≥ ½
  iff μ_v ≥ μ_w.
- **Consequence:** the Bayes ordering classifier for every participant and every history is the population order
  sign(μ_v − μ_w). No personal information (offset, scale, nonlinear map, earlier ratings) can raise expected
  ordering accuracy above the population order under H0.
- **Consistency:** the population mean m_v = E_i E[f_i(μ_v + ε)] is strictly increasing in μ_v (an average of
  increasing functions), so training-participant mean ratings order stimuli consistently.

**P3, DD additive cancellation (E23C).** Additive participant, participant × session and stimulus terms cancel
exactly in D.

**P4, counterexample: DD does not cancel scale.**

- **Setup:** R = a_is + b_is·μ_v (no noise).
- **Result:** D = (b_is − b_js′)(μ_v − μ_w). The predictor b̂_is·μ̂_v reaches DD concordance → 1 as b̂ → b, although
  all Q_i are identical.
- **Implemented:** as SCALE_SUP and SCALE_ROLL (Section 10).
- **Simulation A** (identical latent order, lognormal scales): E23C TASTE DD concordance 0.535 and SCALE_SUP 0.589,
  against an ordinal T − REF of −0.0001.

**Where the invariance stops (limits, stated before outcomes):**

- **Ties:** quantised ratings mean f is not strictly increasing, so ties arise and their rate depends on f. Ties are
  counted and excluded identically for every arm, and a tie-inclusive accuracy is reported.
- **Drift:** a time-varying f_is,t breaks invariance between clips at different times. It is modelled by x_pos
  (population) and x_trend (personal), with LAG as the time-matched comparator.
- **Sparse repetition:** with one rating per person × video cell, a stable person × video preference γ_iv is not
  separable from ε_iv. Only person × *theme* structure that is predictable from earlier sibling clips is
  identifiable.
- **Heteroscedastic noise:** item-dependent noise that is not exchangeable violates P2.
- **Ratings, not feelings:** recorded ratings are not latent emotional states.

## 3. Target and eligible population (fixed without outcomes)

**Frame:**

- **Rows:** the E22/E23C trial frame (first valid exposure per participant × video; E20 person-disjoint folds,
  seed 20261204, 5 folds).
- **Positions:** pos is the within-session order.
- **Query rows:** pos ≥ 10.

**Pairs:**

- **Membership:** all within-session pairs of query rows (a, b) with different themes.
- **Orientation:** pos_a < pos_b.
- **Target:** Q = 1[R_a > R_b].

**Ties:**

- **Rule:** |R_a − R_b| ≤ 1e-9 is a tie, counted and excluded for all arms.
- **Tie-inclusive accuracy:** ties count as 0.5 for every arm.

**Excluded from the primary:** no disagreement-conditioned or outcome-conditioned subset. Disagreement analyses, if
any, are labelled diagnostics.

## 4. Information boundary ("pair time")

**What features may use:**

- **History:** rows of the same session with pos < c = pos_a.
- **Norms:** training-participant stimulus norms.

**What this guarantees:**

- **Targets:** neither target rating, and no later rating, enters any feature. A test rewrites every rating at
  pos ≥ c and asserts bit-identical features.
- **Physiology arms:** these additionally use the clip physiology of a and b, recorded during the clips. They are
  therefore **retrospective-conditional** (after viewing, before rating), not pre-viewing predictions.

**Norms:**

- **Held rows:** the mean over training participants.
- **Training rows:** the leave-own-participant-out mean, so a training target never enters its own norm. This
  addresses E23C limitation 7.5.

**Consumed history per pair (reported):**

- the 10 support rows plus earlier query rows up to c − 1 (all used by scale, trend and the personal mean);
- the same-theme subset (taste);
- the nearest earlier different-theme rows (LAG).

This is a rolling-history method, **not** a five-shot method.

## 5. Features (constants fixed)

Every pair feature is a difference between item a and item b.

| Feature | Definition |
|---|---|
| x_norm | norm_a − norm_b |
| x_pos | (pos_a − pos_b)/10 |
| x_scale | (ŝ − 1)·x_norm, where ŝ = (S_xy + 5)/(S_xx + 5) is the personal slope of rating on norm over rows < c, shrunk to 1 |
| x_trend | β̂·x_pos, where β̂ = S_td/(S_tt + 1) is the personal trend of dev = r − norm over t = pos/10, rows < c, shrunk to 0 |
| x_taste | τ(θ_a) − τ(θ_b), where τ(θ) = (Σ_{rows<c, theme θ} dev − n_θ·m̄)/(n_θ + 1) and m̄ is the mean dev over rows < c |
| x_lag | as x_taste, but each same-theme history row contributes the dev of its nearest earlier *different-theme* row (time-matched, theme-free) |
| x_phys | g_a − g_b (see below) |
| x_physlag | as x_phys, but uses the previous clip's physiology |

**x_phys in detail:**

- **Score g:** a ridge fit (E20T._fit_ridge_predict: train-only median imputer, scaler, α = 10, target centred within
  training videos).
- **Input:** physiology centred on the session's support mean (pos < 10).
- **Target:** the doubly centred deviation.
- **Training-row scores:** cross-fitted over 5 inner participant folds, seed 20261210.

**x_physlag in detail:**

- **Shift:** the previous clip's physiology, pos − 1, non-wrapping and causal.
- **Centring:** on the same support mean.
- **Training:** matched, with its own scorer.

## 6. Arms (logistic, no intercept, antisymmetric; fitted on training-fold untied pairs; participant-equal weights)

| Arm | Features |
|---|---|
| B0 | x_norm |
| B1 | + x_pos |
| B2 | + x_scale |
| **REF** | + x_trend (strongest non-taste reference) |
| LAG | REF + x_lag |
| **T** | REF + x_taste (Part L candidate) |
| P0 (M) | REF + x_phys |
| **P1 (M)** | T + x_phys (Part M candidate) |
| P1S (M) | T + x_physlag (control) |

There is no hyperparameter selection. All constants are above, and L2 = 1e-6 is used for numerical stability only.

## 7. Metrics, weights, uncertainty

**Metrics:**

- **Proper score:** log loss of P(R_a > R_b).
- **Interpretable score:** ordering accuracy, where p = 0.5 counts as 0.5.

**Contrasts:**

- **Log-loss reduction:** LL_B − LL_A.
- **Accuracy difference:** acc_A − acc_B.

**Weights:** equal per participant, and equal per pair within participant.

**Uncertainty:**

- **CI:** crossed participant × video bootstrap, with pair weight w0·wp[i]·wv[a]·wv[b]. 1,000 draws, seed 20261208.
- **What the CI covers:** it is conditional on the fitted predictions.
- **Full-pipeline variability:** Part S, below.

**Descriptive:**

- ECE over 10 bins;
- coverage and accuracy of "confident" pairs (|p − 0.5| ≥ 0.1);
- tie-inclusive accuracy.

## 8. Controls

**Donor (history-matched wrong-person TASTE):**

- **What is replaced:** x_taste is taken from a donor's own same-day session at the **same cutoff c** (donor rows
  pos < c). The donor's ratings of videos a and b are excluded.
- **Donor choice:** a random non-self cyclic derangement within fold × day groups. 100 draws, seed 20261209.
- **Model:** T's fitted coefficients, unchanged.
- **Pass rule:** mean(acc_ctrl − acc_REF) ≤ 0.005.

**LAG:** a time-matched drift comparator (E23C limitation 7.2).

**P1S:** the non-wrapping physiology surrogate (E23C limitation 7.4). The historical E23C surrogate is preserved
unchanged.

## 9. Decision rules (margin = 0.01 accuracy)

**Part L** (T vs REF):

| Label | Condition |
|---|---|
| `individual_ordering_meaningful_gain_excluded` | acc CI upper < 0.01 |
| `individual_ordering_supported` | log-loss-reduction CI lower > 0, **and** acc mean ≥ 0.01, **and** (T − LAG) acc CI lower > 0, **and** the donor control passes |
| `control_failed` | the support conditions hold but the donor control fails |
| `inconclusive` | otherwise |

The flag `nonzero_below_margin` is set when the label is "excluded" but both the acc and the log-loss CIs are above
0.

**Part M** (P1 vs T):

| Label | Condition |
|---|---|
| `physiology_ordering_meaningful_gain_excluded` | acc CI upper < 0.01 |
| `physiology_ordering_gain_supported` | log-loss-reduction CI lower > 0 **and** acc mean ≥ 0.01 |
| `inconclusive` | otherwise |

**Part M additional reporting:**

- **Trial-specific:** a supported result is called trial-specific only if (P1 − P1S) acc CI lower > 0.
- **Part L label:** also reported on the mounted population (secondary).
- **P0 − REF:** reported as secondary.

## 10. Secondary: E23C scale challenge (Part L only; descriptive with CI; not decision-bearing)

**Setup:** E23C's exact DD design (same frame, folds, quadruples, weights, bootstrap seed 20261206, 1,000 draws) is
re-scored with pure-scale predictors.

**Predictors:**

- **SCALE_ROLL:** ŝ(rows < own pos)·norm.
- **SCALE_SUP:** ŝ(support rows)·norm.

**Contrasts:** SCALE − T0, TASTE − SCALE_ROLL, and SCALE_ROLL − DRIFT.

**Reproduction check:** TASTE − T0 must reproduce E23C Part L (+0.0767).

**Reading:**

- **High SCALE concordance:** scale heterogeneity is a live explanation of DD signal.
- **TASTE − SCALE_ROLL CI above 0:** TASTE carries DD information beyond pure rolling scale. This is still not proof
  of ordinal preference, which is what Part L tests.

## 11. Part S (full-pipeline sensitivity; descriptive)

T − REF point estimates (accuracy and log-loss reduction) are computed under 10 alternative person-fold assignments,
seeds 1–10.

## 12. Synthetic validation (no HABS evidential weight)

**Simulations** (`test_e24c_ordinal.py`):

- **A:** affine scale.
- **B:** nonlinear monotone.
- **C:** planted person × theme order.
- **D:** random-walk drift, noise and 20% missingness.
- **E:** physiology that is person identity, person scale or scale × stimulus, plus a positive control
  (person × theme physiology).

**Observed before freezing (development of the method on synthetic data only):**

| Simulation | Result |
|---|---|
| A | T − REF = −0.0001 [−0.0011, +0.0009] (excluded); E23C-TASTE DD 0.535 and SCALE_SUP DD 0.589 |
| B | T − REF = −0.0001 (excluded) |
| C | +0.0177 [+0.0104, +0.0290] (supported); donor control −0.014 |
| D | +0.0000 (excluded) |
| E (person-level physiology) | P1 − T within ±0.001 (excluded) |
| E positive control | +0.040 (supported, trial-specific) |

## 13. Part M execution

**Campaign:** Part M runs only through an organizer-mounted campaign at an exact candidate revision.

**Requirements:** exact-revision owner approval, one neutral dispatch owner, no overlapping organizer jobs, and the
hand-in route restored afterwards.

**Status at freeze:** not authorized for dispatch. The dispatch request is prepared separately.

## Amendment A1 (2026-12-05, after the Part L run, before any Part M outcome): naming only

**Change:** the Part M physiology arms are renamed P0 → **PH0**, P1 → **PH1** and P1S → **PH1S**. The contrasts
become `PH1_vs_T`, `PH1_vs_PH1S` and `PH0_vs_REF`.

**Reason:** the receipt writer's privacy guard (`cloud.CODE_PATTERN = \bP[0-9]+\b`) correctly refuses any output
containing participant-code-shaped tokens, and the names "P0" and "P1" matched it. Definitions, features, rules and
constants are unchanged.

**Effect on Part L:**

- **Unaffected:** Part L has no physiology arms.
- **Recorded binding:** Part L recorded the pre-amendment protocol hash `048dbb1a…` at code `de45dc9`.
- **Pinned for Part M:** the post-amendment hash.
