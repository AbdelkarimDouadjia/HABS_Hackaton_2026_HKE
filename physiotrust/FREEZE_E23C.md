# FREEZE E23C: Is there person × stimulus (interaction) evidence beyond additive person, session and stimulus effects?

- **Frozen:** 2026-12-05 by CHALLENGER_A ("C" = Claude), before any E23C outcome was computed.
- **Base:** branch `research/arena-claude-20261205` at `2de3750`.
- **Campaign identifier:** `E23C`. It is unique in this repository, and the files are new; E22 files are not reused.
- **Exposure:** every population used here has been inspected before (E20, E22, CHALLENGER_A labels). This is
  **explanatory, not confirmatory**.

## 1. Question and decomposition

Model the rating as

> **R(i,v,s) = μ + a_i + b_{i,s} + c_v + γ_{iv} + e_{ivs}**

where:

- a_i is the person's level;
- b_{i,s} is the person × session shift;
- c_v is the stimulus effect;
- γ_iv is the person × stimulus interaction;
- e is occasion noise.

**Within-video between-person concordance** (the E20 and E22 estimand) is driven by a_i + b_{i,s} + γ_iv. A
predictor can score well on it by knowing only a person's average. This is why CAL-5 dominated in E22.

**Double difference (DD).** Take participants i ≠ j in the same person-disjoint fold. Each has rated videos v ≠ w
within a single session of their own (i and j may come from different days):

> **D = (R_iv − R_iw) − (R_jv − R_jw) = (γ_iv − γ_iw − γ_jv + γ_jw) + (Δ of order effects) + noise.**

μ, a, b and c cancel exactly.

**Identity (implementation check, not a finding).** Suppose a predictor has the additive form p_iv = f_i,s + g_v.
Its predicted DD is exactly 0 for every quadruple, so its DD concordance is exactly 0.5. This holds for norms,
CAL-k offsets, person means and session means.

**Non-identifiability (stated before outcomes).**

- **Where it comes from:** with one rating per person × video cell, γ_iv and e_ivs are not separately identifiable.
  Only their sum is.
- **The evidence:** the outcome-blind structure check found 30 repeated cells (13 IDs, 9 videos) in the labels
  population.
- **Consequence:** this design cannot estimate a retest-reliability ceiling for interaction prediction.
- **What the data still identify:** themes contain exactly 3 videos (84 themes), so a **theme-level** interaction
  τ_iθ is identifiable from sibling videos of the same theme. TASTE uses this.

## 2. Population and quadruples

**Part M (mounted, primary):** E22's `frame()` unchanged. That covers E20's valid-trial rule, first valid exposure,
E20 person-disjoint folds (seed 20261204), and positions per participant × day by `order`.

**Part L (labels, local):** CHALLENGER_A's `load()` unchanged, with 211 authoritative IDs and SHA-256 mod-5 folds.

**Eligible quadruple (i, j, v, w):**

1. i ≠ j, both in the same fold.
2. v ≠ w, and both are query rows (position ≥ 10) of **one** session of i and of **one** session of j.
3. theme(v) ≠ theme(w). This keeps any target rating out of a TASTE prediction in the same quadruple.
4. D ≠ 0. Ties in D are excluded and counted.

**Weighting:** each unordered video pair {v,w} gets equal total weight, pooled across folds. Within a pair, each
participant-pair comparison gets equal weight.

**Score:** 1 if sign(D̂) = sign(D), 0.5 if D̂ = 0 exactly, and 0 otherwise.

**Matched denominator:**

- **When a row is unavailable:** any arm returning a non-finite prediction for that row.
- **The rule:** an unavailable row is dropped for **all** arms, and the count is reported.
- **Fail-closed:** if more than 0.5% of query rows are unavailable, the result is `availability_failure`.

## 3. Arms

**Ridge setup:** Ridge with alpha 10, E20's `_fit_ridge_predict`, and a train-only imputer and scaler. Training rows
are training-fold rows at positions ≥ 10 whose offset is defined.

| Arm | Definition | Role |
|---|---|---|
| T0 | E22 T0: context columns (M: `ctx_duration, ctx_order, ctx_exposure, ctx_day, ctx_norm`; L: `ctx_order, ctx_day, ctx_norm`); target centered within training videos | diagnostic |
| T1 | E22 T1: T0 plus `X.FEATURES` (M only) | diagnostic |
| **T0DC** | same context columns; **doubly centered** training target r − LOO video norm − (session mean of (r − LOO norm)) | **comparator (M primary)** |
| **T1DC** | T0DC columns plus physiology centered on the person's **support-window** (positions < 10) session mean of each feature (M only) | **candidate 1 (M)** |
| **TASTE** | (mean of dev over the same session's earlier rows, position < t, of the same theme) − off; 0 if there are none. dev = r − ctx_norm (training-fold norm), and off = E22's support offset (positions < 5) | **candidate 2 (L primary; M secondary)** |
| CAL5 | E22's norm + off | identity check (must be exactly 0.5) |

**Notes on the arms:**

- **TASTE is prospective.** It uses only the same person's earlier ratings in the same session. Rule 3 guarantees
  that no rating in a quadruple's target enters that quadruple's predictions.
- **T1DC's centering.** It uses only support-window physiology, so no later-trial measurement is used.

## 4. Primary contrasts and decisions (practical margin 0.01, as in E20 and E22)

**Primary contrasts:**

- **Part M primary:** **T1DC − T0DC** on DD concordance.
- **Part L primary:** **TASTE − T0** on DD concordance.

**Decision for each primary contrast** (95% CI of the crossed participant × video bootstrap):

| Label | Rule |
|---|---|
| `interaction_gain_supported` | lower bound > 0 and mean ≥ 0.01 |
| `practical_interaction_gain_excluded` | upper bound < 0.01 |
| `inconclusive` | otherwise |

**Bootstrap:** 1,000 draws, seed 20261206, with zero-self-pair weights wp[i]·wp[j]·wv[v]·wv[w].

**Label overrides:**

- `implementation_failure`: if CAL5's DD concordance differs from 0.5 by more than 1e-9.
- `control_failure`: if the TASTE wrong-person control (section 5) lies outside 0.5 ± 0.01.

**Secondary results (reported, no decision):**

- M only: T1 − T0; T1DC − T1DC_SURR.
- Both parts: TASTE − T0DC.
- M: TASTE − T0.

The E22-style within-video concordance of all arms is also reported, so the two estimands can be compared on
identical rows.

## 5. Negative controls

1. **Wrong-person TASTE (exact).**
   - **Construction:** within each fold × day group of size n ≥ 2, the TASTE vector is replaced by another member's.
     All n − 1 non-self cyclic shifts of the group, sorted by participant, are equally likely, and shifts are
     independent across groups.
   - **What is computed:** the **exact expectation** of the DD concordance under this distribution. For pairs in the
     same group, the joint shift is enumerated. For pairs in different groups, the product distribution is
     enumerated.
   - **Monte Carlo spread:** 200 random joint-shift draws, seed 20261207, give the null SD and quantiles.
   - **What it ignores:** singleton groups get no wrong-person value, and their rows are excluded from the control
     only.
   - **What it does not test:** a person never receives their own vector, because self-shifts are excluded. Note that
     wrong-person TASTE is a person-specific signal transplanted onto a different person's query; it may not be
     defined (no same-theme history) on the receiving rows, and those predict 0.
2. **Physiology surrogate (M).**
   - **T1DC_SURR:** T1DC refitted with each session's physiology rows cyclically shifted by one position within the
     session (positions ≥ 0, train and test alike). Context is unchanged.
   - **Use:** reported only.
3. **CAL5 identity:** see section 4.

## 6. E22 closure items computed in the same Part M job (no change to E22's frozen label)

1. **Reproduction:** E22's arm concordances must reproduce to within 1e-12. This covers T0, T0C, T1, CAL5 and T1C,
   with the same code path.
2. **Wrong-person CAL5 under E22's dispatched implementation** (shifts 1–5): it must reproduce 0.5066107 within
   1e-9.
3. **Clarification C1 of E22 Amendment A1.3.**
   - **What was ambiguous:** A1.3 did not define how shifts combine across groups of different sizes.
   - **C1's definition:** the **exact expectation** under independent uniform non-self cyclic shifts per fold × day
     group (as in 5.1), plus the null SD and 2.5%, 50% and 97.5% quantiles of 200 random joint draws.
   - **Rule:** C1 is a *distinct, labelled clarification*, with the same ±0.01 rule applied to the exact expectation.
     The original E22 label and its 0.5066 control are preserved as dispatched.
4. **First-exposure audit:** the number of participant × video cells whose earliest exposure is invalid while a later
   exposure is valid. E22 and E20 select the *first valid* exposure; this count measures how often that differs from
   a strict first exposure. Counts only.

## 7. Part S (local, labels; full-pipeline sensitivity of CHALLENGER_A's frozen primary, descriptive)

**What is recomputed:** CHALLENGER_A's A1 − B1 point estimate under 20 alternative fold assignments
(`sha256(f"{s}:{pid}") mod 5`, for s = 1..20).

**What is reported:** the spread (SD, min and max). It measures training and fold variability that the
conditional bootstrap ignores. It does not change the frozen decision.

## 8. Resources, roles, stopping

- **Resources:**
  - Part L and Part S run on local CPU, labels only.
  - Part M is one organizer job (CPU, 3,300 s wall limit), dispatched through the existing route-commit procedure
    with the route reverted afterwards.
- **Data boundaries:** no C1 data, no masked targets, no eye streams. Only aggregate outputs are committed.
- **Stopping:**
  - One Part M dispatch. A technical failure gets one retry with an identical protocol.
  - No arm, quadruple-rule, weighting or margin change after any outcome.
  - Part L runs before Part M. Its outcome cannot alter Part M's frozen design.
- **Interpretation limits:**
  - An interaction finding concerns self-reported arousal *ratings*. It could reflect stable stimulus-specific rating
    habits, not felt emotion.
  - Theme-level TASTE is a lower bound on interaction information; it misses within-theme interactions.
  - Exclusion would apply only to the tested static feature family and to linear readout.

## Amendment A1 (2026-12-05, before any E23C outcome; from an outcome-blind check of the position structure)

**The check:**

- **Gaps:** same-theme siblings sit a median of 10 positions apart within a session, and 19% are adjacent.
- **Coverage:** 7,558 of 15,246 labels query rows have an earlier same-theme row.

**Why it matters:** a TASTE gain could therefore reflect recent *mood or rating drift* rather than theme-specific
taste. The original wrong-person TASTE transplant also had a flaw: a donor's history can include the other
quadruple participant's target ratings.

1. **New comparator arm, DRIFT.** It matches TASTE on history count and is biased toward recency.
   - **Definition:** DRIFT_iv = (mean dev over the same session's positions [t − m, t − 1]) − off, where m is the
     number of earlier same-theme rows of v. It is 0 when m = 0.
   - **Coverage:** DRIFT is non-zero on exactly the rows where TASTE is, and averages the same number of ratings. Those
     ratings are the most recent ones, regardless of theme.
2. **Matched exclusion (applies to all arms).** A quadruple is dropped if, for i or for j, w lies in v's DRIFT window
   or v lies in w's DRIFT window. TASTE needs no such exclusion, because of rule 3 (theme(v) ≠ theme(w)).
3. **Part L decision (replaces section 4 for Part L):**
   - **`interaction_gain_supported`:** TASTE − T0 has lower bound > 0 and mean ≥ 0.01, **and** TASTE − DRIFT has lower
     bound > 0.
   - **`history_gain_not_theme_specific`:** TASTE − T0 meets its criterion, but TASTE − DRIFT does not.
   - **`practical_interaction_gain_excluded`:** TASTE − T0 has upper bound < 0.01.
   - **`inconclusive`:** otherwise.
   - **Part M secondary:** the TASTE contrasts are reported as secondary in Part M under the same definitions.
4. **The negative control in section 5.1 is replaced by wrong-person support TASTE (WP_TASTE).**
   - **Donor:** a non-self member of the same fold × day group, by cyclic shift.
   - **Donor profile:** built from the donor's **support rows only** (positions < 10), as the mean of (dev − off_donor)
     per theme. Support rows are never targets, so no target rating can enter.
   - **Prediction:** the profile value at theme(v), or 0 when the donor has no support row of that theme.
   - **Draws:** the mean DD concordance over 200 random joint shift draws (seed 20261207), with independent uniform
     non-self shifts per group. Singleton groups are excluded.
   - **Rule:** `control_failure` if that mean is outside 0.5 ± 0.01.
5. **C1 of section 6.3 is made exact.**
   - **Cross-group pairs:** for each E22 same-video pair (i, j) in *different* groups, the expected score is enumerated
     over every donor pair (a ≠ i in G_i, b ≠ j in G_j).
   - **Same-group pairs:** the joint shift is enumerated over the n − 1 non-self shifts.
   - **Aggregation:** E22's video weights. A Monte Carlo SD from 200 joint draws (seed 20261207) and the shift-1..5
     reproduction are reported alongside.

## Amendment A2 (2026-12-05, before any real-data E23C outcome; found by the synthetic identity test)

**The problem:** CAL5's predicted double difference is algebraically 0, but floating-point rounding makes it
±1e-16. Under section 2's "D̂ = 0 exactly" rule, such values would be scored 0 or 1 instead of 0.5.

**The fix:** |D̂| ≤ 1e-9 is a prediction tie and scores 0.5. 1e-9 is many orders of magnitude below rating resolution
(integer or 0.01 steps) and below any substantive model difference.

**Unchanged:** the identity check in section 4 keeps its 1e-9 bound. No other rule changes.

**A2 addendum (also before outcomes):**

- **Part L adds one descriptive result:** the C1 exact wrong-person CAL5 expectation on the labels population.
  - **How it is built:** E22's frame and predictions code. Context the labels lack is set to missing, and
    all-missing columns are zeroed, as in E22.
- **Decision role:** none. It shows the control's null distribution before Part M.

## Amendment A3 (2026-12-05, after the Part L outcome and before any Part M outcome; independent pre-dispatch audit)

**Reporting rule for Part M; the decision rule is unchanged.**

- **The rule:** the Part M primary label is computed exactly as frozen. A `interaction_gain_supported` result may be
  *described* as trial-specific physiology carrying person × stimulus information only if T1DC − T1DC_SURR also has
  95% lower bound > 0.
- **Otherwise:** it is reported as "physiology adds DD signal, possibly slow physiological drift or sensor state".

**Disclosures:**

1. **Rating ties** in D use exact equality. Ratings are discrete, so floating-point noise in D can only arise from
   arithmetic on equal ratings, and that noise affects every arm identically.
2. **Coverage accounting:** the `dataset_coverage_accounting` block, inherited from E22, reads keys E23C does not write.
   Its scored-pair counts are not applicable to E23C. The DD counts are in `E23C.analysis.dd`.
3. **The CI** is conditional on the fitted predictions; refit and fold variability is not included. Part S measured it
   for the labels CAL-5 contrast: fold SD 0.007.

**What A3 does not change:** Part L's outcome. Its frozen label stands under the freeze hash it recorded
(`70834aab…`).
