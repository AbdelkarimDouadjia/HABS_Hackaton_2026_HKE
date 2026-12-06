# E24C final evidence package (CHALLENGER_A, Part L milestone)

**Scope:** Part L (organizer-provided labels, local CPU) is complete. Part M (mounted physiology) was **not
executed**. No jury score or ranking is implied. The population is exposed, so all real-data results are
explanatory, not confirmatory.

**Full detail:**

- `PART_L_DECISION.md`, `E24C_PART_L_RESULTS.json`
- `LEDGER_E24C.md`, `CRITERIA_MATRIX.md`
- `AUDIT_E24C.md`, `VERIFICATION_RECORD_cc69bd8.txt`, `SUITE_RECORD_E24C.md`
- `DISPATCH_REQUEST_E24C.md`
- `physiotrust/FREEZE_E24C.md`

## 1. Research question

Does a participant's own earlier rating history predict how *they* order two later clips from different themes,
beyond the population ordering, on a target that no strictly increasing personal rating map can change?

## 2. Why this is more valuable than the existing benchmark

E23C's double-difference (DD) target measures rating *magnitude*. A pure response-scale difference makes it
non-zero (item 5).

- **Measured scale share:** predictors containing only a personal slope reproduce **45–61%** of our own E23C taste DD
  gain. These are point ratios, not an attribution.
- **What the ordering target adds:** it removes that confound exactly. It is the stronger test of the referee's
  objection, applied to our own previous result.

## 3. Prior-art comparison

| Source | Verification | Relation to E24C |
|---|---|---|
| Bradley–Terry, Thurstone–Mosteller | background, not re-read | the arm model is a covariate Bradley–Terry pair model (no intercept, antisymmetric, logit link) |
| Kaplan-Damary, Oz & Stern 2026 | metadata only | order-versus-consistency heterogeneity; mirrored by T (order) versus B2 (consistency) |
| Rocha et al. 2026 (generalizability theory) | metadata only | γ_iv is not identifiable without repeated cells (30 in labels), so the claim is theme-level only |
| Team 32 @ `71a489fa` | source code read | deviation target plus within-person r is **not** scale-invariant (shown mathematically); no claim about their numbers |
| Team 11 | source code read | rating-history baselines adopted as REF, LAG and T |

**Not found or not read:** Luo/Huang/Jeon (not found); Guarino (not read).

## 4. Mathematical property, proof and assumptions

**Definitions:** Q = 1[R_a > R_b], with R_iv = f_i(L_iv) and f_i strictly increasing.

**P1 (invariance):** f strictly increasing implies 1[f(x) > f(y)] = 1[x > y]. Q is therefore a function of the
latent order only, for any personal map.

**P2 (null optimum):**

- **Null hypothesis H0:** L_iv = μ_v + ε_iv.
- **Noise assumptions:** ε is exchangeable across items, has the same law for every item, and is independent of
  rating history.
- **Result:** P(Q = 1 | history) = G(μ_a − μ_b), a function of population quantities only. The Bayes ordering is
  sign(μ_a − μ_b), and no personal feature can improve accuracy or log loss.
- **Consequence:** a reliable gain from personal history on Q is a departure from H0.

**P3 (additive cancellation):** additive person and person-position terms cancel in DD. This is the E23C property;
P4 shows that it does not extend to scale.

**Assumptions:**

- strictly increasing f (for weakly increasing f, only the sign statement survives);
- exchangeable latent noise;
- training norms are consistent, which requires exposure to be independent of the rating map and position (the
  day-structured design may violate this).

## 5. Counterexample

**Construction:** R = a_i + b_i·μ_v with no noise.

- **Orderings:** every person orders every pair identically.
- **DD:** for persons i, j and videos v, w, DD = (b_i − b_j)(μ_v − μ_w) ≠ 0.

**Simulation A (pure affine scale):**

| Quantity | Value |
|---|---|
| E23C TASTE DD gain | +0.535 |
| Support-only scale predictor DD gain | +0.589 |
| T − REF on the ordering target | −0.0001 |

## 6. Frozen protocol

**File:** `physiotrust/FREEZE_E24C.md`, committed at `de45dc9`.

**Hashes (LF sha256):**

- `048dbb1a…` at freeze;
- `6042691ac38d…` after Amendment A1, which renames arms only (P → PH, forced by the participant-code guard) and was
  made after the Part L run.

**Chronology:** pushed at 10:25:29Z (GitHub server push log); Part L run started 10:25:40Z.

**Predeclared:**

- primary metric, margin 0.01, decision rules;
- controls;
- seeds 20261208 (bootstrap) and 20261209 (donor control).

## 7. Implementation

**Core:**

- `physiotrust/e24c_ordinal.py` (features, arms, bootstrap, donor control, decisions);
- `physiotrust/e24c_synth.py` (Simulations A–E).

**Part L:** `research/arena/challenger_a/e24c/run_part_l.py`.

**Part M candidate:** `physiotrust/campaign_e24c.py`, plus the strict scorer `physiotrust/verify/score_e24c.py`
(`score_e24c/1`).

## 8. Source SHAs

| Role | Revision |
|---|---|
| Part L code | `de45dc97d3f2531ae9cc9e4ecc5f6cee07290296` |
| Part M candidate | `cc69bd8b5f1e3ede7779cf2af636e49943fd4c6d` (code manifest `6259d09d…`, 68 files) |
| Later commits | documentation only (`physiotrust/` is unchanged since `cc69bd8`) |

**Branch:** `research/arena-claude-20261205`.

## 9. Test results and exit codes

**E24C focused tests:** 14 tests (10 ordinal, 4 campaign). At `cc69bd8`, in a clean detached worktree, 40 tests
(E23C plus E24C) ran with **exit 0** (`VERIFICATION_RECORD_cc69bd8.txt`).

**Full historical suite:** **315 tests, OK (skipped=1), exit 0**, in one clean byte-exact run at `6e06a1a` (`physiotrust/` identical to `cc69bd8`). The earlier runs are kept in `SUITE_RECORD_E24C.md`:

| Run | Conditions | Result |
|---|---|---|
| 1 | live tree that changed mid-run | 301 tests, 4 failures, 4 errors, 1 skipped, **exit 1** |
| 2 | the 8 failing tests, clean worktrees at `2e4b17e` and `5656f7b` | 7 pass at both revisions; only test L fails, identically, **exit 1** |
| Test L check | committed LF patch bytes | **OK, exit 0** |

**Test L cause:** CRLF checkout of `route_*.patch` files. It predates E24C and involves no code.

| 3 | full suite, clean byte-exact worktree at `6e06a1a` | **315 tests, OK (skipped=1), exit 0** |

## 10. Matched populations

**Denominator:** 211 IDs, 252 videos, **376,741 untied pairs**, identical for every arm.

**Ties:** 5,507 (1.44%), excluded identically for every arm.

**Weights:** participant-equal.

**E23C re-scoring:** the scale challenge uses E23C's exact 700,517 DD quadruples. TASTE − T0 reproduces exactly
(+0.0767).

## 11. Information-time specification

**Pair cutoff:** each pair (a, b) with pos_a < pos_b uses only rows with pos < pos_a. That is the 10 support rows
plus earlier query rows.

**Norms:**

- training rows: leave-own-participant-out;
- held rows: training-participant mean.

**Physiology (Part M):** cross-fitted over 5 inner folds; the PH1S surrogate is non-wrapping.

**Leakage test:** rewriting all ratings at pos ≥ c leaves the six rating features of affected held pairs unchanged
within 1e-12. This test does not cover training pairs or the donor control; for those, the boundary rests on
independent read-only inspection.

## 12. Strongest baseline

**REF:** population norm difference plus position.

**Time-matched comparator LAG:** REF plus the nearest earlier different-theme deviation. It controls for drift and
carry-over.

**Floor B0:** population ordering only.

**Hierarchy:** B0 → B1 (position) → B2 (personal slope) → REF → LAG → T.

## 13. Candidate result (T: REF plus shrunk personal theme history)

| Arm | Accuracy | Log loss |
|---|---|---|
| B0 | 0.7010 | 0.5772 |
| REF | 0.7016 | 0.5640 |
| T | 0.7088 | 0.5567 |

**Calibration:** ECE ≤ 0.009 for every arm.

## 14. Absolute effect

| Contrast | Value |
|---|---|
| T − REF, accuracy | **+0.0071** |
| T − REF, log-loss reduction | **+0.0073** |
| T − LAG, accuracy | +0.0074 |
| T − B0, accuracy | +0.0078 |

## 15. Relative effect

**Ordering-error reduction (T versus REF):** 2.4% relative, from 0.2984 to 0.2912 (point estimates).

**Log loss:** 1.3% relative.

**Scale share of E23C DD taste gain:** 45% (SCALE_SUP) to 61% (SCALE_ROLL), as point ratios with no CI. This is
not an attribution.

## 16. Paired uncertainty

**Method:** a paired crossed participant × video bootstrap, 1,000 draws, conditional on fitted predictions.

| Contrast | Mean | 95% CI |
|---|---|---|
| T − REF, accuracy | +0.0071 | [+0.0036, +0.0114] |
| T − REF, log-loss reduction | +0.0073 | [+0.0043, +0.0104] |
| T − LAG, accuracy | +0.0074 | [+0.0039, +0.0119] |

**Fold-assignment sensitivity (Part S, 10 fold assignments):** SD 0.0003.

## 17. Frozen scientific decision

**Label: `inconclusive`.**

| Rule | Met? |
|---|---|
| Log-loss reduction lower bound > 0 | yes |
| T − LAG lower bound > 0 | yes |
| Donor control | passes |
| Accuracy mean ≥ 0.01 | **no** (+0.0071) |
| Accuracy upper bound < 0.01 (for "excluded") | **no** (0.0114) |

**Reading:** the effect is non-zero, but its size relative to the predeclared 1-point margin is unresolved. The
point estimate is below the margin, and the CI crosses it.

## 18. Negative controls

**Wrong-person donor history:** −0.0032 versus REF. This is history-matched at the same cutoff, with the donor's
ratings of a and b excluded. The 2.5–97.5% range of 100 draws is [−0.0045, −0.0018], and the control passes the
≤ 0.005 rule.

**Other controls:**

- **LAG − REF:** −0.0003 [−0.0012, +0.0006].
- **Synthetic nulls:** B (nonlinear), D (drift and missingness) and E (person-level physiology) are all ≈ 0.
- **Positive controls:** C (planted taste) +0.018 and E+ +0.040, both "supported".

**Not a control:** B2 accuracy ≈ 0 holds by construction (x_scale ∝ x_norm).

## 19. Availability and missingness

**Earlier same-theme rating:** available for 45.2% of pairs (clip a) and 41.4% (clip b). Otherwise taste is shrunk
to 0.

**Donor control:** 320 of 376,741 pairs per draw (0.085%) had no donor (singleton fold × day groups).

**Ties:** 1.44%.

**Proxy:** elapsed wall-clock time is unavailable, so trial position is the proxy.

## 20. Acquisition cost

**Data:** no new sensors or stimuli; the method uses only ratings the protocol already collects.

**Prerequisite:** an earlier same-theme rating in the session.

**Compute:** local CPU, 322 s end to end, including 1,000 bootstrap and 100 control draws.

## 21. Organizer execution evidence

**None for E24C.**

**Part M:** prepared but **not dispatched** (`DISPATCH_REQUEST_E24C.md`).

**Organizer activity:** no organizer job was started in this milestone. The last organizer run was E23C,
47505095241.

## 22. Independent technical review

**Reviewer:** `AUDIT_E24C.md`, a read-only auditor.

**Rounds:**

1. **Round 1: NOT GRANTED.** All findings were corrected in `1638ff8`.
2. **Round 2: GO_TECHNICAL** for `cc69bd8`, covering technical readiness only, not scientific confirmation. Minor
   items were fixed in `04ddd96`.

## 23. Scientific interpretation

1. **E23C's magnitude result:** a large part of E23C's "taste interaction" is plausibly response-scale
   heterogeneity. The referee's objection is empirically material.
2. **The scale-free residue:** on a target immune to any monotone personal rescaling, personal theme history still
   improves individual ordering. The gain is +0.7 accuracy points, beyond time-matched drift, and not reproduced by
   another person's history.
   - **Size:** small, and its size relative to the predeclared 1-point margin is unresolved.
3. **Consistency heterogeneity:** the personal slope improves log loss (+0.0128 [+0.0045, +0.0222]) but not
   accuracy. People differ predictably in *how consistently* they follow the population ordering. This is a
   departure from H0, or link misspecification.
4. **Untested alternatives:** finite-norm theme bias and anchoring are only partly excluded.

## 24. HABS practical relevance

**Two-route comparisons:** for audience-level A/B creative comparisons like HABS Insights, the population ordering is
a strong default. Personal rating history adds only about +0.7 points of individual ordering accuracy.

**Rating-magnitude "individual differences":** deviation or DD targets can be mostly scale, and should be checked
with ordinal targets before they are interpreted.

**Not validated:** E24C validates no HABS indicator. Arousal ratings are not preference or commercial effect.

## 25. Novelty limitations

**Not new:**

- scale invariance of rank targets (classical ordinal measurement);
- the covariate Bradley–Terry model.

**What is new here:**

- applying them as an adversarial challenge to our own E23C estimand;
- quantifying the scale share;
- a history-matched donor control.

**Limits:**

- exposed population, no untouched holdout;
- theme-level only;
- arousal ratings only;
- the CI is conditional on fitted predictions;
- the Kaplan-Damary full text was not read.

## 26. Strongest scientific figure

**File:** `E24C_figure.png`.

- **Top panel:** E23C DD gains for taste versus pure-scale predictors.
- **Bottom panel:** the scale-invariant ordering gains with the 0.01 margin and the donor control.

## 27. Reproduction commands

```
python -B research/arena/challenger_a/e24c/run_part_l.py --labels <labels_train.csv sha c981a683...> \
    --participants <participants_train.csv sha 07377e3e...> --out E24C_PART_L_RESULTS.json
python -B research/arena/challenger_a/e24c/make_figure.py
python -B -m unittest physiotrust.tests.test_e24c_ordinal physiotrust.tests.test_campaign_e24c
```

**Labels data:** restricted, not redistributed.

## 28. Remaining blockers

1. **Organizer confirmation:** written confirmation that post-deadline organizer runs are accepted for judging and
   that the team key is valid for the canonical repository (the AGENTS.md deadline was 30 Nov 2026, 22:00 Paris).
2. **Owner approval:** an exact-revision "yes" for `cc69bd8` (or for a route commit whose `physiotrust/` is
   byte-identical), from the single neutral dispatch owner.
3. **No overlapping jobs:** confirmation that no other challenger's organizer job is queued or running.
4. **Windows test environment:** the historical suite passes (315 tests, exit 0) only in a byte-exact checkout; on an `autocrlf` checkout, test L fails for line-ending reasons (item 9).
5. **Route patch line endings:** on a Windows checkout, the route patch must be applied from the git blob (procedure
   step 2).

## 29. Next distinct justified milestone

**E24C Part M**, only if items 28.1–28.3 are cleared. The question is whether clip physiology improves
scale-invariant individual ordering beyond REF + taste (frozen primary PH1 − T, trial-specificity check
PH1 − PH1S). It must be scored only by `score_e24c/1`.

**If not authorized:** no further outcome analyses on these exposed labels. Doing so would be outcome-seeking. A
confirmatory test of the +0.7-point residue needs an untouched cohort.
