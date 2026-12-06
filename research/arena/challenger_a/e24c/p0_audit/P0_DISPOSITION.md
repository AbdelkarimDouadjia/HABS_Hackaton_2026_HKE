# E24C P0 referee source audit: disposition (written 2026-12-05, BEFORE any mounted E24C outcome)

**Candidate audited:** `cc69bd8b5f1e3ede7779cf2af636e49943fd4c6d`; `physiotrust/` is unchanged at `29a8525`.

**Evidence:**

- Witnesses: `witnesses.py`, output in `P0_WITNESSES.json`.
- Supplementary verifier: `verify_bundle_e24c.py`.
- **Code status:** nothing under `physiotrust/` was edited, so the frozen manifest `6259d09d…` and the protocol hash
  `6042691a…` are unchanged.

**Overall disposition:**

- **No material implementation defect for the frozen explanatory question:** "Does PH1 improve held-participant
  ordering over T?"
- **No pre-mount code amendment:** the frozen candidate is dispatched as-is.
- **Before any outcome:** three disclosures, one corrected descriptive metric and one supplementary verifier are
  declared here.

## 5.1 Inner-fold target preprocessing: CONFIRMED, quantified, immaterial to held evaluation

**Mechanism:**

- `phys_scores` builds the inner target `ydc` from outer-training leave-one-participant-out norms. Those norms include
  the inner-validation group's ratings.
- `_ridge_scores` re-centres the target within each training video. This removes every per-video constant.
- The residual dependence enters only through the per-session centring of `dev`. That centring varies with the
  session's video subset.

**Witness:** rewrite every rating of one inner-validation group, keep physiology fixed, and recompute the full inner
preprocessing.

| Setting | Frozen: max change of inner-validation scores | Role-correct reference |
|---|---|---|
| Synthetic, complete exposure (every session sees every video) | 5.6e-16 (numerically 0) | 0 |
| Synthetic, 40% missing exposure | 0.0199 (4.3% of score SD) | **0 exactly** |
| Real labels design (211 IDs), audit-only placeholder physiology | 0.0082 (1.0% of score SD) | **0 exactly** |

**Scope of the effect on the frozen primary (held PH1 − T)**, with the role-correct inner targets substituted:

| Setting | Δ accuracy | Δ log loss |
|---|---|---|
| Synthetic, 40% missing, seeds 1–3 | ≤ 0.00037 | ≤ 1e-5 |
| Real design, placeholder physiology | 0.00017 | 2e-6 |

**Why it is immaterial:**

- **Size:** both effects are below 4% of the 0.01 margin and below 10% of the Part L CI half-width (about 0.004).
- **Direction:** for *accuracy*, the frozen pipeline was slightly below the role-correct one in all 4 runs. For log
  loss, it was above in 2 runs (seed 1 and the real design), so no direction is claimed for log loss.
- **Witness limits:** one random rewrite of one inner group in one fold, not a worst case, with synthetic or
  placeholder physiology rather than mounted physiology.
- **No outer leakage:** held participants' ratings never enter any fit, inner or outer.

**Disclosure:** the inner stacking is *not* strictly role-independent. The x_phys stacking weight is fitted on inner
out-of-fold scores whose targets depend slightly on inner-validation ratings, through shared norms. Its scientific
meaning is therefore "held-participant increment of this pipeline", not "independently cross-fitted stacking".

**Related checks:**

- **Fallback global norm:** it includes the row's own rating only when the video has 1 training viewer. On the labels
  design this occurs in **0** training rows.
- **First exposure:** the labels frame has **0** repeated participant × video rows. The mounted frame (`E22.frame`)
  keeps one first valid exposure per participant × video. Row-leave-out therefore equals participant-leave-out.

## 5.2 Target invariance versus algorithm invariance: CONFIRMED

**Referee counterexample, run through the frozen `fold_norms`:**

| | Norm A | Norm B | Order |
|---|---|---|---|
| Before | 4.333 | 6.333 | B > A |
| After the monotone remap of participant 3 (1 → 4.5, 9 → 5.5) | 5.5 | 5.167 | **A > B** |

Every personal order is preserved.

**Full pipeline:** a strictly increasing nonlinear transform (`exp(r/2)`) was applied to the training participants
of fold 0.

- **Targets:** all target signs are unchanged.
- **Held fold-0 pairs (9,470 synthetic):** predictions change by up to 0.20 / 0.24 / 0.26 in probability, with 189 /
  225 / 344 decision flips, for B0 / REF / T respectively.

**Statement:** the E24C *target* is invariant (P1). The E24C *pipeline* (cardinal norms, personal slope and trend,
numerical deviations, ridge-on-deviation physiology) is **not**. All E24C conclusions are conditional on the numerical
rating scale being used as recorded. This motivates the rank-native successor (E25C); it does not invalidate the
frozen target or decisions.

## 5.3 Ties and numerical tolerance: no near-ties; historical tie-inclusive field corrected

**Rating grid:** 501 distinct values with a minimum gap of 0.016.

**Pair differences (382,248 pairs):**

| Category | Count |
|---|---|
| Exact zero | 5,507 |
| In (0, 1e-6] | **0** |
| At or below TIE_TOL | 5,507 |

`TIE_TOL = 1e-9` therefore classifies exactly the exact ties.

**Under transformations:**

- **Strictly increasing:** preserves exact ties and strict orders. A transform compressing a 0.016 gap below 1e-9
  could reclassify a pair; this is excluded for the recorded data.
- **Weakly increasing:** quantization can create new ties, which only the sign statement survives.

**Tie-inclusive accuracy (frozen: ties contribute 0.5, participant-equal weights over all eligible pairs):**

- **Hand-computable fixture** (participant X: 2 untied pairs, 1 correct, plus 2 ties; participant Y: 1 correct):

  | Calculation | Value |
  |---|---|
  | Exact | **0.75** |
  | Historical field formula (acc × untied/total) | 0.45 |
  | Pooled approximation | 0.65 |

- **Part L, exact corrected values:**

  | Arm | Exact tie-inclusive accuracy |
  |---|---|
  | B0 | 0.69648 |
  | REF | 0.69709 |
  | T | 0.70417 |

  T − REF = **+0.00708**.

**Superseded:** the historical field (REF 0.6915, T 0.6986) and the pooled approximation (0.6987, 0.7058), which
mixed weightings. The decision is unaffected, because ties are excluded identically from all decision-bearing
contrasts.

**Part M:** the same field will be wrong in the mounted receipt. The exact value is not recomputable from aggregates,
so it is reported as "not available", and the receipt field is labelled erroneous.

## 5.4 Part M information-time specification (made explicit)

| Arm group | Inputs | Earliest instant at which the prediction could be issued |
|---|---|---|
| B0, B1, B2, REF, LAG, T | Training-participant norms; held session rows with pos < pos_a (10 support rows plus earlier queries) | Before clip a is viewed |
| PH0, PH1 | The above, plus support-centred static physiology of clip a **and** clip b | After clip b has been viewed |
| PH1S | The above, but with the physiology of the clips at pos_a − 1 and pos_b − 1 | After clip b − 1 has been viewed |

**Forbidden inputs for every arm:** both target ratings, and every rating at pos ≥ pos_a, including intervening
ratings between a and b.

**What this is:**

- **A withholding protocol:** in the real session, rating a was collected before clip b, and the model is forbidden
  to use it. This is a controlled retrospective research protocol, **not** normal deployment.
- **Unequal information horizons:** PH1 − T compares models at different horizons. It measures the increment of clip
  physiology recorded during both target clips.

## 5.5 Surrogate strength: PH1S is a weak control; the trial-specific flag is narrowed

**What "previous" means:** positions are renumbered after invalid or repeat trials are dropped. "pos − 1" is
therefore the previous *retained* row, which is not necessarily the clip physically shown before.

**What PH1S's lag contains** (figures generated by `witnesses.py`, stored in `P0_WITNESSES.json` →
`surrogate_info`; labels design):

- **Adjacent pairs:** for pairs with pos_b = pos_a + 1 (**3.5%** of untied pairs), the lag of clip b *is* clip a's
  physiology.
- **Same-theme neighbours:** 8.3% of consecutive clips share a theme (theme blocking). 10.7% of pairs have b's
  previous clip in b's own theme.
- **Drift:** slow physiological drift also carries over between neighbours.

**What the flag means:** `trial_specific = True` means only that "PH1 exceeds a one-clip-lag surrogate". It does
**not** establish trial specificity.

**Stronger controls (successor only):** a within-session reassignment surrogate and a support-matched donor surrogate
need code changes, so they are reserved for a successor freeze. The frozen controls (PH1S, donor) are preserved
unchanged.

## 5.6 Scorer and actual scored population

**Gaps in `score_e24c/1`:**

- it binds only the receipt's SHA256SUMS line;
- it checks lo ≤ hi, but not lo ≤ mean ≤ hi;
- it does not check `valid_draws`;
- it does not check the actual scored population against any minimum.

**Fix without changing the frozen manifest:** `verify_bundle_e24c.py`, declared now before any outcome.

- **Checks (refusal):** every SHA256SUMS entry, the mandatory artifacts, lo ≤ hi within [−1, 1],
  valid_draws = 1000 and design arithmetic.
- **Disclosure only:** a point estimate outside its percentile CI. This can occur legitimately for a weighted-ratio
  bootstrap, so readiness never depends on the shape of the outcome (audit round 1, finding 2).
- **Recorded test:** `test_verify_bundle.py`, 5 tests, OK, exit 0 (`VERIFY_BUNDLE_TEST.txt`).
- **Reported:** the actual scored participants, videos, themes, sessions and pairs.
- **Tested:** it verifies a genuine fixture bundle, and it refuses a bundle whose coverage file was modified (which
  the frozen scorer would accept).

**Population disclosure:** a scored population below the Stage-0 metadata thresholds (150 participants / 200 videos)
is **disclosed, not used** to change the label. Imposing an outcome-dependent promotion threshold now is not
permitted. Precision is already governed by the frozen CI-based rules.

**Mounted readiness requires all three of:**

1. the frozen scorer status `scored`;
2. this verifier status `verified`;
3. independent GO_TECHNICAL on the provenance envelope.

Code readiness, scorer readiness and scientific precision are reported separately.
