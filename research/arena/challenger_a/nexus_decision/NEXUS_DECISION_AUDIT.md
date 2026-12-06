# Independent audit of the NEXUS decision-value study (2026-12-06, read-only)

Scope: three questions raised after the run.
1. The pooled calibration-side choice of the reference.
2. The denominator when observations are missing.
3. How to read the shuffled-scale control.

Method:
- Read `decision_study.py` (sha256 `08b55f99…`, frozen in `4e6a1e6`) and `FREEZE_NEXUS_DECISION.md`.
- Recompute from `NEXUS_DECISION_RESULTS.json` (sha256 `db0b4d7b…`).

Nothing was rerun, refitted or re-selected. The frozen decision **`no_decision_gain` stands**. The figures below are point
estimates read from or subtracted from stored HELD values, unless a stored bootstrap interval is quoted.

## 1. Reference chosen on pooled calibration data
**What the code does.** The code averages each simple policy's CAL action rate across the four outer folds and picks
the highest:

| Simple policy | Mean CAL action rate |
|---|---|
| EQ_COORD | 18.1% |
| EQ_MOD | 16.8% |
| GLOBAL | 12.0% |

It then uses that one reference, EQ_COORD, for every fold (`main`, `ref = max(SIMPLE, …)`). This follows the frozen
text, which names only GLOBAL, EQ_COORD and EQ_MOD as candidates.

**Limitation.** Each fold's CAL participants are HELD participants of other folds. The 3-way reference choice therefore
uses outcomes of people who are scored as held-out elsewhere. This information does not reach NEXUS's own multipliers,
which are chosen on that fold's CAL only.

**Does it change the decision? No.** The NEXUS review burden on HELD is 77.3%. Its relative reduction against each
possible reference:

| Reference | Reference review burden on HELD | NEXUS relative reduction | Passes the 20% gate? |
|---|---|---|---|
| EQ_COORD (chosen) | 79.9% | 3.3% | No |
| EQ_MOD | 83.3% | 7.2% | No |
| GLOBAL | 87.3% | 11.4% | No |

The shuffled-control gate also fails independently (section 3).

**Strongest comparator on HELD.** E19 was not a reference candidate under the freeze, but it was the strongest simple
comparator on HELD:

| | E19-shaped | NEXUS |
|---|---|---|
| Action | 21.6% | 22.7% |
| Error | 10.9% | 11.6% |

NEXUS acted on about 1.0 point more coordinates at 0.7 points more error (point estimates; no paired interval was
frozen for this pair). Neither dominates.

## 2. Missing-observation denominator
**What the code does.**
- **Eligibility.** A coordinate is eligible when both the outcome y and the forecast p are finite (`counts`). The mask
  does not depend on the half-width, so all eight policies use the same eligible set.
- **Exclusions.** Sessions with no finite outcome are dropped before scoring (`drecs`). Participants with zero eligible
  coordinates are dropped from `rates`.
- **One row per participant.** Each participant contributes one Day-1 record, enforced by the assertion that every
  participant is held once. The bootstrap therefore resamples participants.
- **Rates.**
  - Action rate is the mean over participants of acted / eligible.
  - Review burden is 1 − action rate.
  - Error is mean(wrong / eligible) ÷ mean(acted / eligible). This is a ratio of participant-balanced means, not the
    mean of per-participant conditional errors, so participants who act more weigh more in the error.
  - Ties (y = 0) count as wrong.

**Limitations.**
- **Missing coordinates are neither decided nor reviewed.** Rates are fractions of *observed* coordinates. An
  operational review burden over all requested coordinates would also include the missing ones, so it would be higher
  for every policy.
- **The size of that correction is unknown.** The results file does not record the number of excluded entries, and it
  cannot be recovered without rerunning, which was not done.
- **Paired differences are unaffected in direction**, because the mask is identical across policies. Expressed over
  all requested coordinates, they would shrink in proportion to the eligible fraction. The 20% relative gate is a
  ratio, so it is unaffected by a common scale.

## 3. Interpretation of the shuffled-scale control
**What the code does.**
- NEXUS_SHUF permutes the personal σ vectors among sessions: once within CAL and once within HELD, one permutation per
  fold.
- The rng seed is 20261206 + fold number. The freeze text says "seed 20261206", a minor wording mismatch already
  listed in CLAIMS.
- SHUF gets its own per-modality CAL multipliers. It therefore has the same calibration flexibility as NEXUS (four
  multipliers versus one for each simple reference) and the same distribution of scales, but no link between a scale
  and its session.

**What the result shows.**

| Comparison on HELD | Action | Error |
|---|---|---|
| SHUF − NEXUS | +2.3 points [0.7, 3.9] | +1.3 points [0.3, 2.4] |
| NEXUS − EQ_COORD (review) | −2.6 points [−4.6, −0.6] | |
| SHUF − EQ_COORD (review) | −4.9 points [−7.0, −2.8] | |

- Risk was matched on CAL, but it drifted differently on HELD (11.6% for NEXUS vs 12.9% for SHUF). The action
  comparison is therefore not at equal held-out error.
- **Neither NEXUS nor SHUF dominates the other.**

**Reading.**
- SHUF reduced review more than NEXUS did. The small review reduction against EQ_COORD is therefore explained by the
  extra per-modality multipliers and the spread of scales, not by knowing which session is reliable.
- The control cannot show that personal scales carry decision-relevant information.
- It also does not show that they are harmful. A single permutation per fold, with its variability not in the
  interval, does not support a stronger statement in either direction.

## Consequences for the release
- **Not a deployed capability.** No product route applies the NEXUS decision policy.
  - The `/api/decide` gateway is unchanged by this study.
  - The Jury sandbox is labelled illustrative and states that the rule was not validated.
- **Admissible claim:** for this frozen construction on exposed Day-1 data, calibrated uncertainty did not reduce review
  by the pre-registered margin at matched decision error, and personal session scales showed no decision benefit over
  shuffled scales.
- **Inadmissible claims:**
  - any review, acquisition or cost saving;
  - "33% narrower intervals" presented as an operational gain;
  - superiority over E19 or over equal-coordinate intervals.
