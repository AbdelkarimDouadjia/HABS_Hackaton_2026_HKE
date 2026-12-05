# CHALLENGER_A scientific decision

**Frozen decision: `calibration_gain_unestablished`.**

**What the analysis is:** local CPU, labels only; an exposed population, so explanatory and not confirmatory.

**Population:** 211 authoritative participants, 252 videos, 360 sessions, 15,246 query cells, 116041
untied same-fold pairs.

**Primary contrast, CAL-5 − context ridge (T0-replica):** **+0.0422
[+0.0084, +0.0750]**, with a zero-self-pair crossed participant ×
video bootstrap (1,000 draws).

- **Mean:** above the 0.01 margin, at four times it.
- **Lower bound:** 0.0084, which does not exceed 0.01. The frozen rule therefore gives **unestablished**, and it is
  kept.

**Supporting results:**

| Result | Value |
|---|---|
| Held-theme sensitivity | +0.0407 [+0.0031, +0.0754] |
| Context beyond calibration (A2 − A1) | +0.0003 [-0.0024, +0.0031] |
| Dose-response, CAL-1 / 3 / 5 / 10 (descriptive) | 0.5285 / 0.5414 / 0.5439 / 0.5616 |
| CAL-10 − context | +0.0599 [+0.0268, +0.0964] (descriptive, not decision-bearing) |

**Against the incumbent (E20, mounted; not matched):** T3 − T2 = +0.000148. No ratio is given: the two
estimates come from unmatched populations and are not comparable.

- **Why not matched:** E20 used a different population (203 IDs, all valid-T3 trials), so no paired claim is made.

**Does it beat the champion?**

- **Point prediction or assurance champions:** no. It is a different endpoint category.
- **Within-video individual-response information:** it sets a stronger *comparator* standard for any future
  physiological claim. **Promotion is for the referee to decide.**

## Follow-up E22 (mounted; frozen before outcome)

**Decision: `inconclusive`.**

**Primary result:** static physiology beyond calibration, T1C − T0C, is **−0.0086 [−0.0330, +0.0178]** on 203 IDs
and 61,256 pairs.

**Secondary results:**

- **Calibration vs context:** +0.031 [−0.012, +0.068], with the same direction as the labels-only result.
- **Wrong-person control:** 0.5066 on average. It passes only under a 5-shift implementation, which deviates from
  the frozen all-shift rule, and one shift reached 0.5317. See `E22_DECISION.md`.

Full details are in `E22_DECISION.md` and `E22_RESULTS.json`.

**Overall challenger verdict:**

- **Direction only:** the calibration contrast was positive in both rounds, but neither round reached its frozen
  inferential bar.
- **What is not shown:** physiology does not show added within-video information once calibration is known.
- **What cannot be claimed:** neither claim reaches the frozen inferential bar, so the challenger makes no superiority
  claim.

## Follow-up E23C (frozen before outcome; A1–A3 before Part M)

**Part L (labels):** `interaction_gain_supported`.

- **Rating taste vs context:** TASTE − T0 = +0.077 [+0.045, +0.107].
- **Rating taste vs drift:** TASTE − DRIFT = +0.027 [+0.004, +0.049].

**Part M (mounted) primary, static physiology on the DD estimand:** `inconclusive`. T1DC − T0DC = −0.003 [−0.029,
+0.024].

**Ratings on the mounted subset:** these secondary contrasts are consistent with Part L. TASTE − T0 = +0.063, and
TASTE − DRIFT = +0.048, with both lower bounds > 0.

**Verification:**

- **Strict score:** `scored`, with no problems.
- **E22 reproduction:** reproduced exactly inside the E23C job.

**See also:** `FINAL_ARTIFACT.md` and `e23c/PART_M_DECISION.md`.

## Follow-up E24C (frozen and pushed before the outcome; scale-invariant ordering)

**Part L (labels):** `inconclusive`.

- **The gain:** personal theme history improves the scale-invariant ordering of two upcoming stimuli. Accuracy
  T − REF = +0.0071 [+0.0036, +0.0114]; log-loss reduction +0.0073 [+0.0043, +0.0104].
- **Controls:** beyond the time-matched LAG; the donor control passes.
- **Why inconclusive:** the mean is below the 0.01 margin.

**Secondary:** personal-slope predictors without stimulus-specific personal information reach 45–61% of E23C's taste
DD gain (point ratios). Much of E23C's magnitude "interaction" is therefore plausibly response-scale heterogeneity.

**Part M (physiology):** prepared at cc69bd8, with GO_TECHNICAL granted. **Not dispatched**: blocked pending organizer
confirmation and exact-revision owner approval.

**See:** `e24c/PART_L_DECISION.md`.

## Follow-up E24C Part M (organizer-mounted; candidate cc69bd8 frozen at de45dc9)

**Frozen label (strict scorer, trusted provenance, independent GO_TECHNICAL):
`physiology_ordering_meaningful_gain_excluded`.**

| Item | Value |
|---|---|
| Run | 47539671324; dispatch commit `82b8c49`, whose `physiotrust/` tree equals `cc69bd8`'s; main restored by `c879e9a` |
| Population | 203 IDs, 252 videos, 200,423 untied pairs |
| PH1 − T accuracy | −0.00003 [−0.00207, +0.00179] |
| PH1 − T log loss | −0.00005 [−0.00088, +0.00063] |
| T − REF | +0.0081 [+0.0041, +0.0129] |

The population is exposed and overlaps the labels population, so this is not an independent replication. Details:
`e24c/mounted/PART_M_DECISION.md`.

## Follow-up E25C (labels; frozen at f609ffa before the outcome; fully rank-native)

**Frozen label: `inconclusive`.**

| Contrast | Accuracy | Log-loss reduction |
|---|---|---|
| RT − RC (primary) | +0.00639 [+0.00288, +0.01047] | +0.00862 [+0.00549, +0.01174] |
| RC − R0 (consistency) | ≈ 0 ± 0.0003 | +0.0081 |
| RT − numeric T | −0.0053 [−0.0108, +0.00002] (includes 0) | −0.0070 [−0.0124, −0.0014] |

- **Consistency** improves log loss without reordering.
- **Price of invariance:** the rank-native pipeline is weaker than the strongest simple numeric method (clearly on log loss; the accuracy CI includes 0), so
  invariance has a measurable cost.

The population is exposed, so this is explanatory. Details: `e25c/PART_L_DECISION_E25C.md`.
