# E23C Part L (labels, local CPU): is there predictable person × stimulus interaction?

**Frozen decision: `interaction_gain_supported`.**

**About this result:**

- **Exposure:** an exposed population, so this is explanatory, not confirmatory.
- **Protocol:** `physiotrust/FREEZE_E23C.md`, including Amendments A1 and A2 (all pre-outcome). LF sha256
  `70834aab…3ed3df6`.
- **Code:** `7f6e4ae`. Command and timing are in `RUN_PART_L.txt`; runtime was 553 s on local CPU.
- **Results file:** `E23C_PART_L_RESULTS.json`, sha256 `49d789c2…`.

## Estimand

**The double difference:**

> **D = (R_iv − R_iw) − (R_jv − R_jw)**

- **Which quadruples count:** i ≠ j in the same person-disjoint fold, and v and w are different-theme query videos
  (position ≥ 10) within one session of each participant.
- **What cancels:** any additive person, person × session or stimulus effect cancels exactly.
- **The executable check:** CAL5 (norm + personal offset) must therefore score exactly 0.5. It did, with a maximum
  deviation of 0.0.

**Population and counts:**

- **Population:** 211 IDs, 252 videos, 27,766 video pairs and 700,517 untied quadruples.
- **Exclusions:** 31,060 quadruples were excluded by the matched DRIFT-window rule, and 1,127 rating ties.
- **Unavailable predictions:** 0.

## Results (crossed participant × video bootstrap, 1,000 draws)

| Arm | What it uses | DD concordance |
|---|---|---|
| CAL5 | norm + offset (additive) | **0.5000** (exact identity) |
| T0 = T0DC | context: presentation order, day, norm | 0.5043 |
| DRIFT | the same number of *most recent* earlier ratings, theme-blind | 0.5543 |
| **TASTE** | earlier same-session ratings of the **same theme** (siblings) | **0.5810** |

| Contrast | Mean | 95% CI | Role |
|---|---|---|---|
| **TASTE − T0** | **+0.0767** | **[+0.0449, +0.1068]** | primary (margin 0.01) |
| **TASTE − DRIFT** | **+0.0267** | **[+0.0040, +0.0493]** | primary specificity condition (lower bound > 0) |
| DRIFT − T0 | +0.0500 | [+0.0217, +0.0775] | secondary |

**Negative control, wrong-person support TASTE:** 0.4994 (SD over 200 draws 0.0028; 95% range [0.4938, 0.5045]).
It is within 0.5 ± 0.01, so it passes.

## Reading

1. **Predictable interaction exists in the ratings.**
   - **What was found:** after removing every additive person, session and stimulus effect, a person's ratings of
     *sibling videos of the same theme*, given earlier in the same session, predict their relative response to a
     new video.
   - **The size:** +0.077 concordance over context.
   - **Why it is theme-specific:** it beats an equally informed, *more recent*, theme-blind history by +0.027
     [+0.004, +0.049].
2. **Non-additive within-session drift is real as well** (DRIFT − T0 = +0.050). The double difference does not
   remove time-varying mood or scale drift. Any individual-response claim must therefore be compared against it.
3. **Implication for the E20 and E22 estimand (descriptive, same rows, no CI).**
   - **The scores:** on the within-video between-person statistic, TASTE scores 0.5786 against CAL5's 0.5439 and
     T0's 0.5037.
   - **What it suggests:** "individual-response" concordance mixes person level, drift and taste. Only the DD
     estimand separates taste from level.

## Closure items computed here (descriptive)

**C1, the exact wrong-person CAL5 on the labels population:**

- **Exact expectation:** **0.4993** over all non-self shifts.
- **Single-draw spread:** SD **0.0100**; 95% range [0.4798, 0.5200].
- **E22's 5-shift implementation on this population:** 0.5066, with single shifts between 0.489 and 0.517.
- **What it means:** a single cyclic shift is a single random draw from a null whose SD is about 0.01. A value of
  0.53 is about 2.6 null SDs above 0.5, so it is not evidence of a broken control by itself. The exact expectation is
  the right control statistic. The mounted C1 is computed in Part M.

**Part S, fold-assignment sensitivity of CHALLENGER_A's frozen CAL-5 − context:**

- **Over 20 alternative fold seeds:** SD **0.0070**, range [0.0376, 0.0631]. The original estimate was 0.0422.
- **What it means:** this training variability is ignored by the conditional bootstrap, whose SD is about 0.017.
  Combined, the uncertainty is about 0.018.
- **The original label stands** (`calibration_gain_unestablished`).

## Limits

- **Ratings, not feelings:** this concerns self-reported arousal ratings. Stable stimulus-specific *rating habits*
  could produce the same result.
- **TASTE is a theme-level lower bound.** Interaction within a theme is not identifiable here: there are only 30
  repeated person × video cells.
- **Population:** exposed, labels only, and a different fold scheme from Part M. Part M tests physiology on the
  mounted population under its own frozen primary.
