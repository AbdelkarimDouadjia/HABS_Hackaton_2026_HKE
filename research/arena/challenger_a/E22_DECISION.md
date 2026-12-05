# E22 (mounted): does static physiology add anything beyond personal calibration?

**Frozen decision (pinned scorer, no problems): `inconclusive`.**

## The test

- **Protocol:** `physiotrust/FREEZE_E22.md`, with Amendment A1 applied before any outcome. LF sha256 `1445199c…`.
- **Code:** commit `db7aea2`; code manifest `52093302…`, which matches the receipt.
- **Organizer run:** workflow run 47466687617, job `da8d0280…-d83571`, status ok, 5 min 49 s.
- **Route:** the temporary route commit `3fbf5cd` was reverted by `307d058`. `process.py` is byte-identical to a03e78d.
- **Population:** the E20 mounted population, an exposed non-C1 set. It is explanatory, not confirmatory.
  - **Stage 0 passed:** 203 IDs, 252 videos, 84 themes and 322 recordings, with 0 eye-access violations.
  - **Rows:** 14,557 valid first-exposure trials and 11,337 query rows (position 10 or later).
  - **Pairs:** 61,256 untied same-video, same-fold pairs, after 459 rating ties were excluded.

## Arm concordance (identical query cells and pairs)

| Arm | What it uses | Concordance |
|---|---|---|
| T0 | context | 0.5134 |
| T1 | context + static physiology | 0.5170 |
| T0C | context + personal offset | 0.5444 |
| CAL5 | norm + personal offset | 0.5446 |
| T1C | context + physiology + offset | 0.5358 |

## Contrasts (crossed participant × video bootstrap, 1,000 draws)

| Contrast | Mean | 95% CI | Role |
|---|---|---|---|
| **T1C − T0C** | **−0.0086** | **[−0.0330, +0.0178]** | **primary** |
| T1C − CAL5 | −0.0088 | [−0.0343, +0.0194] | secondary |
| CAL5 − T1 | +0.0276 | [−0.0176, +0.0655] | secondary |
| T0C − T0 | +0.0310 | [−0.0123, +0.0681] | secondary |
| T1 − T0 (query subset) | +0.0036 | [−0.0264, +0.0339] | secondary |

## Reading

- **Why the decision is `inconclusive`:** the primary lower bound is not above 0. The upper bound, +0.0178, is
  above the 0.01 margin, so a practical gain is *not excluded*.
- **The point estimate is negative.** Adding the 24-feature static physiology block to a calibrated context model
  lowered concordance by 0.009. This is consistent with variance from the extra features, but it is not significant.
- **Calibration's advantage over physiology is reproduced in direction but not established here:**
  - **On this population:** CAL5 − T1 = +0.028 and T0C − T0 = +0.031, but both intervals include 0.
  - **What it agrees with:** the labels-only result, where CAL-5 − context = +0.042 [+0.008, +0.075] on 211 IDs with
    116,041 pairs.
  - **Why the intervals are wider:** the mounted population has about half the pairs.
- **Negative control: the average passes, but the implementation deviates from the freeze. Disclosed.**
  - **The value:** the wrong-person CAL5 averaged over shifts is 0.5066, which is within ±0.01 of 0.5.
  - **The deviation:** Amendment A1.3 froze an average over *all* non-self cyclic shifts within fold × day groups.
    The dispatched code averages shifts 1–5 only (`e22_calibration.py:148`). The day-1 groups have about 38 sessions,
    so the average covers a small subset of the frozen shifts. The control therefore "passes under the 5-shift
    implementation". It was not re-run, and the primary label does not depend on it.
  - **Per-shift values:** 0.4997, 0.4982, 0.4981, **0.5317**, 0.5054.
  - **Why shift 4 cannot be interpreted:** the per-shift values are point estimates without uncertainty. Shift 4's
    excess, 0.032, is about 70% of CAL5's own excess over 0.5 (0.045). That is too large to dismiss and too uncertain
    to interpret. Possible explanations include a shared fold × day rating structure, a participant-code alias, or a
    recording batch. None of them is tested here. Because of it, CAL5 should not be read as a purely
    person-specific signal.
- **Post-hoc scorer gap (disclosed):** Amendment A1.4 asked the scorer to cross-check the Stage-0 thresholds (150 IDs,
  200 videos). The dispatched scorer checks `stage0_passed` but not those numbers.
  - **Checked by hand from the receipt:** 203 ≥ 150 and 252 ≥ 200.
  - **The scorer was not modified:** changing it would break the receipt's code-manifest provenance check.

## What this licenses

- **What it does not license:** any claim that static physiology adds within-video individual-response information
  beyond calibration, and any claim that it is excluded.
- **What it does license (descriptive only):** the physiology increment over calibration is estimated at −0.009, with
  a 95% CI of [−0.033, +0.018]. This is not an equivalence or exclusion claim.
- **No biological or emotion-decoding claim.**
