# E25C Part L (labels, rank-native): frozen decision

**Frozen label (FREEZE_E25C.md §8): `inconclusive`.**

| Item | Value |
|---|---|
| Freeze | `f609ffa` (pushed before the run) |
| Code | `66a4ec8` (worktree clean for code: true) |
| Run | 2026-12-05 16:16:19Z → 17:15:33Z, exit 0, local CPU, one run, no tuning |
| Output | `E25C_PART_L_RESULTS.json` |
| Log | `RUN_PART_L_E25C.txt` |
| Population | the labels frame, which is **exposed**. E23C/E24C outcomes on it were known, so this result is **explanatory, not confirmatory** |
| Data excluded | no C1, no masked targets, no physiology, no eye streams |

## Design (actual)

| Quantity | Value |
|---|---|
| Participants | 211 |
| Videos | 252 |
| Sessions | 359 |
| Held pairs | 382,248, including 5,507 ties (1.44%), counted as 0.5 |
| Pairs with earlier same-theme history | 45.3% (clip a), 41.5% (clip b) |
| α̂ quantiles (5 / 25 / 50 / 75 / 95%) | 0.79 / 1.12 / 1.38 / 1.74 / 2.33 |

All outer and inner fits converged.

## Arms (participant-equal; ties = 0.5)

| Arm | Accuracy | Log loss | Decision loss | Coverage |
|---|---|---|---|---|
| R0 (rank-native population) | 0.69247 | 0.58599 | 0.27823 | 0.604 |
| RC (+ Kaplan-Damary consistency) | 0.69245 | 0.57791 | 0.27583 | 0.591 |
| RL (+ lag control) | 0.69254 | 0.57792 | — | — |
| **RT (+ personal ordinal theme history)** | **0.69885** | **0.56929** | **0.27024** | 0.610 |
| numeric B0 (E24C, same keys) | 0.69648 | 0.58232 | — | — |
| numeric REF | 0.69709 | 0.56946 | — | — |
| numeric T | 0.70417 | 0.56234 | — | — |

## Contrasts (95% crossed participant × video CI, 1,000 draws, conditional on fitted predictions)

| Contrast | Accuracy | Log-loss reduction |
|---|---|---|
| **RT − RC (primary)** | **+0.00639 [+0.00288, +0.01047]** | **+0.00862 [+0.00549, +0.01174]** |
| RT − RL (time-matched) | +0.00631 [+0.00273, +0.01055] | +0.00863 [+0.00545, +0.01181] |
| RC − R0 (consistency) | −0.00002 [−0.00028, +0.00024] | +0.00807 [+0.00316, +0.01380] |
| RT − numeric T | −0.00532 [−0.01081, +0.00002] | −0.00695 [−0.01235, −0.00140] |
| R0 − numeric B0 | −0.00401 [−0.00879, +0.00111] | −0.00367 [−0.00794, +0.00106] |
| RC − numeric REF | −0.00464 [−0.00996, +0.00099] | −0.00846 [−0.01435, −0.00226] |

**Decision utility (abstain cost 0.35, threshold 0.65, fixed before the run):** RT − RC loss reduction +0.00559
[+0.00298, +0.00830].

**Decision changes, RT versus RC (all eligible pairs):**

- 6.11% of pairs change ordering: 3.31% become correct, 2.68% become incorrect, and 0.12% are tied outcomes;
- the log-loss gain splits into 0.00193 from changed pairs and 0.00669 from unchanged pairs.

**History-theme shuffle control (20 draws):**

- mean RT_shuffle − RC accuracy +0.0000178, 2.5–97.5% range [−0.0003, +0.00023];
- passes (≤ 0.005).

## Rule application

| Condition | Value | Met? |
|---|---|---|
| Accuracy upper bound < 0.01 (for `excluded`) | 0.01047 | no |
| Accuracy mean ≥ 0.01 (for `supported`) | 0.00639 | no |
| Log-loss lower bound > 0 | 0.00549 | yes |
| RT − RL lower bound > 0 | 0.00273 | yes |
| Shuffle passes | yes | yes |

Neither the `excluded` nor the `supported` condition holds, so the label is → **`inconclusive`**.

## Reading

1. **Personal ordinal history reorders, a little:**
   - Using orders only, a participant's own earlier theme preferences move about 0.6 accuracy points beyond a
     confidence-only model.
   - The effect survives the time-matched lag control and the history-theme shuffle, and it also improves the proper
     score and the prespecified decision loss.
   - It is below the predeclared 1-point practical margin in mean. A 1-point effect is not excluded (upper bound
     1.05).
2. **Consistency is real and does not reorder (M2 confirmed on data):**
   - RC − R0 improves log loss by 0.008 with an accuracy change of ≈ 0 ± 0.0003.
   - This is the rank-native counterpart of the E24C B2 − B1 personal-slope result (+0.0098 log loss, no accuracy).
   - A "personal model" that wins only on log loss should therefore not be read as personal *ordering*.
3. **Failure to preserve: the strongest simple numeric method wins:**
   - The fully invariant pipeline is weaker than the numeric E24C references on these labels: RT − numeric T is −0.0053
     in accuracy and −0.0070 in log loss (CI excludes 0), and RC − REF is −0.0085 in log loss.
   - **Interpretation:** rating magnitudes, which are discarded by design, carry predictive signal here. Possible
     sources include within-person magnitude reuse, slider anchoring, or between-clip distances that dense ranks
     destroy.
   - Invariance to per-session monotone maps is therefore **bought at a measurable price**. E25C does not show that
     rank-native methods are better, only that the personal-history increment exists in both representations (E24C
     T − REF +0.0071 on labels; E25C RT − RC +0.0064).
4. **Not shown:**
   - anything about physiology (none used here; see E24C Part M for the mounted precise negative);
   - confirmation on an unexposed population;
   - item-specific response processes, which per-session monotone invariance does not address;
   - that the log-loss difference is mutual information (M3: an operational proper-score improvement only).

## Next step under the freeze

None on these labels: FREEZE §10 forbids alternative history features after the outcome.

A confirmatory test would need an unexposed population that is not in C1. No such population is authorized, so the
result stays explanatory.
