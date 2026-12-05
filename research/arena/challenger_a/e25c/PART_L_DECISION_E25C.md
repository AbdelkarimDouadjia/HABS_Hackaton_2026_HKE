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

The outer Bradley–Terry fits converged. Convergence of the inner-fold BT, α̂ Fisher-scoring and logistic fits was not recorded.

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

- 6.11% of pairs change ordering: 3.31% become correct, 2.67% become incorrect, and 0.12% are tied outcomes;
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
2. **Consistency is real and reorders almost nothing (empirically):**
   - RC − R0 improves log loss by 0.008 with an accuracy change of ≈ 0 ± 0.0003. *Correction (2026-12-05, OMEGA Decisive Ascent):* accuracy ≈ 0 is **not**
     guaranteed by construction. RC scales only the stimulus term (α̂·Δθ), not the position term, and the two arms
     have separately fitted coefficients. A deterministic witness with fold-0 coefficients reverses an R0 decision
     (`../ascent/math/MATH_ASCENT.md`). Near-zero reordering is an empirical finding.
   - This is the rank-native counterpart of the E24C B2 − B1 personal-slope result (labels +0.0128 [+0.0045, +0.0222]; mounted Part M +0.0098 log loss; no accuracy gain).
   - A "personal model" that wins only on log loss should therefore not be read as personal *ordering*.
3. **Failure to preserve: the strongest simple numeric method wins:**
   - The fully invariant pipeline is weaker than the numeric E24C references on these labels: RT − numeric T is −0.0053
     in accuracy (CI [−0.0108, +0.00002] includes 0) and −0.0070 in log loss (CI excludes 0), and RC − REF is −0.0085
     in log loss (CI excludes 0).
   - **Interpretation (hypothesis, not an ablation):** rating magnitudes, which are discarded by design, may carry
     predictive signal here. This is confounded with model family: the numeric arms also differ in estimator (means vs
     BT), slope and trend features, and untied-only training. Possible
     sources include within-person magnitude reuse, slider anchoring, or between-clip distances that dense ranks
     destroy.
   - Invariance to per-session monotone maps is therefore **bought at a measurable price**. E25C does not show that
     rank-native methods are better, only that the personal-history increment exists in both representations (E24C
     T − REF +0.0071 on labels, untied pairs only; E25C RT − RC +0.0064, ties = 0.5; the denominators differ).
4. **Not shown:**
   - anything about physiology (none used here; see E24C Part M for the mounted precise negative);
   - confirmation on an unexposed population;
   - item-specific response processes, which per-session monotone invariance does not address;
   - that the log-loss difference is mutual information (M3: an operational proper-score improvement only).

## Next step under the freeze

None on these labels: FREEZE §10 forbids alternative history features after the outcome.

A confirmatory test would need an unexposed population that is not in C1. No such population is authorized, so the
result stays explanatory.

## Independent audit and provenance resolution (2026-12-05)

**Auditor:** an independent read-only `habs-evidence-auditor`.

**Round 1 verdict:** NOT_GRANTED, pending one blocker (#1), plus one MAJOR provenance finding (#2) and minor text
findings. There were no other blockers. Checks that passed in round 1: including the §8 rule, information-time,
M1 invariance and the absence of participant data and secrets.

**Blocker #1, module hash:** resolved by read-only git checks (executor-run; the auditor relied on the reported output plus file corroboration).

- **What was compared:** the FREEZE note quoted module prefix `d249ad69` in session notes, while the run JSON records
  `b51cba2d…`.
- **Explanation:** `d249ad69…` is the sha256 of the **raw CRLF working-tree file**. `b51cba2d…` is the **LF-normalised**
  hash, which the runner computes. It equals both the raw and the LF hash of the committed blob
  `f609ffa:e25c/e25c_rank.py` (blob `9eeee4b0…`).

**Finding #2, scope of the clean check:** resolved by
`git diff --stat f609ffa 66a4ec8 -- e25c physiotrust e23c calibration_boundary.py`. Only `run_part_l_e25c.py` was added.
The frozen module, `physiotrust/`, `e23c/run_part_l.py` and `calibration_boundary.py` are unchanged between the freeze
and the run. Their working-tree state at run time was not recorded, because the runner's clean check covered only
`e25c/` and `physiotrust/`.

- **Supporting evidence:** the design counts equal E24C Part L, whose eligible set is recorded as `a4bde95b…`.
- **Not recorded:** this runner did not record an eligible-set hash. Future runners should record it.

**Text fixes:** findings #3–#7 and #10 are applied above.

**Disclosed, not changed (frozen code):**

- **Shuffle-control docstring (#8):** the `hist_shuffle` docstring's "theme-count structure" wording is inexact. At a
  cutoff, permuted theme labels may come from later rows. These are identities, not ratings, so nothing leaks.
- **Training-only invariance test (#9):** `test_training_only_transformed` checks one outer fold only, because it stops
  after fold 0.
- **Invariance-test status:** the pass claims are executor-reported; the auditor did not run them.

**Round 2 verdict:** GO_TECHNICAL (technical accuracy only; no new model claim and no hand-in change). Minor wording fixes
R2-1 to R2-3 have been applied.
