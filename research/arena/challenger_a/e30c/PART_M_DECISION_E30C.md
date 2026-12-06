# PART M decision: E30C reference-stability gate on real held sessions

**Frozen decision** (`score_e30c/1`, `status: scored`, `problems: []`, `decision_class: scientific`,
`trusted_provenance: true`):

| Label | Value |
|---|---|
| Primary | `gate_reduces_spike_harm` |
| CLEAN safeguard | `gate_clean_noninferior` |
| Against the strongest robust arm, SPIKE | `gate_noninferiority_to_robust_not_shown` |
| Against the strongest robust arm, CLEAN | `gate_noninferior_to_strongest_robust` |

**E19 key parity:** all three checks match: query-key SHA-256 `85c7cded…433c`, 109 sessions, 4,195 queries. E30C
evaluated exactly the E19 held sessions and queries.

**Data role:** post-deadline exploratory research on the exposed E19 population (eye-free, non-C1, Day 2). It is an
explanatory result, not an independent confirmation and not a hand-in result. The perturbations are synthetic
interventions on real support residuals. Query clips and targets were not changed.

## Plain-language result

The personal correction uses 5 support clips. When one of them is corrupted by a 4-unit spike, PERSONAL loses
0.0241 of equal-modality normalised MAE.

**Against the operational rule:** the envelope gate recovers about half of that harm (+0.0113, interval 0.0096 to
0.0133). On clean support it costs 0.0017, inside the 0.005 margin.

**Against always trimming:** simply dropping the most outlying clip every time (TRIM1) does better under the spike,
recovering about 89% of the harm. Its clean cost is larger: about 0.0036 by point estimate, which is not a frozen
contrast and has no interval.

So the gate is a middle option, not a dominant one. Its main failure is detection: it flagged only 23% of spiked
coordinates (F1 predicted at least 50%).

Two further findings agree with the theorem's limits:
- **Coherent shift:** a unit shift of all 5 clips is invisible to the gate (F3), as the deletion envelope predicts.
- **Gain change:** under a ×3 gain change the gate fires often and trimming makes things worse (−0.0141).

> **Correction, 6 December 2026 (numbers unchanged).** The two bullets above overstate. (i) The gate rarely flagged
> the coherent shift (flag rate 0.062 vs 0.078 clean), but the deletion envelope does not make a shift invisible: with
> a fixed prior the normal-rule width changes by at most |δ|·(c(n) − c(n−b)), not zero (counterexample 0 → 1/18;
> `../dominion/MATHEMATICS.md`). Low sensitivity is not invariance. (ii) SCALE3 multiplies normalised support
> residuals by 3; it is not a verified amplifier-gain change. (iii) SPIKE perturbs the earliest observed support value
> of each coordinate, not one whole clip.

Personal calibration itself remains the positive physiology result on clean support: PERSONAL beats the population
prior by 0.0338 (interval 0.0247 to 0.0434), that is 1.0117 → 0.9780, a 3.3% relative reduction.

## Frozen contrasts (worse arm − better arm; positive = the second arm is better)

Equal-modality normalised MAE. Each interval is a participant bootstrap (1,000 draws, seed 20261230), conditional
on the fitted models and on the comparator choice.

| Contrast | Mean | 95% interval |
|---|---|---|
| SPIKE: PERSONAL − GATE_TRIM (primary) | **+0.01135** | [+0.00960, +0.01333] |
| CLEAN: PERSONAL − GATE_TRIM (safeguard) | −0.00171 | [−0.00280, −0.00063] |
| SPIKE: BESTROBUST (TRIM1) − GATE_TRIM | −0.00638 | [−0.00837, −0.00438] |
| CLEAN: BESTROBUST (TRIM1) − GATE_TRIM | +0.00193 | [−0.00100, +0.00504] |
| SPIKE: PERSONAL − GATE_SHRINK | +0.00866 | [+0.00617, +0.01148] |
| CLEAN: PERSONAL − GATE_SHRINK | −0.00166 | [−0.00404, +0.00002] |
| SHIFT: PERSONAL − GATE_TRIM | −0.00351 | [−0.00508, −0.00208] |
| SCALE3: PERSONAL − GATE_TRIM | −0.01413 | [−0.02223, −0.00594] |
| CLEAN: POP − PERSONAL | **+0.03375** | [+0.02473, +0.04335] |
| CLEAN: POP − GATE_TRIM | +0.03205 | [+0.02251, +0.04165] |
| SPIKE: TRIM1 − GATE_TRIM | −0.00638 | [−0.00835, −0.00439] |
| CLEAN: TRIM1 − GATE_TRIM | +0.00193 | [−0.00124, +0.00498] |

The two BESTROBUST − GATE_TRIM rows have the same means as the two TRIM1 − GATE_TRIM rows, because TRIM1 was the
strongest robust arm on SPIKE and on CLEAN. Their intervals are nonetheless reported as separate scorer contrasts.

## Falsification predictions

| ID | Prediction | Observed | Met |
|---|---|---|---|
| F1 | SPIKE flag rate ≥ 0.5 | 0.231 of coordinate-sessions (0.235 / 0.227 by sign) | **no** |
| F2 | CLEAN flag rate ≤ 0.10 | 0.058 | yes (sanity check: about 0.05 by construction of the 0.95 quantile) |
| F3 | SHIFT flag rate ≤ CLEAN + 0.02 | 0.062 vs 0.078 | yes: the predicted blindness holds |
| F4 | SHIFT: abs(PERSONAL − GATE_TRIM) ≤ 0.005 | 0.0035 | yes |
| F5 | CLEAN: flagged sessions have a larger PERSONAL − POP excess | flagged −0.0399 (37 sessions), unflagged −0.0306 (72) | **no**: flagged sessions gain *more* from personal calibration |

## Descriptive aggregates

These come from the receipt and are not frozen contrasts.

| Perturbation | POP | PERSONAL | FIXED_SHRINK | MEDIAN | TRIM1 | GATE_TRIM | GATE_SHRINK |
|---|---|---|---|---|---|---|---|
| CLEAN | 1.0117 | **0.9780** | 0.9822 | 0.9905 | 0.9816 | 0.9797 | 0.9797 |
| SPIKE | 1.0117 | 1.0021 | 0.9900 | 1.0083 | **0.9843** | 0.9907 | 0.9934 |
| SHIFT | **1.0117** | 1.1463 | 1.0320 | 1.1926 | 1.1449 | 1.1498 | 1.1431 |
| SCALE3 | **1.0117** | 1.1795 | 1.0295 | 1.3001 | 1.1875 | 1.1937 | 1.1357 |

Equal-modality MAE; the best arm in each row is in bold.

- **Degradation from CLEAN, SPIKE:** PERSONAL 0.0241, GATE_TRIM 0.0110, GATE_SHRINK 0.0137, TRIM1 0.0027,
  FIXED_SHRINK 0.0078, MEDIAN 0.0177.
- **Coherent perturbations:** under SHIFT and SCALE3 every personal arm is worse than the population prior.
  FIXED_SHRINK degrades least (0.050 and 0.047). No support-only rule tested here protects against a coherent
  offset.
- **Flags:**
  - flag-eligible coordinate-sessions: 899;
  - share of sessions with any flag: CLEAN 0.34, SPIKE 0.93, SHIFT 0.37, SCALE3 0.98.
  - So a spike almost always flags *some* coordinate in the session, but mostly not the coordinates it corrupts.
- **Support:** usable support quantiles (0, 0.1, 0.5, 0.9, 1) = (0, 3, 5, 5, 5) clips.
- **Worst modality:** EDA in every cell.
- **Pooled coordinate MAE, CLEAN:** POP 0.9261, PERSONAL 0.8844.

## Extra checks requested by the audit (`posthoc_checks.py`, not part of the frozen scorer)

- **P1:** all 12 intervals satisfy lower ≤ mean ≤ upper.
- **P2:** the PERSONAL / `apply_eb` parity on CLEAN is finite and exactly 0.0.

## Scoring and provenance

```
python -B -m physiotrust.verify.score_e30c e30c/mounted --revision fbf531fb… \
    --provenance e30c/TRUSTED_PROVENANCE_E30C.json
```

- The scorer was run at X, returned exit 0 and re-derived all labels; its output is `SCORE_E30C.json`.
- `sha256sum -c SHA256SUMS.txt`: both files OK.
- The receipt's `code_sha256` 74c1fdb5… equals the code manifest at X (78 files).
- The protocol LF sha256 dc70caa5… equals the scorer pin.

## Execution

| Item | Value |
|---|---|
| Frozen candidate | `87bea58` |
| Execution commit X | `fbf531f` (parent `7487b87`); its physiotrust tree is identical to `87bea58` |
| Audit | independent `habs-evidence-auditor`: GO_TECHNICAL on `87bea58` (`AUDIT_E30C.md`) |
| Workflow run | 47598211449. Build 02:26:21–02:27:32 UTC; job 02:27:33–02:32:41 UTC; habs elapsed 0:04:59 |
| Receipt | elapsed 280.0 s; analysis stage 121.9 s of its 1,500 s budget |
| Extraction | 324 recordings, complete, 0 eye-access violations |
| Device | `cpu`. No CUDA use is claimed; the job name "run on a GPU" is not evidence of CUDA. |
| Team GPU-hours | 2.3 of 40 after the run |
| Main restored | revert commit `da196cc`. Main's tree is `031bd2a7…` (equal to `7487b87`) and the `process.py` blob is `99297dc0…` |

## Limits

- **Population:** the E19 population, already exposed. The result is explanatory, not an independent confirmation.
- **Synthetic perturbations:** the sizes (spike 4, shift 1, gain 3) were fixed before the run, but real corruptions may
  differ in size, sign and in how many clips they touch.
- **Threshold model mismatch:** τ was computed under half-sample training models but applied under the full-training
  model (audit finding). This may contribute to the low spike detection rate. It is not tested here.
- **F1 and F2:** F2 holds almost by construction. F1 failed against a prediction that the audit judged generous.
- **Conditional bootstrap:** the fitted models and the after-the-fact comparator choice are held fixed.
- **No new method claim:** neither the gate nor TRIM1 is proposed as a replacement for the operational rule from this
  run. Choosing between them now would be an outcome-driven selection on an exposed population.
