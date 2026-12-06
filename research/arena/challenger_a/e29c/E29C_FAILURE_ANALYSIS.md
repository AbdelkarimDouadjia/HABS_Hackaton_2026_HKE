# E29C failure analysis (post hoc)

**Evidence class: SYNTHETIC. Every explanation below is DERIVED and POST HOC.**

- No participant data, organizer mount, C1 reserve or masked target was read.
- `e29c_witness.py`, `FREEZE_E29C.md` and `E29C_RESULTS.json` were not edited.
- The 2 frozen predictions stay **NOT MET**. Nothing is relabelled. This file explains them after the fact.
- No claim here is about real data.

Labels used: **[exact]** recomputed from frozen code; **[derived]** proved here; **[approx]** first-order
approximation; **[post hoc]** new computation that was not part of the frozen campaign.

## Provenance

| Item | Value |
|---|---|
| Worktree / HEAD | `research/arena-claude-20261205` @ `95fed4f4c6278bc357e5248d539ee9cddab248ab` (new files uncommitted) |
| Freeze (LF sha256) | `c450a92e…1a51354` (unchanged) |
| `E29C_RESULTS.json` sha256 | `f5ed8ff4…dae164f` (same as `E29C_REPORT.md`) |
| `e29c_witness.py` sha256 | `5f1ca470…2925fa11c` |
| Analysis code | `e29c_failure_analysis.py` (sha256 `f152ead9…9409f00`) |
| Output | `E29C_FAILURE_ANALYSIS.json` (sha256 `a300ed32…3ece9059`) |
| Analysis seed | 20261206 (new stream; the E29C streams are reused unchanged) |
| Environment | Python 3.12.1, numpy 2.4.6, `PYTHONDONTWRITEBYTECODE=1`, `-B` |

Commands (from the worktree root):

```
python -B research/arena/challenger_a/e29c/e29c_failure_analysis.py      # exit 0
python -B -m unittest discover -s research/arena/challenger_a/e29c -p test_e29c_failure_analysis.py -v
# Ran 16 tests in 23.9 s, OK, exit 0
```

## 1. The two mismatches

The frozen label rule: `harmful` if E > 1.05·G; else `degraded` if E > 1.25·E0; else `robust`.
E = arm RMSE under the witness, E0 = arm RMSE on W0, G = GLOBAL RMSE.

Note: in the frozen record, W5 ROBUST was predicted `degraded` and observed `robust` (not the reverse).

| [exact] | E | E0 | G | 1.05·G | 1.25·E0 | E/G | E/E0 | Predicted | Observed |
|---|---|---|---|---|---|---|---|---|---|
| W2 ROBUST | 0.607226 | 0.335730 | 0.614244 | 0.644956 | 0.419663 | 0.989 | 1.809 | harmful | degraded |
| W5 ROBUST | 0.361670 | 0.335730 | 0.614244 | 0.644956 | 0.419663 | 0.589 | 1.077 | degraded | robust |

- W2: E is 0.0377 below the harm line. It is 0.188 above the degraded line. The bootstrap interval for E − G is
  [−0.023, +0.008], so its sign is not determined.
- W5: E is 0.058 below the degraded line.

### Why W2 ROBUST was not harmful

ROBUST is `laplace_eb_1d(r, 0, λ = 4)`. **[derived]** Its optimality condition is
λ·θ = #(r > θ) − #(r < θ). The estimate depends on signs, not on magnitudes.

- When noise grows, fewer values change sign as θ moves. So ROBUST shrinks harder toward 0 by itself.
  **[approx]** weight w = 2nf/(λ + 2nf), with f the noise density at its median.
  w = 0.666 at SD 1 and 0.399 at SD 3.
- **[exact]** The measured slope of θ̂ on b drops from 0.666 (W0) to 0.403 (W2).
  PERSONAL keeps its fixed weight 10/15: slope 0.668 → 0.670.
- **[approx]** RMSE prediction for ROBUST at SD 3: 0.596 (observed 0.607). For PERSONAL **[derived, exact formula]**
  0.663 (observed 0.673).
- The frozen prediction treated ROBUST like PERSONAL, with fixed shrinkage. That was the error.

The harm does arrive, at a larger noise. **[post hoc]** same common random numbers, noise multiplier s:

| s | 2.0 | 2.5 | 2.75 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| PERSONAL RMSE | 0.474 | 0.572 | 0.622 | **0.673** | 0.724 | 0.775 | 0.827 | 0.879 |
| ROBUST RMSE | 0.504 | 0.561 | 0.585 | 0.607 | 0.626 | 0.643 | **0.658** | 0.673 |

Bold marks the first grid point above the harm line 0.645.

- PERSONAL: **[derived]** harmful once SD > 2.834. The frozen s = 3 sits just past this line.
- ROBUST: first harmful grid point s = 3.75. The frozen s = 3 sits below it.
- **[derived]** As s → ∞, ROBUST does not fall back to GLOBAL. θ̂ becomes (sign sum)/λ, with variance n/λ² = 0.625.
  Predicted RMSE limit 1.001; observed 0.9995 at s = 10⁶. ROBUST's influence is bounded but its noise is not zero.

### Why W5 ROBUST was not degraded

The noise is Exp(1) − 1: mean 0, median m = ln 2 − 1 = −0.307, density at the median f = 0.5.

- **Naive frozen reasoning [derived]:** add the full median bias to the clean error.
  √(0.3357² + 0.307²) = 0.455 > 0.420, so "degraded".
- **What happens:** shrinkage scales the bias by w. A higher density at the median (0.5 vs 0.399) both raises w
  and lowers the variance.
  - **[approx]** w = 0.714, mean error w·m = −0.219, variance 0.051 (vs 0.070 when clean), RMSE 0.358.
  - **[exact]** measured mean error −0.195 and RMSE 0.362.
- The bias is real but is partly offset by the variance gain. Ratio E/E0 = 1.077, well short of 1.25.
- PERSONAL is unaffected: the mean is unbiased and the noise variance is still 1 (RMSE 0.296 vs 0.295).

## 2. Taxonomy of reference corruption

**[post hoc]** P = 400, n = 10, J = 10 synthetic cells, with the E29C common random numbers. Correct target is b,
except where noted. Envelope = mean deletion-envelope width at budget 1 (`reference_stability.envelope`).

| Type | Support residuals look like | Envelope (PERS / ROB) | Gate open | RMSE GLOBAL / PERS / ROB / GATED | Degrades |
|---|---|---|---|---|---|
| clean | median ≈ 0, s_MAD 0.89, SD/MAD 1.06 | 0.22 / 0.17 | 0.817 | 0.614 / **0.295** / 0.336 / 0.382 | none |
| contamination (10% +8, artefact) | mean − median +0.63, SD/MAD 2.04, max dev 5.1 MAD | **0.52** / 0.18 | 0.307 | 0.614 / 0.801 / **0.377** / 0.537 | PERSONAL (harmful) |
| genuine within-person variation (same support; query shares excursions; target b + 0.8) | identical to contamination | identical | identical | 1.018 / **0.657** / 0.790 / 0.967 | ROBUST and GATED (they discard real signal) |
| distribution shift (skewed support) | median −0.24, mean − median +0.26, s_MAD 0.60 | 0.20 / 0.15 | 0.474 | 0.614 / **0.296** / 0.362 / 0.486 | ROBUST mildly; GATED (closes) |
| unit/gain change (support × 2) | s_MAD 1.77, shape unchanged | 0.44 / 0.25 | 0.467 | 0.614 / 0.475 / **0.401** / 0.554 | PERSONAL (amplified level and noise) |
| insufficient support (n = 2) | too few values to judge | 0.23 / 0.29 | 0 | 0.614 / **0.482** / 0.508 / 0.614 | precision only; nothing harmful |
| session-to-session variation (query level + η, SD 0.5) | identical to clean | identical to clean | 0.817 | 0.792 / **0.579** / 0.600 / 0.629 | all arms lose; the support cannot see η |
| centre instability (coherent +1) | median +1, dispersion identical to clean | 0.22 / 0.17 | 0.817 | **0.614** / 0.731 / 0.747 / 0.714 | all personal arms (harmful) |
| scale instability (noise × 3) | s_MAD 2.66, shape unchanged | **0.66** / 0.30 | 0.119 | 0.614 / 0.673 / **0.607** / 0.620 | PERSONAL (harmful) |

Notes:

- Contamination and genuine variation have **the same support**. Only the target differs, and the best arm flips
  from ROBUST to PERSONAL.
- Centre instability and session variation leave every dispersion statistic, the gate and the envelope width
  unchanged. **[exact]** W1 vs W0 dispersion statistics agree to 1e-9; the gate-open rate is 0.817 in both.
- Scale and gain problems are visible as a large s_MAD and a wide envelope. Location problems are not.

## 3. Observational equivalence (non-identifiability)

Each pair gives **bitwise-identical support residuals** under two stories that need different query corrections.
**[exact]** All four pairs pass this in code. Every support-only rule (PERSONAL, ROBUST, GATED, GLOBAL, both
envelopes) returns identical outputs under both stories.

| Pair | Story a (target θ_a) | Story b (target θ_b) | Δ |
|---|---|---|---|
| A. coherent offset | sensor offset +δ on support; level 0.3 | genuine personal level 0.3 + δ | δ = 1.0 |
| B. session shift | query session = support session | query session level + η | η = 0.8 |
| C. contamination vs heavy tail | one +8 artefact, query clean | genuine excursions (p = 0.1, A = 8) shared by the query | pA = 0.8 |
| D. gain vs level | support at gain 2, level 0.3 | level 0.6, noise SD 2, gain 1 (2× is exact in floating point) | 0.3 |

The law-level version holds too. For example, in C the support is level + ε + A·B with B ~ Bernoulli(p) under both
stories, so the two support distributions are equal (total variation 0).

### Proposition (two-point lower bound) **[derived]**

Assumptions:

1. The support S has the same law under stories a and b (TV = 0), or TV(P_a, P_b) = t in general.
2. The correct correction is θ_a under a and θ_b under b, |θ_a − θ_b| = Δ. It is fixed given the story, or shifted
   by exactly Δ under a coupling.
3. For the noisy-query absolute bound: the query is y = θ_h + σZ, with Z symmetric and independent of S.

Then for **every** rule T(S), including randomised ones:

- squared oracle regret: max_h E(T − θ_h)² ≥ (1 − t)·Δ²/4;
- absolute error to θ_h: max_h E|T − θ_h| ≥ (1 − t)·Δ/2;
- absolute error on a noisy query: max_h [E|T − y| − E|θ_h − y|] ≥ (1 − t)·g(Δ/2), where
  g(u) = E|u + σZ| − E|σZ|.

Proof:

- For any real t: (t − θ_a)² + (t − θ_b)² ≥ Δ²/2, and |t − θ_a| + |t − θ_b| ≥ Δ.
- g is convex and symmetric, so g(u) + g(Δ − u) ≥ 2g(Δ/2).
- Then E_a L_a + E_b L_b ≥ ∫ min(p_a, p_b)(L_a + L_b) ≥ (1 − t)·(pointwise bound).
- The maximum is at least the average. At t = 0 the midpoint rule attains Δ²/4 and Δ/2, so the bound is tight. ∎

Under squared loss with query noise, the regret equals E(T − θ_h)² by independence. So the first bound is the
minimax regret.

**[exact] Direct check** (grid minimax over decisions, and quadrature for g, σ = 1):

| Pair | Δ²/4 | grid min-max (squared) | Δ/2 | g(Δ/2) closed form | g(Δ/2) by quadrature |
|---|---|---|---|---|---|
| A | 0.2500 | 0.2500 | 0.50 | 0.09771 | 0.09771 |
| B and C | 0.1600 | 0.1600 | 0.40 | 0.06299 | 0.06299 |
| D | 0.0225 | 0.0225 | 0.15 | 0.00896 | 0.00896 |

Implemented rules pay at least the bound in every pair. Their maximum squared regrets:

- A: PERSONAL 0.368, ROBUST 0.490, GATED and GLOBAL 1.69.
- C: PERSONAL 0.190, ROBUST 0.693.
- On the C vector, ROBUST is closest under the artefact story (error 0.033). PERSONAL is closest under the genuine
  story. No support-only rule wins both.

## 4. Safeguards without identification

Still useful:

| Safeguard | What it guarantees | Status |
|---|---|---|
| Deletion envelope | If at most b values are corrupted (any size), the clean-subset estimate lies inside [L, U]. Deleting the bad values is one of the subsets it covers. | **[derived]** from the module theorem; **[exact]** checked on 100 random cases per estimator |
| ROBUST bounded influence | \|θ̂ − prior\| ≤ n/λ = 2.5. Replacing k values moves θ̂ by at most 2k/λ. Proof: the sign sum changes by at most 2k, and the score has slope ≥ λ. | **[derived]**; worst shift seen 0.997 ≤ 1.0 for k = 2 (PERSONAL: 1792) |
| Shrinkage toward the population | Cuts the damage of any support error by n/(n + κ). At n = 0 it equals GLOBAL exactly. Never harmful at n ≤ 2 (W6). | **[exact]** in E29C |
| Widening uncertainty | Report the envelope, or add ±Δ_max/2 when a bounded unexplained offset is declared. This makes the uncertainty honest; it does not fix the point estimate. | design rule |
| Fallback (GATED or GLOBAL) | Caps the loss at GLOBAL's level when scale or tail problems are detected (W2, W3). | **[exact]** in E29C |

Cannot help:

- **Coherent shift and session shift are invisible to any support-only rule.** This follows from Section 3: the
  rule's input is identical, so its output is identical.
- **[exact]** Under a coherent shift δ:
  - the gate decision does not change;
  - the ROBUST envelope width stays ≤ 2/λ = 0.5;
  - the PERSONAL width grows by at most |δ|·(10/15 − 9/14) = 0.0238·|δ|;
  - meanwhile PERSONAL moves by 10δ/15.
  
  Example: at δ = 10, the width is 0.35 while the estimate moved 6.67.
- Robust location cannot separate an artefact from a genuine extreme clip (pair C). Choosing between the mean and
  the median is a modelling choice, not something the data can decide.
- Only information from outside the support can break these ties. Examples: chronological same-session support (the
  pipeline's design), an independent anchor (rest or calibration signal), or a hardware gain log.

## 5. Limits

- Synthetic only. Which corruption types occur in HABS recordings, and how often, is unknown here.
- The [approx] formulas are first-order large-n approximations. They match the measured RMSE to within about 0.01
  here, but they are not exact.
- The scale sweep and the taxonomy are post hoc and single-seed (common random numbers). They are explanations, not
  new predictions. A finer crossover than the 0.25 grid step was not computed.
- The pair examples use one fixed draw each. The law-level equality is shown by construction, not by testing.
