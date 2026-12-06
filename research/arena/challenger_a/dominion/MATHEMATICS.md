# DOMINION mathematics: corrected envelope interpretation, minimax regret, break-even, convex mixtures

6 December 2026. Every statement below marked **[tested]** has an executable witness in `math_witnesses.py` and a
regression test in `test_dominion.py`, run against the implemented functions (`physiotrust/reference_stability.py`,
`physiotrust/e30c_reference.py`), not against re-implementations. The decision-theoretic facts are standard; the
contribution is their careful application to personal physiological calibration, not new theory.

## 1. Correction: coherent shifts and the deletion envelope

**What was wrong.** The scope note of `reference_stability.py` (frozen in `87bea58`, E30C) said the envelope "cannot
detect a coherent shift … (the envelope then stays narrow)". As a general statement this is false when the prior is
held fixed, which is exactly the operational situation (the rest-conditioned prior does not move with the support).

**Counterexample [tested, W1].** Normal rule θ_m(r) = π + Σ(r_i − π)/(m + λ), π = 0, λ = 5, n = 5, b = 1.
Support [0,0,0,0,0]: every estimate is 0, width 0. Support [1,1,1,1,1]: θ_5 = 5/10 = 0.5, θ_4 = 4/9 ≈ 0.4444, so the
width is 1/18 ≈ 0.0556.

**Constant support [tested, W2].** For r_i = a and δ = a − π, every retained subset of size m gives
θ_m = π + c(m) δ with c(m) = m/(m + λ) for m > 0 and c(0) = 0 (θ_0 = π). c is increasing in m, so the envelope over
d = 0..D deletions has width |δ| (c(n) − c(n − D)), which equals |δ| λD / ((n + λ)(n − D + λ)) when n − D > 0.
- linear in |a − π|;
- zero when λ = 0 (the plain mean is translation-equivariant), and when D = 0;
- increasing in D; for fixed D, of order λD/n² as n grows; maximised over λ at λ = √(n(n − D)).

**General fixed-prior bound [tested, W3].** Let W(r) be the width with prior π fixed and D = min(b, n).
- *normal:* every endpoint at retained size m moves by c(m) δ, so |W(r + δ) − W(r)| ≤ |δ| (c(n) − c(n − D)).
- *huber, laplace:* both are jointly translation-equivariant, θ_m(r + δ; π + δ) = θ_m(r; π) + δ, and nondecreasing
  in π and in each r_i. Hence for δ ≥ 0, θ_m(r + δ; π) = θ_m(r; π − δ) + δ ∈ [θ_m(r; π), θ_m(r; π) + δ]; each
  endpoint moves by an amount in [0, δ], so |ΔW| ≤ |δ|. The bound is not vacuous in practice: on random support with
  λ = 2 the Laplace width moved by up to 0.33 per unit shift.
- *zero:* the estimate is π, width 0, unaffected.

**What is true [tested, W4, W5].**
- *Joint translation* of support and prior by δ translates every endpoint by exactly δ: the width is invariant, for
  all four rules.
- *Fixed retained cardinality* (normal rule): each per-d width U_d − L_d is shift-invariant. The full envelope mixes
  cardinalities, which is where invariance fails. (The demo's existing test checks exactly this per-d statement.)

**Sensitivity is not identification.** A support-only shift δ with a fixed prior is observationally identical to a
genuine change δ in the person's level relative to the prior. Any statistic of (support, prior), including the
envelope width, takes the same value under both explanations. So the width *can* change under a coherent shift, but
the change cannot reveal whether the shift is a sensor offset or physiology. The correct statements are:
1. the envelope is an exact bound on the estimate under deletions (unchanged);
2. under a fixed prior a coherent shift changes the width by at most |δ| κ (κ above), so a width threshold has
   little power against small coherent shifts, which explains E30C's F3 (SHIFT flag rate 0.062 vs CLEAN 0.078);
3. no support-only statistic can identify the cause of a coherent shift; that needs independent information.

## 2. Physical acquisition unit [tested, W6]

`e30c_reference.perturb(…, "SPIKE_*")` adds the spike to the earliest *finite* support value of each coordinate. If
coordinate A is observed on clip 1 and coordinate B is missing on clip 1 but observed on clip 2, it perturbs clip 1
for A and clip 2 for B. E30C's SPIKE is therefore a per-coordinate intervention: "one corrupted value per coordinate",
not "one corrupted physical recording". Physical acquisition is counted in clips; one clip supplies several
coordinates, which are not independent acquisitions. The successor protocol (FREEZE_E31C) adds a slot-level
intervention that corrupts every observed coordinate of one physical support clip and leaves missing ones missing.

## 3. Minimax regret over a finite condition family [tested, W7]

Let E be a finite set of conditions, A a fixed finite comparator family, R_e(a) finite risks, and for p in the
simplex Δ(E) let R_p(f) = Σ_e p_e R_e(f).

**Identity.** sup_{p ∈ Δ(E)} [R_p(f) − min_{a∈A} R_p(a)] = max_e [R_e(f) − min_{a∈A} R_e(a)].

*Proof.* R_p(f) − min_a R_p(a) = max_a [R_p(f) − R_p(a)] is a maximum of functions linear in p, hence convex in p,
so its supremum over the simplex is attained at a vertex p = e. At a vertex it equals R_e(f) − min_a R_e(a). ∎
The same value is obtained for the oracle-comparator regret R_p(f) − Σ_e p_e min_a R_e(a): it is linear in p and is
≥ the fixed-comparator version (since min_a Σ_e p_e R_e(a) ≥ Σ_e p_e min_a R_e(a)), with equality at vertices.

*Assumptions and scope.* One mixture shared by all participants; a fixed, finite comparator family; the risks of the
predefined conditions only. It says nothing about unlisted corruptions, other intervention sizes, or arbitrary
distribution shift.

**Participant-dependent conditions.** If participant i may face its own condition e_i, the adversarial regret is
sup_{e_1..e_N} [N⁻¹ Σ_i R_{i,e_i}(f) − min_a N⁻¹ Σ_i R_{i,e_i}(a)]. It is ≥ the shared-mixture value and ≤
N⁻¹ Σ_i max_e [R_{i,e}(f) − min_a R_{i,e}(a)] (per-participant oracle regret). The upper bound needs per-participant
risks, which exist only inside the mount. E31C reports it as a secondary endpoint; it is not computable from the E30C
receipt.

## 4. Break-even prevalence [tested]

For arms a (better on CLEAN) and b (better under corruption X), with c = R_b(CLEAN) − R_a(CLEAN) > 0 and
g = R_a(X) − R_b(X) > 0, under the two-point mixture R(p) = (1 − p) R(CLEAN) + p R(X):
R_b(p) − R_a(p) = (1 − p) c − p g, which is zero at p* = c/(c + g); b has lower mixture risk iff p > p*. If c ≤ 0 and
g ≥ 0, b weakly dominates (p* = 0); if c ≥ 0 and g ≤ 0 there is no crossing. p* is a property of the two risk vectors
under a hypothetical mixture. It is **not** an estimate of how often real HABS support is corrupted.

## 5. Convex combinations of calibration estimators [tested, W8]

For θ_w = Σ_a w_a θ_a (w in the simplex) and any target y, |y − Σ_a w_a ŷ_a| ≤ Σ_a w_a |y − ŷ_a| (triangle
inequality). Equal-modality MAE is a positive linear average of absolute errors with weights fixed by the
availability masks, so on **identical keys and masks** R_e(θ_w) ≤ Σ_a w_a R_e(θ_a).
- A *randomised* choice of arm a with probability w_a has expected risk exactly Σ_a w_a R_e(θ_a).
- The *deterministic* combination is at most that, and can be strictly better (errors of different sign cancel);
  its exact risk needs per-query predictions and cannot be inferred from aggregate arm risks.
- Linear structure: FIXED_SHRINK = ½ POP + ½ PERSONAL exactly. A mixture of {POP, PERSONAL} is a shrinkage factor;
  adding TRIM1 is the only genuinely new direction among the E30C arms.

## 6. Applied to the E30C receipt (descriptive, `regret_analysis.py` → `E30C_REGRET_ANALYSIS.json`)

All values are recomputed from the hash-pinned receipt (sha256 `db9e12e5…`); they are post hoc on an exposed
population, carry no interval, and select nothing.

| Arm | CLEAN | SPIKE | SHIFT | SCALE3 | Max regret | Worst MAE |
|---|---|---|---|---|---|---|
| FIXED_SHRINK | 0.9822 | 0.9900 | 1.0320 | 1.0295 | **0.02025** | 1.0320 |
| POP | 1.0117 | 1.0117 | 1.0117 | 1.0117 | 0.03375 | **1.0117** |
| GATE_SHRINK | 0.9797 | 0.9934 | 1.1431 | 1.1357 | 0.13136 | 1.1431 |
| PERSONAL | 0.9780 | 1.0021 | 1.1463 | 1.1795 | 0.16779 | 1.1795 |
| TRIM1 | 0.9816 | 0.9843 | 1.1449 | 1.1875 | 0.17574 | 1.1875 |
| GATE_TRIM | 0.9797 | 0.9907 | 1.1498 | 1.1937 | 0.18192 | 1.1937 |
| MEDIAN | 0.9905 | 1.0083 | 1.1926 | 1.3001 | 0.28831 | 1.3001 |

- **Two objectives, two winners.** POP has the lowest worst-condition *risk*: its prediction ignores the support,
  so no support corruption can move it. FIXED_SHRINK has the lowest worst-condition *regret*: it keeps about 87.5% of
  PERSONAL's clean advantage over POP (clean penalty 0.0042) while losing at most 0.020 to the best arm in any
  condition. POP's regret is driven by CLEAN (it gives up the 0.0338 personal gain); FIXED_SHRINK's by SHIFT.
- **FIXED_SHRINK vs GATE_TRIM:** 88.9% lower maximum regret. **FIXED_SHRINK vs PERSONAL:** 12.5% lower worst MAE.
  FIXED_SHRINK's clean penalty 0.0042 is inside the 0.005 margin by point estimate only; no interval exists.
- **Recovery under SPIKE** has two estimands that must not be mixed:
  - recovery of degradation, (deg_PERSONAL − deg_a)/deg_PERSONAL: GATE_TRIM 54.2%, TRIM1 88.7%;
  - recovery of spike loss, (R_SPIKE(PERSONAL) − R_SPIKE(a))/deg_PERSONAL: GATE_TRIM 47.2%, TRIM1 73.7%.
  The first rewards an arm for not moving: POP scores 100% on it and −40% on the second. Only the second measures
  prediction error under corruption.
- **Break-even prevalence (hypothetical mixture with CLEAN):**

| a vs b (condition) | p* |
|---|---|
| PERSONAL vs GATE_TRIM (SPIKE) | 0.1306 |
| PERSONAL vs TRIM1 (SPIKE) | 0.1700 |
| GATE_TRIM vs TRIM1 (SPIKE) | 0.2319 |
| PERSONAL vs FIXED_SHRINK (SPIKE) | 0.2585 |
| PERSONAL vs FIXED_SHRINK (SHIFT) | 0.0355 |
| PERSONAL vs FIXED_SHRINK (SCALE3) | 0.0273 |
| PERSONAL vs POP (SHIFT / SCALE3) | 0.2005 / 0.1675 |

  Fixed shrinkage pays for itself once coherent corruptions exceed about 3% prevalence, but needs about 26% spike
  prevalence; the right estimator depends on the *type* and *rate* of corruption and on the clean cost.
- **Aggregate mixture upper bound (illustrative, never a candidate):** the LP over the seven aggregate arms gives
  67.79% FIXED_SHRINK + 32.21% POP with a max-regret bound 0.01373. Its clean upper bound violates the 0.005
  safeguard; certifying the safeguard from aggregates alone needs ≥ 97.33% on FIXED_SHRINK (bound 0.01971). This
  illustrates the robustness / clean-accuracy conflict. It does not show that every deterministic mixture fails.

## 7. Consequence for the successor (E31C)

The question that remains open, and is not answerable from aggregates: at a **matched clean cost**, does a
training-learned convex combination that includes a trimmed component reduce worst-condition regret beyond the
best training-tuned shrinkage factor? The strongest simple reference is therefore not the fixed ½ shrinkage but the
shrinkage factor tuned on training data under the same clean constraint. See `physiotrust/FREEZE_E31C.md`.
