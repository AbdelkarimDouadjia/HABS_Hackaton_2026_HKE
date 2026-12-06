# Bounded personalization: what a correction budget guarantees, and what it does not

Claude (challenger A), 6 December 2026. **Mathematical results with executable witnesses**
(`bounded.py`, `test_leviathan.py`). These are not empirical results. The individual inequalities are classical
(triangle inequality, convexity, Kelley 1960); no worldwide novelty is claimed. What is specific to this work is how
they are applied to session-calibrated physiological forecasts and to the HABS equal-modality scoring rule.

## Setting

- **Reference:** yhat0 ∈ ℝ^J is a *fixed* reference prediction: the population model plus the rest-conditioned prior,
  in normalised residual units. It must not depend on the support being protected.
- **Personal prediction:** a session's support gives a correction d, and the personal prediction is
  yhat_P = yhat0 + d.
- **Loss:** L_a(y, ŷ) = Σ_j a_j |y_j − ŷ_j|, with fixed weights a_j ≥ 0.

## T1–T2. Deterministic excess-loss bound, and its tightness

For every y ∈ ℝ^J:

  L_a(y, yhat0 + d) − L_a(y, yhat0) ≤ Σ_j a_j |d_j|.

*Proof.* For each j, |y_j − yhat0_j − d_j| ≤ |y_j − yhat0_j| + |d_j| (triangle inequality). Multiply by a_j ≥ 0 and
sum. ∎

**Tightness.**

- At y = yhat0 the left side equals Σ_j a_j |d_j|, so sup_y equals the bound exactly.
- At y = yhat0 + d the left side equals −Σ_j a_j |d_j|.
- Hence the excess loss ranges exactly over [−B(d), B(d)], with B(d) = Σ a_j |d_j|.
- With a budget |d_j| ≤ r_j, the guaranteed worst excess is Σ a_j r_j, attained by d_j = ±r_j and y = yhat0.

**What it is.** It bounds the *additional* loss relative to the stated reference, for any outcome. It is not an
absolute-error guarantee: if yhat0 is far from y, so is yhat_P. It is not a probability of correct state inference
and not a safety guarantee.

## T3. Impossibility: no non-zero correction helps for every outcome

If d ≠ 0 and a_j > 0 for some j with d_j ≠ 0, then the outcome y = yhat0 makes the personal prediction strictly
worse: the reference loss is 0, the personal loss is B(d) > 0. ∎

- **Minimal scalar witness:** yhat0 = 0, d = 1, y = 0 gives reference loss 0 and personal loss 1.
- **Scalar characterisation:** |y − yhat0 − d| < |y − yhat0| ⟺ (y − yhat0 − d/2)·d > 0. The correction helps exactly
  when the outcome lies beyond the midpoint in the direction of the correction.

## T4. What a statistical improvement guarantee needs

For a scalar outcome Y ~ F and d > 0:

  E|Y − yhat0| − E|Y − yhat0 − d| = ∫_{yhat0}^{yhat0+d} (1 − 2F(t)) dt.

It follows from d/da E|Y − a| = 2F(a) − 1. The gain is positive whenever F(t) < 1/2 on the interval, that is, when
the correction moves toward the conditional median without passing it. An overshoot past the median can make the
expected gain negative (witness: gamma sample, d = 3 × median).

So an expected-improvement guarantee needs an assumption about the conditional median of the outcome given the
support. A deterministic budget supplies no such assumption. The guarantees are different objects:

| Guarantee | Needs |
|---|---|
| Deterministic excess loss ≤ B (T1) | fixed reference, fixed weights, fixed units |
| Expected improvement > 0 (T4) | a correction that does not overshoot the conditional median |
| P(personal better than reference) | the distribution of Y beyond the midpoint (T3) |
| Worst-condition empirical risk | measured on held sessions under a declared intervention family |
| Coverage of a prediction region | a calibrated interval procedure (E19), recalibrated for any new centre |
| Individual biological validity | not addressed by any of the above |

## T5. Support perturbation, and what it cannot cover

**Support perturbation.** Hold yhat0 fixed. Let two support sets give admissible corrections d and d′ with
|d_j|, |d′_j| ≤ r_j. Then, for every y:

  |L_a(y, yhat0 + d) − L_a(y, yhat0 + d′)| ≤ Σ_j a_j |d_j − d′_j| ≤ 2 Σ_j a_j r_j.

The first step is the reverse triangle inequality per coordinate. The bound is tight: take d = r, d′ = −r and
y = yhat0 + r, which gives exactly 2Σ a_j r_j. So arbitrary corruption of the *support* can move the loss by at most
2B, whatever the corruption.

**Not covered** (each breaks the "fixed reference, fixed units, fixed weights" premise):

- **Anchor change.** If the anchor itself is wrong by e, the excess against an uncorrupted anchor can reach
  Σ a_j(|e_j| + |d_j|). Example: e = 1, B = 0.1 gives an excess of 1.1. The budget controls only d.
- **Unit change** (normalisation rescaled by s): the budget in old units becomes s·B.
- **Population model refitted, or prediction horizon changed:** this changes yhat0, so it is an anchor change.
- **Coordinate mask or weights changed:** see T6.
- **Observation unavailable:** no loss is scored for that coordinate. That is a scoring change, not a protection.

## T6. Missingness: two contracts

**(A) Prediction-time contract.** The requested coordinates and their weights a are fixed before the outcome. Then T1
applies as stated: the bound is Σ a_j |d_j|.

**(B) Retrospective contract.** The score uses whichever coordinates are observed. For a session, the
equal-modality score is:

- per coordinate, the mean error over queries with that target observed;
- then, per modality, the mean over coordinates with any observed target;
- then the mean over modalities with any observed coordinate;
- then, across sessions, the participant-balanced mean.

Every step is a convex combination, so the session score is Σ_{j,q} w_{jq}(M)·|err_{jq}| with w ≥ 0 and Σ w = 1,
for every observed mask M. Hence:

  excess ≤ Σ w_{jq}(M) |d_j| ≤ max_{j observed} |d_j| ≤ max_j r_j.

- **A uniform coordinate radius r** bounds the retrospective excess by r for every mask and every normalised
  nonnegative weighting.
- **Modality radii r_m** bound it by max over the *observed* modalities of r_m, and by the weighted average
  Σ_m w_m(M)·r_m for the specific mask.
- **A full-mask weighted budget does not transfer to (B).** In the witness:
  - full-mask weights for the HABS layout of 4/2/2/2 coordinates per modality, and one EDA correction d = 1, give a full-mask weighted
    budget of 1/8;
  - the mask that keeps only that EDA coordinate scores an excess of 1;
  - that is 8 times the full-mask budget;
  - brute force over all 1,023 masks confirms that this is the worst mask *for that correction*;
  - for one EEG coordinate (full-mask weight 1/16) the ratio is 16, which exceeds J = 10. In general the ratio can reach 1 / min_j a_j. (Corrected 6 December 2026 after an evidence audit; the earlier text said "up to J times".)
- **Rule.** Under contract (B), declare budgets per coordinate (a uniform r, or modality radii r_m) and report the
  bound as the maximum radius over observed coordinates. Never choose the budget from which targets turn out to be
  observed. Never drop coordinates to meet it.

## T7. Max-regret differences and simultaneous bounds

Let MaxRegret(a) = max_e [R_e(a) − min_{b∈A0} R_e(b)].

**Difference bound.** For two arms S and M:

  min_e [R_e(S) − R_e(M)] ≤ MaxRegret(S) − MaxRegret(M) ≤ max_e [R_e(S) − R_e(M)].

*Proof.* Let e* attain MaxRegret(S). Then MaxRegret(S) − MaxRegret(M) ≤ (R_{e*}(S) − ref_{e*}) − (R_{e*}(M) − ref_{e*})
≤ max_e [R_e(S) − R_e(M)]. The lower bound is the same argument with M's maximiser. ∎

Consequences:

- **A sufficient, not necessary, certificate.** If S is worse than M in every condition (min_e > 0), then
  MaxRegret(S) > MaxRegret(M). The witness shows this is not necessary: M is worse in one condition (by 0.2), yet
  has the lower max regret (0.2 vs 0.5).
- **Simultaneous bounds.** If L_{a,e,b} ≤ D_{a,e,b} = R_e(a) − R_e(b) ≤ U_{a,e,b} hold simultaneously, then
  max_{e,b} L ≤ MaxRegret(a) ≤ max_{e,b} U, because MaxRegret(a) = max_{e,b} D_{a,e,b}. These bounds are conservative.

**The E31C bootstrap.** It recomputes the minimum and maximum in each participant resample. That is appropriate but
approximate for a directionally differentiable functional (Fang and Santos 2019). It is conditional on the fitted
models; the overlapping cross-fitted training sets are not resampled. No exact finite-sample coverage is claimed.

## T8. Intervention direction

Pooling the +δ and −δ variants answers a 50/50 direction-mixture question.

- Method A has losses 0.8/1.2, method B 1.0/1.0. Both pool to 1.0, but their worst directions are 1.2 and 1.0.
- E31C keeps its pooled estimand, as frozen.
- A successor that cares about an unknown global direction must freeze signed variants as separate conditions.
- T1 and T5 hold whatever the direction, because they hold for every outcome and every admissible pair of
  corrections.

## §15. Optimality certificate for the frozen E31C optimiser (audit; optimiser unchanged)

- **Method.** Kelley cutting planes on the 3-simplex, using supporting planes R_e(w) ≥ R_e(w_k) + g_kᵀ(w − w_k) and
  an outer relaxation of the clean cap. This gives a valid lower bound with at most 8 LP variables. Any truly
  feasible point gives an upper bound.
- **Exact check.** Every synthetic set is also solved by the exact per-term LP, assembled as a sparse matrix
  (about 18,000 variables and 36,000 rows for 25 sessions).
- **Convergence.**
  - On six of the eight problems (four sets × two arms), Kelley closes to the exact optimum within 1e-14.
  - On both toy_25_sessions problems it stops at the 400-iteration cap, with a bound 3.0 × 10⁻⁷ below the exact optimum
    (0.074129526).
  - The lower bound stays valid either way; the exact LP settles the value.
- **Grid gap.** On every synthetic training set the E31C grid solution is feasible, and at most 6.06 × 10⁻⁴ above the
  exact optimum (`OPT_CERTIFICATE.json`, field `grid_gap_to_exact`). That is the price of the 0.01-then-0.001 grid on these
  toys, not a defect.
- **Limits.** This certifies a training optimum only. It says nothing about held or population performance, and it
  was not run on real training sets, which exist only on the organiser mount.
