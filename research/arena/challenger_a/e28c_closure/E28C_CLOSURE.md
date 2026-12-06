# E28C closure: exact quantities, oracle-regret decomposition, referee witnesses

Written 2026-12-06, after E28C was scored. **Nothing here changes a frozen E28C label, scorer or hash.** Every number
comes from the organizer receipt `../e28c/mounted/physiotrust_e28c_study.json` (sha256 in `../e28c/mounted/SHA256SUMS.txt`)
via `regret_decomposition.py` → `REGRET_DECOMPOSITION.json` and `audit_witnesses.py` → `AUDIT_WITNESSES.json`.
Tests: `test_e28c_closure.py`. E28C is not repeated.

## 1. Frozen decision, unrounded

| Quantity | Value |
|---|---|
| L(T_ONLY) | 0.2647225340448286 |
| L(VALUE_USE) | 0.26519850268955075 |
| L(ORACLE_USE) | 0.2568309266337395 |
| V_policy = L(T) − L(VALUE_USE) | −0.000475968644722158, 95% CI [−0.0019775756677666, +0.0009287613072034] |
| V_oracle = L(T) − L(ORACLE) | +0.007891607411089074, 95% CI [+0.0063063180, +0.0101020046] |
| VALUE_ACQ − T reduction | −0.000114221605282, 95% CI [−0.0005996547, +0.0003885467] |
| Labels | `value_use_gain_excluded`, `value_use_noninferior_to_T`, `value_acquire_gain_excluded` |

**Wording limits (binding for paper, slides, demo and defense):**

- The exclusion applies to *this frozen linear value policy* on *this exposed population*. It is not a claim that no
  policy, feature set or population could show a gain.
- Non-inferiority within 0.005 is a statement about the participant-balanced average. It is not a safety guarantee
  for any individual participant or query.
- The oracle reads outcomes. +0.0079 shows that the margin was empirically reachable *within the outcome-aware action
  family "use P or T per pair"* on these predictions. It is not a power calculation and not evidence that any
  deployable policy could learn the gain.
- The crossed bootstrap is conditional on the fitted predictions and policies (nothing is refitted per draw), so the
  intervals do not include model-fitting variability.

## 2. Oracle-regret decomposition

With participant-balanced weights over the 200,423 untied held pairs, G_i = L(T_i, Y_i) − L(P_i, Y_i), A_i ∈ {0, 1}
the policy's choice, G⁺ = max(G, 0), G⁻ = max(−G, 0):

  V_policy = E[A G],  V_oracle = E[G⁺],  V_oracle − V_policy = E[(1 − A) G⁺] + E[A G⁻]

(a one-line identity: G⁺ − A G = (1 − A) G⁺ + A G⁻). The first term is missed beneficial switches, the second is
harmful accepted switches.

| Quantity | Value |
|---|---|
| Regret V_oracle − V_policy | 0.008367576055811232 |
| Regret compatible with the 0.005 margin (V_oracle − 0.005) | 0.002891607411089074 |
| Required share of the oracle (0.005 / V_oracle) | 63.358% |
| Required regret reduction from the observed policy | 65.443% |
| Missed beneficial E[(1 − A) G⁺] | between 0.0039729 and 0.0056109 (47.5% to 67.1% of regret) |
| Harmful accepted E[A G⁻] | between 0.0027567 and 0.0043946 (32.9% to 52.5% of regret) |

The two terms are identified only up to one free parameter (section 3), hence the intervals. They are exact bounds
under the receipt aggregates, not estimates. No individual observation is reconstructed.

**The optimal rule depends on E[G | I], not on realised G.** A deployable policy observes information I and can at
best use P iff E[G | I] > 0; its value E[(E[G | I])⁺] ≤ E[G⁺] by Jensen's inequality. The oracle–Bayes gap is
unknown and may be most of the regret. This is standard decision theory, not a new theorem.

## 3. Case table identified from aggregates

Under the E27C abstention loss (c = 0.35) each differing case has two possible gains. Coverage and selective risk give
error mass = coverage × selective risk and loss = errors + c (1 − coverage); for T_ONLY, P_ALWAYS and ORACLE_USE this
yields five linear equations in six population masses (A, B, C, D, F⁺, F⁻). Solving the four non-FLIP masses from the
coverage and error differences and substituting into the differing-share identity leaves a residual equal to
F⁺ + F⁻ exactly (algebra in `regret_decomposition.case_masses`). On the mount the residual is −9.7 × 10⁻¹⁷: **FLIP mass
is zero**, consistent with the zero FLIP coefficients in all five inner folds.

| Case (participant-weighted mass) | G if switched | Mass |
|---|---|---|
| T acts / P abstains, T wrong | +0.65 | 0.0059204 |
| T acts / P abstains, T right | −0.35 | 0.0112106 |
| T abstains / P acts, P right | +0.35 | 0.0115524 |
| T abstains / P acts, P wrong | −0.65 | 0.0076163 |
| FLIP | ±1 | 0 (identity residual −9.7e-17) |

The table reproduces V_oracle (0.65·A + 0.35·C = 0.007891607411089066 versus receipt 0.007891607411089074).

**What the table explains.** Switching in case 2 helps iff Pr(T right | I) < 1 − c = 0.65. Realised T accuracy in
case 2 is 65.44%, so the mean gain of always switching there is −0.0044 per pair: almost exactly break-even. In case 3
switching helps iff Pr(P right | I) > 0.65; realised P accuracy is 60.27%, mean gain −0.0473 per pair: P is
overconfident on the harder pairs where T abstains. The oracle's value therefore sits in *local miscalibration* of T
and P. Among the pairs VALUE_USE switched, 43.7% were helpful, below the 48.1% base rate among all differing pairs:
the four frozen features did not locate the miscalibration.

## 4. Free parameter and its range

VALUE_USE's helpful and harmful masses (0.0061216, 0.0078763) and its coverage change fix its case-2 mass
(K = 0.0083369) and case-3 mass. With t = mass of case-2 helpful switches, the other three masses are linear in t; the
error-mass identity d − a = m − K holds to 1.4 × 10⁻¹⁷ (a second consistency check). Box constraints from section 3
give t ∈ [0.00046056, 0.00592039], which produces the intervals in section 2.

## 5. Referee source audit: witnesses and consequences

All witnesses call the frozen functions of `physiotrust/e28c_evidence_use.py` (31246e0) on constructed inputs.

| Item | Witness (constructed) | Mount consequence | Label affected? |
|---|---|---|---|
| A. `apply_policy` matches budgets by row count, not participant-weighted mass | Participant a: 1 row; b: 9 rows; each weighs 0.5. Equal count rate 0.1; weighted use rate VALUE 0.0556 versus UNCERTAINTY 0.5 | Weighted use rate among differing pairs: VALUE 0.385619, UNCERTAINTY 0.397719 (+1.21 pt, +3.1% relative), RANDOM 0.385644. Acquire: VALUE 0.223819, UNCERTAINTY 0.243087 (+1.93 pt). Because FLIP mass is 0, abs(G) ≤ 0.65, so the extra mass can move UNCERTAINTY_USE's loss by at most 0.000286 | No. The primary and safety labels use only L(T) − L(VALUE_USE); the matched comparators enter only the `gain_supported` branch, which was not reached |
| B. `fit_policy` re-weights participants inside the differing subset | x: 1 differing row of 100 (G = +0.65); y: 50 of 100 (G = −0.35). Subset weights predict +0.150 (use P); weights of the operational objective predict −0.330 (keep T); using P in that cell changes population loss by −0.0843 | Estimand mismatch between the fitted value model and the frozen objective. Not leakage: the outer evaluation of whatever policy was fitted stays valid | No. It can only make the fitted policy less suited to the objective, which is one more reason the exclusion is specific to this policy |
| C. Acquisition cost charged per derived pair | 200,423 pairs from 14,557 rows: at least 27.5 pair-ends per query row. If acquired pairs were independent, 99.9% of clips would be touched by one or more acquired pairs | The κ curve is in loss units per derived pair. It is not a recording, sensor, calibration or compute cost. Recording and calibration are paid per session; sensors per modality and session; compute per pair (negligible). The physical saving of VALUE_ACQ is unknown from the receipt | No (descriptive only) |
| D. Aggregate reproduction is not prediction or key parity | Two prediction sets with identical aggregate loss 0.175 and different per-key digests | E28C reproduced E27C's T and P losses exactly, which is necessary but not sufficient for prediction parity. The receipt has no prediction-key digest | No. Future receipts should carry `prediction_key_digest` (sorted key, p_T, p_P at 17 significant digits; implemented in `audit_witnesses.py`) |
| E. Bootstrap conditional on fitted predictions and policies | n/a (definition) | FREEZE_E28C §7 already says so. The jury headline, START_HERE, PART_M_DECISION and CLAIMS now say it where the E28C interval is quoted | No |

## 6. Files changed by this closure (wording only; numbers unchanged)

- `../e28c/E28C_RESULTS_FOR_JURY.json`: headline narrowed; `wording_revision` field added.
- `../e28c/PART_M_DECISION_E28C.md`: power and universal-absence wording removed; oracle and non-inferiority limits added.
- `../release/START_HERE.md`, `../release/CLAIMS.json`: same limits; comparator text names the oracle as outcome-aware.
- `../final/jury/slides/build_deck.py`: "oracle bound" → "outcome-aware oracle …, not a power bound"; week-2 note no
  longer asserts where a future benefit must come from.
