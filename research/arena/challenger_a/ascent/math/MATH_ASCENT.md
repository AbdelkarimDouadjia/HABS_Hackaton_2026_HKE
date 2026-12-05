# Workstream B: decision mathematics for paired individual ordering (OMEGA Decisive Ascent)

**Status:** the mathematics are elementary and are not presented as new discoveries. The contribution is their exact
application to the E25C/E24C evidence and to the design of successor arms.

**Code:** `decision_math.py`. Tests: `test_decision_math.py` (9 tests, all pass). Output: `DECISION_MATH_RESULTS.json`.

## P0: correction of the "consistency cannot reorder" claim (E25C M2)

**The frozen E25C arms** (`e25c/e25c_rank.py:42-46, 171-172`):

| Arm | Logit |
|---|---|
| R0 | η_R0 = β₁·Δθ + β₂·Δpos/10 |
| RC | η_RC = β₁′·(α̂_i·Δθ) + β₂′·Δpos/10 |

Each arm has separately fitted logistic coefficients. **α̂_i multiplies only the stimulus term, not the complete
reference logit.**

### Claim (corrected)

RC is **not** guaranteed to preserve R0's decisions. FREEZE_E25C §2 (M2) was qualified ("for pairs where the
position term does not compete"), but several later summaries dropped the qualifier:

- `FINAL_ARTIFACT.md` ("never reorders");
- `omega/LEDGER_OMEGA.md` ("does not reorder");
- the code comment at `e25c_rank.py:44` ("cannot reverse the population order");
- the audit-round text added to `PART_L_DECISION_E25C.md` ("guaranteed by construction").

Those statements are wrong as written. The ledger and decision documents are corrected; the frozen code comment is
left unchanged and disclosed here.

### Deterministic witness (fold-0 coefficients from the committed results)

**Coefficients:**

| Arm | Stimulus coefficient | Position coefficient |
|---|---|---|
| R0 | z_pop 2.0595286586318577 | z_pos −0.006546225977677819 |
| RC | z_cons 1.578203510614398 | z_pos −0.005029874934429544 |

**Input:** z_pop = −0.01, z_pos = −3 (clip a is 30 positions earlier than b), α = 0.79.

| Model | Logit | p(a ≻ b) | Decision |
|---|---|---|---|
| R0 | −0.000957 | 0.49976 | b |
| RC | +0.002622 | 0.50066 | a |

The signs are opposite, so the decisions reverse.

**General region:** for fixed z_pos, reversal occurs exactly for z_pop strictly between the two zero-crossings
−β₂z_pos/β₁ and −β₂′z_pos/(β₁′α):

- here (z_pos = −3, α = 0.79): (−0.012103, −0.009536);
- **even at α = 1:** (−0.0095613, −0.0095355). Reversal is possible without any confidence heterogeneity, because
  β₂/β₁ ≠ β₂′/β₁′.

**Without a position term** (z_pos = 0), the signs always agree (tested).

**Scope:**

- This is a synthetic mathematical witness using fitted coefficients. It does **not** claim that such pairs occur at
  any particular rate in the evaluation population.
- **Aggregate evidence:** the RC − R0 accuracy is −0.0000159 [−0.00028, +0.00024] (committed). Any reversals are rare
  and net to approximately zero, but "≈ 0" is an empirical finding, not a theorem.
- **Historical result:** E25C's frozen result and label (`inconclusive`) are unaffected, because the primary contrast
  is RT − RC. It is not rerun.

## A strictly direction-preserving confidence arm (for any successor)

**Definition:** η_conf(a, b) = exp(a_i) · η_ref(a, b). Here η_ref is the **complete** frozen reference logit (every
term, including position and history), and all of its parameters stay fixed for the comparison. a_i is any finite
real number, estimated from the participant's own history only.

**Proposition.** For every pair: sign(η_conf) = sign(η_ref), and η_ref = 0 ⇔ η_conf = 0.

**Proof:** exp(a_i) > 0 for every finite a_i. Multiplying by a strictly positive number preserves strict sign and maps
0 to 0. ∎

**Corollaries** (with the E25C scoring convention: hit = 0.5 for outcome ties and for p = 0.5):

1. **Accuracy is identical.** The decision state (a, b or prediction tie) is a function of sign(η) alone. So hit(conf)
   = hit(ref) pair-by-pair, and Δaccuracy = 0 *exactly*.
2. **Every log-loss change is confidence and calibration.** The log-loss reduction on decision-changed pairs is
   exactly 0.
3. **Abstention utility can change without any reversal.** Under the policy "act iff max(p, 1 − p) ≥ 1 − c", scaling
   |η| moves pairs across the act threshold. Confidence alone can therefore improve or worsen decision utility.

**Tests:** `DirectionPreservingConfidence` covers positive, negative and exactly-zero logits (including ±1e-300), a in
{−5, −0.69, 0, 0.33, 5}, explicit prediction ties, zero reversals, zero accuracy change, a non-zero log-loss change,
and abstain → act transitions without reversals.

**Consequence for successors:** a personal component that *changes ordering* must be added as a separate term, so that
its effect is distinguishable from confidence:

η = exp(a_i)·η_ref + g(a) − g(b).

Its accuracy change is then attributable to g, not to the confidence scaling.

## Exact accounting of decision changes (two deterministic policies, matched keys and weights)

**Notation:**

- weights w_k ≥ 0 with Σw_k = 1;
- outcome y ∈ {0, ½, 1}, where ½ is an outcome tie;
- decision state s ∈ {a, b, tie}, where tie means p = ½ exactly;
- hit(s, y) = ½ if y = ½ or s = tie; otherwise 1[s matches y].

**Identity (outcome and prediction ties):**

Δacc = Σ_k w_k [hit(s_new, y) − hit(s_old, y)]
     = C − I + ½·(T→C − T→W + W→T − C→T),

where:

| Term | Pairs it counts (all with untied outcomes) |
|---|---|
| C | strict reversals that become correct |
| I | strict reversals that become wrong |
| T→C, T→W | an old prediction tie that becomes a correct or wrong strict decision |
| W→T, C→T | a strict wrong or correct decision that becomes a prediction tie |

All other cases contribute 0: unchanged states, both predictions tied, and **every pair with a tied outcome**.

**Proof:** enumerate the 3 × 3 state transitions for untied outcomes; each contributes ±1, ±½ or 0 as listed. For
tied outcomes, hit = ½ for both policies. ∎

The numerical identity residual is < 1e-12 on 50,000 random pairs with 10% outcome ties and 5% prediction ties per
policy.

**Strict special case** (no prediction ties): Δacc = C − I. A model's net accuracy gain is *the probability of
correcting an error minus the probability of introducing one*. Every individual reversal costs as well as helps.

**Log loss:** Δll = Δll|changed + Δll|unchanged, a partition over pairs.

### Applied to the committed E25C aggregates (RT versus RC; no new data access)

| Quantity | Value |
|---|---|
| Reversal share | 0.061059 |
| Correct reversals C | 0.033141 |
| Incorrect reversals I | 0.026746 |
| Reversals on outcome ties | 0.001172 |
| **C − I** | **0.006394845140019055** |
| Reported Δacc | 0.006394845140019055 |
| Accuracy identity residual | **0.0** |
| Log-loss reduction | 0.0019322 (changed) + 0.0066891 (unchanged) = 0.0086214, identity residual 0.0 |
| **Share of the log-loss gain on unchanged-decision pairs** | **77.6%** |
| Unchanged-decision pair share | 93.9% |
| Net correct per reversal | 0.105 |

**What the residual shows:** a zero accuracy residual is consistent with no prediction ties in either arm (an exact
cancellation of the ½-terms is possible but improbable).

**Interpretation:**

- **Most reversals are coin flips.** For every 100 decisions RT reverses, about 54 become correct and 44 become wrong
  (the rest are on tied outcomes): a net of about 10.5 per 100.
- **Most of the proper-score gain is confidence.** About three quarters of RT's log-loss improvement is better
  confidence on decisions it does not change.

### Seven quantities that must not be conflated

| Quantity | What it measures | E25C evidence |
|---|---|---|
| Probability calibration improvement | reliability component of a proper score | not separately estimated |
| Prediction-confidence improvement | proper-score change on unchanged decisions | 0.00669 (RT vs RC); RC vs R0 is almost entirely this kind: log loss +0.0081, accuracy ≈ 0 |
| Decision reversal | share of pairs whose chosen clip changes | 6.11% |
| Correct reversal | reversal that fixes an error | 3.31% |
| Incorrect reversal | reversal that introduces an error | 2.67% |
| Unconditional decision utility | mean loss of a deterministic policy over all pairs | RT − RC decision-loss reduction +0.00559 [+0.00298, +0.00830] |
| Abstention utility | loss of an act-or-abstain policy at cost c = 0.35 | see the table below |

**Abstention utility (point estimates from the committed arm aggregates; no CI for RC − R0):**

| Arm | Decision loss | Coverage |
|---|---|---|
| R0 | 0.27823 | 0.604 |
| RC | 0.27583 | 0.591 |
| RT | 0.27024 | 0.610 |

**Reading:** RC − R0 reduces decision loss by 0.0024 while lowering coverage. With an abstention option, *confidence
without reordering already has decision value*, through act/abstain transitions.

## Implication for physiological evidence (the Minimum-Sufficient-Evidence question)

A physiological signal can earn a place in an individual decision system in three distinct ways:

1. **Reordering:** it changes decisions with C > I.
2. **Confidence:** it improves proper scores and abstention on unchanged decisions.
3. **Acquisition value:** its expected utility gain exceeds its acquisition cost.

The E24C Part M mounted result bounds the first channel for the frozen static pipeline: the PH1 − T accuracy upper
bound is +0.0018. Its log-loss reduction, −0.00005 [−0.00088, +0.00063], also shows no confidence channel. A successor
must report all three channels separately.
