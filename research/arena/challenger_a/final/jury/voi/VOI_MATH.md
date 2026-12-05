# Value of physiological information: when is more evidence worth acquiring?

**Status:** mathematical note and executable reference (`voi.py`, 16 tests in `test_voi.py`, all passing). It is a
**mathematical demonstration**. No acquisition policy has been empirically evaluated on HABS participants.

**Novelty:** none claimed for the mathematics. This is the expected value of sample information (EVSI) and of perfect
information (EVPI) of classical Bayesian decision theory:

- Raiffa & Schlaifer, *Applied Statistical Decision Theory* (1961);
- Howard, "Information value theory", *IEEE Trans. Systems Science and Cybernetics* 2(1), 1966.

The costly-feature view of acquisition as sequential decision making follows Janisch, Pevný & Lisý (arXiv:1909.02564)
and their hierarchical deep-sets follow-up (DOI 10.1007/s10994-024-06565-4). The fork D literature ledger verifies
those citations.

**What we contribute:** the application to an individual Neuro-AI measurement setting, with:

- a measurement-validity gate;
- an explicit abstention cost;
- an explicit acquisition cost;
- a separation of seven distinct actions;
- a link to our measured evidence.

## 1. Setup

| Symbol | Meaning |
|---|---|
| Y ∈ {0, 1} | ordinal outcome (Y = 1: clip A is rated higher than clip B) |
| X | information already legitimately available (population model, personal history) |
| Z | additional physiological evidence that could be acquired |
| q(X) = P(Y = 1 \| X) | current probability |
| q(X, Z) = P(Y = 1 \| X, Z) | probability after the evidence |

**Losses:**

| Outcome | Loss |
|---|---|
| correct action | 0 |
| incorrect action | 1 |
| abstain | c ∈ (0, ½] |
| acquire Z | k ≥ 0, added |

**Assumptions** (all must hold for the theorem; each one fails in identifiable ways in practice):

| | Assumption | Failure mode in our setting |
|---|---|---|
| A1 | q(X) and q(X, Z) are the *true* conditional probabilities (correct model and calibration) | Our models are fitted. Miscalibration can make the computed V negative or inflated |
| A2 | Z is observed before the action is chosen | A post-clip-b physiology pair prediction is a **retrospective conditional prediction**, not pre-viewing forecasting |
| A3 | c and k are known and fixed in advance | In HABS, acquisition cost (time, sensors, burden) has never been measured |
| A4 | the decision maker acts optimally given its information | — |
| A5 | Z measures what it is assumed to measure (validity gate passes); acquiring Z does not change Y | A failed quality gate means Z is discarded |

## 2. Lemma 1: the Bayes risk at probability q is r(q) = min(q, 1 − q, c)

**Proof.** Given probability q:

| Action | Expected loss |
|---|---|
| predict A | 1 − q |
| predict B | q |
| abstain | c |

The optimal action attains the minimum. ∎

**Action convention:** act iff max(q, 1 − q) ≥ 1 − c; predict A iff q ≥ ½; otherwise abstain. This is exactly
`ascent/math/decision_math.py:decision_loss`. The test `test_action_convention_matches_decision_math` checks that the
expected loss of that convention equals r(q) on a grid.

**Properties.** r is a minimum of three affine functions, so it is **concave**, **piecewise linear** and satisfies
0 ≤ r ≤ c. It has three linear pieces:

| Interval | r(q) | Optimal action |
|---|---|---|
| [0, c] | q | predict B |
| [c, 1 − c] | c | abstain |
| [1 − c, 1] | 1 − q | predict A |

## 3. Lemma 2 (martingale): E[q(X, Z) \| X] = q(X)

**Proof.** By the tower property, E[P(Y = 1 \| X, Z) \| X] = P(Y = 1 \| X). This uses A1. ∎

## 4. Theorem: 0 ≤ V(X) ≤ r(q(X))

**Definition.** V(X) = r(q(X)) − E[r(q(X, Z)) \| X].

**Proof.**

- **Lower bound.** Jensen's inequality for the concave r, together with Lemma 2, gives
  E[r(q(X, Z)) \| X] ≤ r(E[q(X, Z) \| X]) = r(q(X)). Hence V ≥ 0.
- **Upper bound.** r ≥ 0, so E[r(q(X, Z)) \| X] ≥ 0. Hence V ≤ r(q(X)). ∎

**When the upper bound is attained.** V = r(q) iff r(q(X, Z)) = 0 almost surely, that is, iff q(X, Z) ∈ {0, 1}
almost surely: Z is perfect information, and V equals the EVPI. With Z = Y, the binary channel at accuracy 1 gives
exactly r(q) (test `test_value_approaches_perfect_information`).

**Corollary 1 (when V = 0).** Since r is piecewise linear and concave, Jensen holds with equality iff the conditional
law of q(X, Z) is concentrated on one closed linear piece. That is:

> **V(X) = 0 iff one action is optimal for almost every realisation of the evidence.**

**Corollary 2 (information value is not confidence).** r(q) is the most that *any* evidence could be worth. V depends
on whether the evidence can **move the decision across a boundary**.

**Witness (bounded evidence, exact, test `test_bounded_evidence_cannot_cross_boundary_gives_exact_zero`):** q = 0.95,
c = 0.35, and Z is a 70%-accurate copy of Y.

- The posteriors are 0.891 and 0.978. Both are ≥ 0.65, so both still predict A.
- Hence V = 0 exactly (numerically −2·10⁻¹⁷), although r(q) = 0.05 > 0.

**Witness (ranking by uncertainty is not ranking by value, test `test_higher_uncertainty_can_have_lower_value`):**

| Query | q | Evidence | r(q) | V |
|---|---|---|---|---|
| uncertain | 0.5 | weak, s = 0.2 | 0.35 | 2.6·10⁻⁵ |
| confident | 0.8 | strong, s = 3 | 0.20 | 0.153 |

The query with higher uncertainty has almost no value of evidence.

**Stopping bound.** If r(q) ≤ k, then V ≤ r(q) ≤ k, so acquisition can never pay. This needs no model of Z at all.
It is cheap and conservative (test `test_stopping_bound`).

## 5. A coherent evidence model and its closed form

**The naive model fails.** "Add N(0, s²) noise to the logit" violates Lemma 2: E[q′] ≠ q.

**The coherent model.** The equal-variance Gaussian log-likelihood-ratio channel. If W \| Y = 1 ~ N(s/2, 1) and
W \| Y = 0 ~ N(−s/2, 1), the log-likelihood ratio is λ = sW, with:

- λ \| Y = 1 ~ N(+s²/2, s²);
- λ \| Y = 0 ~ N(−s²/2, s²);
- posterior q′ = σ(logit q + λ).

Here s is the separation (d′). E[q′] = q exactly; the test `test_martingale_coherence` checks this to 10⁻⁷ under
quadrature.

**Closed form.** Let ℓ = logit q, m = s²/2, L = log((1 − c)/c) and Φ the normal CDF. Then

```
E[r(q′)] = q·Φ((−L−ℓ−m)/s)                                  [Y=1, choose B]
         + (1−q)·Φ((−L+ℓ−m)/s)                               [Y=0, choose A]
         + c·{ q·[Φ((L−ℓ−m)/s) − Φ((−L−ℓ−m)/s)]
             + (1−q)·[Φ((L−ℓ+m)/s) − Φ((−L−ℓ+m)/s)] }        [abstain]
```

**Special case c = ½** (no abstention; L = 0). This reduces to the Bayes error q·Φ(−ℓ/s − s/2) + (1 − q)·Φ(ℓ/s − s/2).
The test `test_closed_form_zero_one_loss` checks it to 10⁻¹².

**Agreement.** The closed form and the 4,001-node trapezoid quadrature, which the demo mirrors in JavaScript, agree
to 10⁻⁵ on a 7 × 3 × 3 grid. Because equal-variance Gaussian channels are Blackwell-ordered in s, V is
non-decreasing in s (test `test_value_monotone_in_separation`).

**Illustrative values** (c = 0.35; synthetic inputs, not HABS estimates):

| q | s | V | P(predict A / predict B / abstain) after the evidence |
|---|---|---|---|
| 0.50 | 0.5 | 0.012 | 0.115 / 0.115 / 0.770 |
| 0.50 | 1.5 | 0.142 | 0.378 / 0.378 / 0.244 |
| 0.62 | 1.5 | 0.152 | 0.539 / 0.234 / 0.227 |
| 0.80 | 0.5 | 0.0025 | 0.950 / 0.000 / 0.049 |
| 0.80 | 3.0 | 0.153 | 0.790 / 0.171 / 0.039 |

## 6. The seven actions this framework separates

| Action | Formal condition | What it changes |
|---|---|---|
| Population prediction | use q_pop when no individual evidence passes its gate | nothing individual |
| Confidence adjustment | η → e^a·η_ref (`decision_math.eta_conf`), a ∈ ℝ | \|η\| only. It can switch **act ↔ abstain** but **never A ↔ B**. Proof: sign(e^a·η) = sign(η). Test: `test_confidence_only_evidence_never_reverses_choice` |
| Individual ordering change | sign(η_new) ≠ sign(η_ref) | the predicted clip. Δaccuracy = correct − incorrect reversals (`ascent/math/MATH_ASCENT.md`) |
| Request more physiological evidence | V(X) > k under A1–A5 | the decision to acquire |
| Abstain | c ≤ q ≤ 1 − c after all acquired evidence | an act is avoided at cost c |
| Reject an invalid measurement | quality gate fails | Z is discarded. V of a rejected measurement is 0, so it never justifies k |
| Stop acquisition | r(q) ≤ k (stopping bound) or V(X) ≤ k | further acquisition |

## 7. Relation to the failed guided-acquisition experiment (not renamed)

**The historical rule.** Rule **A1** (`research/h100/RELIABILITY_INTERVALS_FREEZE.md`; scorer
`research/h100/score_reliability.py:52`) works as follows:

- It extends calibration from 5 to 10 early video clips for the ρ = 0.5 share of sessions with the **highest
  PERSONAL uncertainty score σ**.
- The value is measured as the MAE reduction of physiological *coordinates*, relative to random allocation.

**The outcome.** A1 **failed** on both C2 and H100 (`physiotrust/evidence.json:REL-H100-DECISION`, scorer output
`A1_guided_acquisition: false`; `NEG-GUIDED-ACQUISITION`).

**Why the VoI rule is a different question.**

| Aspect | A1 | VoI rule |
|---|---|---|
| Endpoint | MAE of continuous physiological coordinates | risk of a **binary ordinal decision with abstention** |
| Ranking quantity | an uncertainty score σ | V(X) |

Corollary 2 shows that uncertainty bounds value from above but does not rank it. A1's failure is therefore
*consistent with* the theory: uncertainty-ranked acquisition need not target those who gain. It does not test the VoI
rule.

**What the VoI rule needs.** It requires a calibrated **pre-posterior** model of how q would move given Z, and explicit
costs. Neither exists for HABS physiological evidence. **No claim is made that the VoI rule would succeed where A1
failed.**

## 8. What our measured evidence says about the value of physiological information

| Evidence | Measured result | VoI reading |
|---|---|---|
| E24C Part M (mounted, scored; static clip physiology on top of personal history T; c = ½, accuracy) | PH1 − T = −0.000035 [−0.00207, +0.00179] | The **realised** value of this pipeline's static physiology, averaged over pairs, is below 0.0018 in error-probability units. It is not the ideal V: a better model of the same Z could realise more. Under any declared acquisition cost above about 0.002 per decision, this pipeline's physiology could not pay for itself on average (illustrative; costs are unmeasured) |
| E25C (labels, exposed) | 77.6% of the history log-loss gain comes from pairs whose ordering does not change; RT − RC decision-loss reduction (c = 0.35) +0.00559 [+0.00298, +0.00830] | Personal history mostly acts as **confidence adjustment**, with a small ordering-change component. Decision utility can change through act/abstain transitions without any reversal |
| E19 (mounted, scored) | session-fraction assurance 0.9083 [0.8532, 0.9541]; exploratory adaptive budget 7.440 vs fixed K10 9.523 usable slots | **Evidence sufficiency** for *physiological coordinates*: how much calibration evidence a session needs before a joint guarantee holds. It does **not** transfer to arousal-ordering posteriors |
| E26C duration audit (outcome-blind, local non-C1 release) | declared clip 10.0 s for 4,941/4,941 aligned trials; physical median 10.25 s, max 11.60 s; 0 trials ≥ 12 s | "Request evidence beyond 10 s" is not available in this protocol. The evidence that can be acquired per clip is bounded by the stimulus |

**Operational status:** the VoI acquisition policy is an **untested operational hypothesis** for HABS. To test it
requires:

1. per-query held-out predictions with and without Z, from an authorized, predeclared evaluation;
2. a calibration check of q and q′;
3. declared c and k;
4. a comparison of realised decision loss under VoI-guided, random and uncertainty-ranked (A1-type) acquisition, with
   matched budgets.

Only aggregate physiological results are available, so no individual acquisition decision has been empirically
evaluated.

## 9. Reproduce

```
python -B research/arena/challenger_a/final/jury/voi/voi.py          # writes voi_test_vectors.json (144 vectors)
python -B -m unittest discover -s research/arena/challenger_a/final/jury/voi -p "test_voi.py" -v
```

The demo `final/jury/demo/index.html` embeds `voi_test_vectors.json` and re-computes every vector in JavaScript on
load (self-check panel).
