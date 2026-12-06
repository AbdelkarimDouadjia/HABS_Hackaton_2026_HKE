# LEVIATHAN §23: three papers, checked against their publication records (6 December 2026)

- **What was checked.** The bibliographic details were confirmed on 6 Dec 2026 from the publisher or index pages
  linked below: PMLR, IDEAS/RePEc, and the Econometric Society or RePEc.
- **What was not checked.** The full texts were not re-read for this record. The statements of results summarise the
  published abstracts and standard readings, and the statements of assumptions are kept at that level. Before any
  claim leans on a specific theorem, its exact conditions must be read in the paper.

## 1. Agarwal and Zhang (2022), *Minimax Regret Optimization for Robust Machine Learning under Distribution Shift*

COLT 2022, PMLR 178:2704–2729 (<https://proceedings.mlr.press/v178/agarwal22b.html>; arXiv 2202.05436).

| Field | Content |
|---|---|
| **Result** | Distributionally robust optimisation (minimising the worst-case *risk*) can have large *regret* under shift. Minimising the worst-case regret over the family (MRO) has regret guarantees uniformly over the test distributions, under the paper's conditions. |
| **Assumptions** | A family of test distributions, and regret measured against the best predictor *in the hypothesis class* for each distribution. Learning-theoretic conditions on the class and losses, given in the paper. |
| **Applicability** | E31C and E32A train exactly an MRO-type objective: max over intervention conditions of training risk minus a reference. **Difference:** our reference is the best of a *fixed comparator set* A0 (four named arms), not the best in the class. The family is four or six *synthetic support interventions*, not natural distribution shifts. |
| **Novelty overlap** | The minimax-regret training objective is not ours; it must be cited as MRO. What is specific here: the comparator-set reference, the clean-cost cap, the participant-balanced equal-modality loss, and the support-only intervention family. |
| **Implementation consequence** | Already in place: the objective is solved exactly (LP), and the reference is computed on the same training data. Its regret guarantees do not transfer automatically, because our reference set and family differ. |
| **Falsification test** | If held max regret of the MRO-trained arm is not lower than that of the risk-minimising arm (CLEAN_FIT, E31C's negative control) under the declared family, MRO bought nothing here. |
| **Measured consequence** | None yet. E31C is frozen and not run. |

## 2. Fang and Santos (2019), *Inference on Directionally Differentiable Functions*

*Review of Economic Studies* 86(1):377–412, DOI 10.1093/restud/rdy049
(<https://ideas.repec.org/a/oup/restud/v86y2019i1p377-412..html>).

| Field | Content |
|---|---|
| **Result** | When the estimator is asymptotically Gaussian, full (Hadamard) differentiability of the functional is necessary and sufficient for the standard bootstrap to be consistent. For functionals that are only directionally differentiable, such as max and min, they give an alternative resampling scheme that remains consistent. |
| **Assumptions** | An asymptotically Gaussian underlying estimator, and a functional that is Hadamard directionally differentiable. |
| **Applicability** | MaxRegret(a) = max_e [R_e(a) − min_b R_e(b)] is a max of mins, so it is directionally but not fully differentiable wherever two conditions or two reference arms tie. The E31C participant bootstrap of ΔMaxRegret may then be inconsistent near ties. |
| **Novelty overlap** | None claimed. This is a limitation we inherit. |
| **Implementation consequence** | E31C is frozen with the standard bootstrap, so its interval is reported as **approximate**, and T7 (min_e ≤ ΔMaxRegret ≤ max_e) gives conservative bounds that do not depend on differentiability. For E32A, the design also reports the *argmax condition and its runner-up gap*, so a reader can see whether the functional sits near a kink. |
| **Falsification test** | If the bootstrap distribution of ΔMaxRegret is markedly bimodal, or the top two conditions differ by less than their bootstrap SD, treat the interval as unreliable and fall back to the T7 bounds. |
| **Measured consequence** | None yet. No run. |

## 3. Armstrong, Kolesár and Plagborg-Møller (2022), *Robust Empirical Bayes Confidence Intervals*

*Econometrica* 90(6):2567–2602, DOI 10.3982/ECTA18597 (<https://www.econometricsociety.org/doi/10.3982/ECTA18597>).

| Field | Content |
|---|---|
| **Result** | Parametric EB intervals, which assume normally distributed means, can undercover badly when that assumption fails. They build intervals around the linear EB shrinkage estimator with a critical value that accounts for shrinkage bias. These intervals have an *average* coverage guarantee across units, whatever the distribution of the means, and are about as short as parametric EBCIs when the means are in fact Gaussian. |
| **Assumptions** | Approximately normal unit-level estimates with known (or estimated) standard errors; linear shrinkage; moment constraints on the means. The guarantee is on average coverage, not on each unit. |
| **Applicability** | The M18 per-coordinate rule is EB-style shrinkage of a personal mean toward a rest-conditioned prior. E32A's λ_m is a shrinkage factor. Any interval placed around a shrunk personal level (E19's prediction regions, or a future per-person band) inherits the undercoverage risk they describe. |
| **Novelty overlap** | None claimed. Our shrinkage is a forecasting device, scored by MAE; we make no coverage claims for shrunk levels. |
| **Implementation consequence** | Do not add a per-person confidence band around an E32A prediction without a robust EBCI-type critical value. If one is ever reported, call it *average* coverage across participants, never per-participant coverage. |
| **Falsification test** | On synthetic data with heavy-tailed true personal levels, nominal-95% parametric bands around shrunk levels should cover clearly below 95%, and robust EBCIs should not. |
| **Measured consequence** | None. No interval was built. |
