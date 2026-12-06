# Literature transfer: robust calibration, abstention and hierarchical conformal prediction

Written 2026-12-06 by Worker E (an AI agent) on branch `research/arena-claude-20261205` (HEAD `95fed4f`).
Draft for team review. Nothing here is a new experiment. No number below is new: every HABS number is quoted from a
committed file, and its path is given.

## How each source was checked

| Label | Meaning |
|---|---|
| **Crossref** | title, authors, venue, volume, issue, pages and year read from `api.crossref.org/works/<doi>` this session |
| **Publisher page** | the journal or proceedings landing page was read this session |
| **Full text (part)** | the named passage of the paper was read this session |
| **Abstract** | only the abstract was read |
| **Not verified** | cited from knowledge; not checked online this session |

## Our quantities that the sources are connected to

| Quantity | Value | Source |
|---|---|---|
| E19 session assurance | 109 Day-2 sessions, 4,195 queries; share of sessions with ≥ 80% of queries jointly covered 0.908256880733945, participant-bootstrap 95% CI [0.8532, 0.9541]; frozen rule: lower bound ≥ 0.85 (met by 0.0032) | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` → `mounted_executions.E19`; `release/CLAIMS.json` (E19-PRIMARY) |
| E19 worst-modality coverage | 0.9409445527741173 | same |
| E19 width ratio vs Stage A cross-fitted intervals | 2.3187448021862447 | same |
| E19 mean width 10.0777 | 10.07769923149687: organiser receipt `physiotrust_e19_study.json` (sha256 `92d25af7…`, pinned in committed `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`), field `E19.analysis.Stage_E_usable_assurance.practical_width` (located 6 Dec) | same |
| Deletion envelope | exact bound on how far the personal correction can move if up to b support values are deleted; theorem and proof in the docstring; 16 unit tests incl. brute-force equality (run this session: 16 passed) | `physiotrust/reference_stability.py`; `physiotrust/tests/test_reference_stability.py` |
| E28C negative | learned evidence-use policy minus history alone: −0.0004760 [−0.0019776, +0.0009288] decision loss reduction; label `value_use_gain_excluded`; outcome-aware oracle +0.0078916 | `e28c_closure/E28C_CLOSURE.md`; `release/CLAIMS.json` (E28C) |

---

## 1. Clarkson, Xu, Cucuringu & Reinert (2024): split conformal under contamination

**Citation.** Clarkson, J., Xu, W., Cucuringu, M., & Reinert, G. (2024). Split Conformal Prediction under Data
Contamination. *Proceedings of the 13th Symposium on Conformal and Probabilistic Prediction with Applications*,
PMLR 230, 5–27. **Publisher page** (https://proceedings.mlr.press/v230/clarkson24a.html) for title, authors, volume,
pages, year. Preprint arXiv:2407.07700; **Full text (part)**, v1 HTML, Section 3 (Lemma 1, Section 3.3).

**Bibliographic notes.** PMLR lists the first author as "Jason Clarkson"; arXiv lists "Jase Clarkson". A search
snippet also listed a fifth author (Yvik Swan) on a later arXiv version (v3, 2025); this was **not verified**. The
PMLR author list above is the one to cite.

| Field | Content |
|---|---|
| Result | Calibration scores come from a Huber ε-mixture (1 − ε)F₁ + εF₂; the test point is clean. Coverage of the clean test point lies within (1 − α) − ε·d_KS(Π₁, Π₂) and (1 − α) + 1/(n + 1) + ε·d_KS(Π₁, Π₂) (Lemma 1). If contaminating scores stochastically dominate clean ones, coverage is conservative (over-coverage). They propose Contamination Robust Conformal Prediction for classification |
| Assumptions | Exchangeability; clean test point; a known or bounded contamination share ε; the KS distance between clean and contaminating score laws |
| Overlap with our work | E19 calibrates on participant bags. A sensor fault in a calibration session is a contaminated calibration score. Our deletion envelope is the same idea one level down: it bounds how far a *support* estimate can move, not a calibration quantile |
| Transferable principle | Coverage loss from contaminated calibration is at most linear in ε times a distance. Large outlying scores (a stochastically larger contaminant) make intervals wider, not invalid |
| Implementation consequence | When E19 is quoted, say its acceptance margin is small (lower bound 0.8532 against a 0.85 bar). Any contamination large enough to cost more than about 0.003 of session-level coverage could have changed the label. This is a reading, not a measured sensitivity |
| Falsification test | On synthetic fixtures (not HABS outcomes), contaminate a share ε of calibration bags with scores from a known F₂, and check that realised coverage stays inside Lemma 1's band. A real-data version needs a new, separately frozen, dev-only campaign. **Not run** |

## 2. Einbinder et al. (2024): label-noise robustness of conformal prediction

**Citation.** Einbinder, B.-S., Feldman, S., Bates, S., Angelopoulos, A. N., Gendler, A., & Romano, Y. (2024). Label
Noise Robustness of Conformal Prediction. *Journal of Machine Learning Research*, 25(328), 1–66. **Publisher page**
(https://jmlr.org/papers/v25/23-1549.html) for all fields and the abstract.

| Field | Content |
|---|---|
| Result | Conformal and risk-controlling methods stay conservative for the clean label when the noise is dispersive and adds variability. In adversarial cases the guarantee can fail; for bounded-size noise they give a correction |
| Assumptions | Noise model class (dispersive vs adversarial); bounded noise size for the correction. Details beyond the abstract **not read** |
| Overlap with our work | Our targets are measured physiological summaries, so they carry measurement noise. Our coverage claims (E16, E19) are about the *measured* coordinates, not latent physiology |
| Transferable principle | If measurement noise is dispersive, coverage of the noise-free quantity would be at least as high as the reported coverage. A systematic shift is not dispersive and can break coverage |
| Implementation consequence | Keep "coverage of measured coordinates" wording. Our own record already shows the non-dispersive failure: a ×2 respiration-belt gain at calibration dropped respiration coverage to 0.655 (`physiotrust/evidence.json`, `HABS-E10-DEGRADATION`). This is the adversarial case the paper warns about |
| Falsification test | Synthetic: add zero-mean noise to targets and confirm coverage of the clean target does not fall below nominal; add a gain or offset and confirm it can. **Not run** as a new test; E10 is the existing real-data, synthetic-perturbation witness |

## 3. Huber (1964, 1981) and Hampel (1971, 1974): robust location, influence and breakdown

**Citations.**

- Huber, P. J. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical Statistics*, 35(1),
  73–101. doi:10.1214/aoms/1177703732. **Crossref.**
- Huber, P. J. (1981). *Robust Statistics*. Wiley. doi:10.1002/0471725250. **Crossref** (monograph record). Second
  edition: Huber, P. J., & Ronchetti, E. M. (2009), Wiley, doi:10.1002/9780470434697. **Crossref.**
- Hampel, F. R. (1971). A General Qualitative Definition of Robustness. *The Annals of Mathematical Statistics*,
  42(6), 1887–1896. doi:10.1214/aoms/1177693054. **Crossref.** (Source of the breakdown-point concept.)
- Hampel, F. R. (1974). The Influence Curve and its Role in Robust Estimation. *Journal of the American Statistical
  Association*, 69(346), 383–393. doi:10.1080/01621459.1974.10482962. **Crossref.**

Contents of these works were **not re-read** this session; the descriptions below are standard textbook content.

| Field | Content |
|---|---|
| Result | Huber's M-estimator minimises a loss that is quadratic near zero and linear in the tails; it is minimax under ε-contamination of a normal model. Hampel's influence function measures the effect of an infinitesimal contamination at a point; the breakdown point is the smallest contaminating share that can move an estimate arbitrarily far |
| Assumptions | Symmetric location model; infinitesimal (influence) or asymptotic (breakdown) analysis; *replacement* contamination |
| Overlap with our work | The operational M18 rules include `huber` (Huber loss plus a Gaussian prior) and `laplace` (absolute loss plus prior), next to `normal` (shrunk mean) and `zero` (`physiotrust/reference_stability.py` docstring) |
| How our envelope differs | (1) It is **finite-sample and exact**, not infinitesimal: for a budget b it gives the attained minimum and maximum of the estimate over all subsets with at least n − b values. (2) It covers **deletion only**. Deleted values are original values, so no estimate can "break down" by deletion; the envelope measures how much the surviving values can swing the estimate. (3) It needs only symmetry and monotonicity, so one proof covers all four rules |
| Transferable principle | Bounded ψ (Huber, Laplace) limits what one *replaced* value can do; an unbounded weight (`normal`: 1/(m + λ) on every value) does not. A deletion budget is a different threat from replacement and needs its own bound |
| Implementation consequence | Wording: "exact deletion envelope", never "robustness certificate" without qualification. The docstring lists what it is not: no bound on replaced or corrupted values; no identification of the bad value; blind to a coherent shift of all support values; per-coordinate exact, but an outer bound for joint row deletions in strict mode. The E29C synthetic result agrees with the principle: the shrunk median (ROBUST) resisted sparse high-amplitude artefacts (RMSE 0.377 vs 0.801 for the mean-based arm; `e29c/E29C_REPORT.md`) |
| Falsification test | Already executed for the mathematics: brute-force enumeration equals the envelope (`test_envelope_equals_brute_force`), and (corrected 6 December) a coherent shift changes the width by at most |δ|·(c(n) − c(n−b)) with a fixed prior, not zero (`test_coherent_shift_width_change_is_bounded_not_zero`, counterexample 0 → 1/18 in `dominion/math_witnesses.py`); 16/16 pass. The real-data question was answered by E30C (executed 6 December): the gate reduced spike harm but always trimming did better (`e30c/PART_M_DECISION_E30C.md`) |

## 4. Efron & Morris: empirical Bayes shrinkage and limited translation

**Citations.**

- Efron, B., & Morris, C. (1972). Limiting the Risk of Bayes and Empirical Bayes Estimators—Part II: The Empirical
  Bayes Case. *Journal of the American Statistical Association*, 67(337), 130–139.
  doi:10.1080/01621459.1972.10481215. **Crossref.**
- Efron, B., & Morris, C. (1973). Stein's Estimation Rule and its Competitors—An Empirical Bayes Approach. *JASA*,
  68(341), 117–130. doi:10.1080/01621459.1973.10481350. **Crossref.**
- Efron, B., & Morris, C. (1975). Data Analysis Using Stein's Estimator and its Generalizations. *JASA*, 70(350),
  311–319. doi:10.1080/01621459.1975.10479864. **Crossref.**

Contents **not re-read** this session; the summary is standard.

| Field | Content |
|---|---|
| Result | Shrinking many unit means toward a common value lowers total squared risk (Stein). Empirical Bayes estimates the shrinkage from the data. "Limited translation" caps how far any one unit's estimate may move from its own data, which protects outlying units |
| Assumptions | Normal units with known or estimated variance; exchangeable units; total risk (not per-unit risk) as the target |
| Overlap with our work | `normal`: θ = π + Σ(r − π)/(n + λ) shrinks a session's mean residual toward the rest-predicted prior π. With λ = 5 this is a posterior mean under a normal prior whose variance ratio is fixed |
| Honest difference | λ is **fixed at 5**, not estimated from the data. So the rule is Bayes with a fixed prior, not empirical Bayes in the Efron–Morris sense. The `huber` and `laplace` rules play the role that limited translation plays: they bound the pull of single values |
| Transferable principle | Shrinkage is safe when support is thin; the guarantee is about average risk across units, not about any one unit |
| Implementation consequence | Two wording rules. (1) "Shrinkage protects at low support" is supported only synthetically: n = 1 and n = 2 never harmful in E29C W6 (`e29c/E29C_REPORT.md`). (2) Never say shrinkage protects every person; Efron–Morris's guarantee, like our E28C non-inferiority, is an average |
| Falsification test | On a dev-only, non-C1 split, compare fixed λ = 5 with a λ estimated by marginal likelihood on training IDs, matched query keys. **Not run.** No gain is claimed |

## 5. Chow (1970) and value of information: abstention as a decision

**Citations.**

- Chow, C. K. (1970). On Optimum Recognition Error and Reject Tradeoff. *IEEE Transactions on Information Theory*,
  16(1), 41–46. doi:10.1109/TIT.1970.1054406. **Crossref.**
- Howard, R. A. (1966). Information Value Theory. *IEEE Transactions on Systems Science and Cybernetics*, 2(1),
  22–26. doi:10.1109/TSSC.1966.300074. **Crossref.**

| Field | Content |
|---|---|
| Result | Chow: with calibrated posteriors and a reject cost c, the Bayes rule rejects when the best posterior is below 1 − c; error and reject rates trade off along one curve. Howard: the value of information is the expected reduction in decision loss; it is never negative and is bounded by current risk |
| Assumptions | Calibrated posteriors; costs in common units; risk neutrality |
| Overlap with our work | Our risk r(p) = min(p, 1 − p, c) with c = 0.35 is Chow's binary rule. `final/jury/voi/VOI_MATH.md` proves 0 ≤ V(X) ≤ r(q(X)) (16 tests); this is textbook decision theory, not a new theorem |
| Connection to E28C | The closure table shows the oracle's value sits where calibration fails: in the case "T abstains, P acts", switching helps only if Pr(P right) > 0.65, but realised P accuracy there was 60.27%: P is overconfident on hard pairs. Chow's rule is only as good as the posteriors it receives (`e28c_closure/E28C_CLOSURE.md` §3) |
| Transferable principle | A learned "use physiology or not" policy can only capture E[G given I], not realised G. By Jensen, E[(E[G given I])⁺] ≤ E[G⁺]: the oracle is an upper reference, not an achievable target |
| Implementation consequence | Correct wording: the E28C exclusion applies to this frozen linear value policy; the oracle reads outcomes, so +0.0079 shows reachability within an outcome-aware action family, not power and not learnability |
| Falsification test | The E28C prediction was "a nested learned policy beats T by ≥ 0.005". It was falsified for this policy: −0.0005 [−0.0020, +0.0009]. A future test needs pre-video calibrated posteriors per case, frozen first, on a population not yet seen. **Not planned here** |

## 6. Hierarchical and group-conditional conformal prediction

**Citations.**

- Dunn, R., Wasserman, L., & Ramdas, A. (2023). Distribution-Free Prediction Sets for Two-Layer Hierarchical Models.
  *Journal of the American Statistical Association*, 118(544), 2491–2502. doi:10.1080/01621459.2022.2060112.
  **Crossref** (online 9 May 2022; print issue October 2023). Abstract from arXiv:1809.07441.
- Lee, Y., Barber, R. F., & Willett, R. Distribution-free inference with hierarchical data. arXiv:2306.06342
  (v1 June 2023; v4 August 2025). **Abstract** (arXiv page). **No journal version verified**; cite as a preprint.

| Field | Content |
|---|---|
| Result | Dunn et al.: when observations nest in groups (e.g. several per patient), ordinary exchangeability fails. They give CDF pooling (asymptotic coverage) and single or repeated subsampling (finite-sample guarantees under group exchangeability). Lee et al.: a hierarchical form of exchangeability; extensions of conformal and jackknife+; a "second-moment coverage" property for tighter control of conditional miscoverage |
| Assumptions | Groups exchangeable; observations within a group exchangeable (formal statements **not read**) |
| Overlap with our work | E16 used one query per calibration ID: the single-subsampling idea, with a finite-sample guarantee under ID exchangeability (`physiotrust/evidence.json`, `HABS-E16-SPLIT-CONFORMAL`). E19 calibrates a session-level score (the ⌈0.8 n_i⌉-th joint max-score) across exchangeable participant bags (`physiotrust/FREEZE_E19.md`). That targets the *distribution of per-session coverage*, which is closest in spirit to Lee et al.'s second-moment coverage. FREEZE_E19 Stage B already records that exact hierarchical CP equals legacy pooled on E16 cells |
| Transferable principle | Marginal coverage pooled over queries says nothing about a given session. E16 showed it: 0.912 per coordinate, about 0.52 joint per query. A session-level score buys a session-level statement at a width cost |
| Implementation consequence | Quote E19 as a session-level assurance on physiological coordinates only, with its price: width ratio 2.32 vs cross-fitted intervals. Not a conditional guarantee for any one person; not transferable to arousal ordering (`release/CLAIMS.json`, E19-PRIMARY limits) |
| Falsification test | On a population not used before, the share of sessions meeting ≥ 80% joint coverage should be ≥ 0.90 in expectation. On the exposed E19 population it was 0.908 (explanatory, 18th look). A confirmatory run is a proposal only |

---

## Summary: what the literature changes

1. **No novelty claim** for split conformal, hierarchical conformal, robust location, EB shrinkage or Chow's rule.
   Our contribution is applying them with frozen rules, matched comparators and honest negatives on HABS data.
2. **Deletion envelope:** exact and tested, but a narrower threat model than Huber/Hampel (deletion only). Say so.
3. **E19:** a session-level assurance that matches the hierarchical-conformal literature; its acceptance margin is
   small and the population is exposed.
4. **E28C:** decision theory predicts the oracle–policy gap. The negative applies to this frozen policy.

## Not verified this session

- The fifth author on later arXiv versions of Clarkson et al.
- Any journal version of Lee, Barber & Willett.
- The full texts of Huber, Hampel, Efron–Morris, Chow and Howard (bibliographic fields only).
- (Located 6 Dec, no longer missing: E19 mean width 10.0777, see the E19 table above.)
