# How far should a system adapt to one person's physiology? A concrete design recommendation (§25)

Claude (challenger A), 6 December 2026. **Proposal only.** Nothing here has been run.

The public HABS context and how it was verified are in `../final/omega/HABS_ALIGNMENT.md`. This file relies only on
items marked verified there.

- **No endorsement** by HABS, a mentor, Microsoft, Publicis or Razorfish is claimed or implied.
- **No private organiser objective is inferred.**
- **Nothing here validates** any proprietary attention, memorisation, engagement or purchase-intent metric.

## 1. The question

> When a system can adapt its physiological predictions to one person, but the person's measurements may be
> unreliable and their biological meaning is uncertain, how much adaptation should it allow, and how much useful
> personalization survives that restriction?

**Why this fits the public context** (our interpretation):

- **The Gerster et al. preprint.** It reports that stimulus identity, not emotion, drives EEG classification on FACED.
  So predictions must be credited only beyond strong stimulus and history references, with person, video and theme
  kept apart.
- **The public Microsoft collaboration announcement** speaks of human-aware AI. Adapting to individuals is central to
  that, and adapting without a stated limit is hard to audit.

## 2. What we already know

| Fact | Class | Source |
|---|---|---|
| Session-aware calibration lowers forecasting error by 17.32% against the population model (109 IDs) | measured; exposed | `physiotrust/evidence.json` `PRED-AVAIL-BUDGET` |
| The gain differs by modality: EEG 10.00%, EDA 0.38% | measured; descriptive | `MODALITY_HETEROGENEITY.json` |
| Under synthetic perturbations of real sessions, plain fixed shrinkage had the lowest max regret of seven arms | measured; descriptive, post hoc, no interval | `../dominion/E30C_REGRET_ANALYSIS.json` |
| A per-coordinate correction budget r gives a tight bound on extra loss against the reference, for every outcome and every observed mask | mathematical | `LEVIATHAN_MATHEMATICS.md` T1, T2, T6 |
| The budget does not protect against a wrong reference (anchor) | mathematical | T5 |

## 3. Recommended design

1. **Freeze the anchor first.**
   - Fit the population model and the rest prior on people who are never scored.
   - Record their hash.
   - Any refit is a new anchor and needs a new guarantee (T5).
2. **Declare the scoring contract before any outcome.**
   - Contract A (prediction time): fixed coordinates and weights.
   - Also declare per-modality radii r_m, so the bound holds under contract B (retrospective masks).
   - Never choose radii from which targets turn out to be observed (T6).
3. **Arms.** The four arms that carry the question, all fitted with the same engine and the same training data:
   - POP (no adaptation);
   - PERSONAL (full adaptation);
   - CLIP_T (one global budgeted rule);
   - PPC_T (budgeted, modality-wise partial pooling).

   These are a **subset** of the nine arms frozen in E32A (`e32a/E32A_DESIGN.md` §3).
   - Regret must still be measured against E32A's reference set A0 = {POP, PERSONAL, FIXED_SHRINK, TRIM1}.
     Otherwise the Δ in step 7 is not the E32A estimand.
   - **Differences from steps 1–2 as frozen.** E32A refits the population anchor in each outer fold (cross-fitting)
     rather than freezing one anchor on never-scored people. It also uses one global radius r taken from CLIP_T,
     not per-modality radii.
   - A study that adopts steps 1–2 is a declared successor of E32A, not E32A itself.
4. **Robustness family.**
   - Score clean held sessions plus signed perturbations, keeping +δ and −δ separate (T8).
   - Where possible, use real recording disturbances (re-seated electrodes, gain changes) alongside synthetic ones.
5. **Acquisition against correction.**
   - Repeat with the earliest k = 1…5 support clips, in chronological order.
   - This separates "measure more" from "trust the correction more".
6. **People.**
   - Use participants that no analysis has touched.
   - The historical C1 reserve stays protected and cannot be reused.
   - Without new people, any run is a frozen-protocol test on an exposed population, not validation.
7. **Primary endpoint.**
   - Δ = MaxRegret(CLIP_T) − MaxRegret(PPC_T), with an **absolute** practical margin of 0.005.
   - Clean safeguard: the upper 95% bound of CLEAN(PPC_T) − CLEAN(PERSONAL) must be ≤ 0.005.
8. **Uncertainty.**
   - Participant bootstrap.
   - Bootstrap-free T7 bounds.
   - A "near a kink" flag when the arg-max condition is close to its runner-up (Fang and Santos 2019).
9. **Report the price.**
   - Per fold: the radius r, the effective parameter count, and whether the arm collapsed to the global rule.
   - **Retained gain** = clean gain of the budgeted arm ÷ clean gain of PERSONAL.

## 4. What would change our mind

| Outcome | Reading |
|---|---|
| PPC_T collapses to CLIP_T in most folds | Modality-wise adaptation adds nothing beyond one global budget; keep the simple rule |
| CLIP_T is better (upper bound of Δ < 0) | Partial pooling costs more than it returns |
| Δ > 0 but below 0.005 | A real but practically negligible gain |
| The clean safeguard fails | The budget buys robustness by giving up too much clean accuracy |

**The synthetic study does not settle any of these.**

- PPC_T beat CLIP_T in all 8 synthetic replicates.
- The gain exceeded the 0.005 margin only under the declared heterogeneous truth.

## 5. Cost

- **Compute.** CPU only: the E32A engine is a small linear and grid problem.
  - About 39–140 s per synthetic replicate: one fit on 80 sessions, plus data generation and scoring on 200 test
    sessions (`e32a/SYNTHETIC_OC.json`).
  - No GPU is justified.
- **What it would need first:**
  - a mounted runner and a strict scorer;
  - an independent acceptance;
  - owner approval;
  - a reissued key;
  - written organiser permission (`e32a/E32A_DESIGN.md` §9).
