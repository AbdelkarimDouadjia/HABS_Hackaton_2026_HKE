# E32A: modality-wise partial pooling inside a correction budget (design frozen 6 December 2026; NOT run)

Claude (challenger A). **Status:**

- The design and the fitting engine are frozen (`E32A_FREEZE.json` pins this file, the engine and its tests).
- **No mounted runner and no strict scorer exist yet.**
- Nothing has been dispatched, and no E32A outcome exists.
- No real outcome was used to choose anything below. The choices rest on mathematics (LEVIATHAN T1–T8) and on
  synthetic operating characteristics (`SYNTHETIC_OC.json`).

## 1. Question (one principal estimand)

Under a signed intervention family, consider two arms:

- **PPC_T:** budgeted, modality-wise partially pooled personal correction;
- **CLIP_T:** the best budgeted global correction.

At a matched clean-cost constraint, does PPC_T reduce worst-condition regret relative to CLIP_T?

**Estimand:**

  Δ = MaxRegret_S(CLIP_T) − MaxRegret_S(PPC_T)

where MaxRegret_S(a) = max over e ∈ SIGNED of [R_e(a) − min over b ∈ A0 of R_e(b)].

- R_e is the participant-balanced equal-modality normalised MAE on held sessions, pooled over the outer folds.
- A0 = (POP, PERSONAL, FIXED_SHRINK, TRIM1), as in E31C.

## 2. Setting, and what it can and cannot show

- **Setting:** identical to E19/E31C. Day-2 held sessions, K = 5 support clips, the eye-free M18 population, four
  outer participant folds, and the same normalisation and query keys.
- **Exposed population.** E30C's descriptive modality heterogeneity (`../MODALITY_HETEROGENEITY.json`) motivated the
  question. An E32A run on that population is a frozen-protocol test on an **exposed** population, not independent
  validation.
- **Excluded:** C1 reserve IDs, masked organiser targets and eye streams. No raw export.

## 3. Arms

**New arms (two, within the LEVIATHAN limit):**

| Arm | Definition | Parameters |
|---|---|---|
| **PPC_T (candidate)** | θ_j = POP_j + clip(λ_{m(j)} · (PERSONAL_j − POP_j), ±r). r and λ_g come from CLIP_T; λ_m by coordinate descent on a 0.01 grid, minimising signed max regret + τ Σ|λ_m − λ_g| under the clean cap. | 2–6 effective |
| PP_T (secondary) | As PPC_T without the budget. An exact LP, so it is certified optimal. | 1–5 effective |

**Comparators (all fitted with the same engine, the same training data and the same clean cap):**

| Arm | Definition | Parameters |
|---|---|---|
| CLIP_T (**primary comparator**) | θ_j = POP_j + clip(λ_g D_j, ±r), with (λ_g, r) on a grid of 0.01 × {0.25, 0.5, 1, 2, ∞} | 2 |
| SHRINK_T | λ_m = λ_g, exact LP (E31C's strongest simple reference) | 1 |
| MOD_T | free λ_m, exact LP | 4 |
| POP, PERSONAL, FIXED_SHRINK, TRIM1 | fixed (A0) | 0 |

**Fitting rules:**

- **Pooling strength τ** is chosen from {0.005, 0.01, 0.02, 0.05, ∞} by inner two-fold cross-fitting over **training**
  sessions only. Ties go to the larger τ. τ = ∞ is exactly CLIP_T for PPC_T, and exactly SHRINK_T for PP_T, so
  collapse to the global rule is a possible, reported outcome.
- **Clean cap:** training R_CLEAN ≤ R_CLEAN(PERSONAL) + 0.0025, as in E31C.
- **Training objective:** the signed family, plus a tie-break of 1e-6 × clean risk.
- **No held data** enters any fit (`fit_fold(ts, seed)` receives training sessions only; tested).

## 4. Condition family

SIGNED = CLEAN, SLOT_SPIKE_POS, SLOT_SPIKE_NEG, SHIFT_POS, SHIFT_NEG, SCALE3.

- The two directions are kept separate (LEVIATHAN T8). E31C's pooled ± estimand is unchanged and is not compared with
  this one.
- COORD_SPIKE stays descriptive.

## 5. Inference and decision rule

**Inference:**

- Participant bootstrap: 2,000 draws, seed 20261231.
- Report the 95% percentile interval of Δ.
- Also report three quantities that do not depend on the bootstrap:
  - the T7 bounds [min_e, max_e] of R_e(CLIP_T) − R_e(PPC_T);
  - the arg-max condition of each arm's regret;
  - the gap to its runner-up.
- If the gap is smaller than its bootstrap SD, the interval is flagged as near a kink (Fang and Santos 2019) and the
  T7 bounds are the reported uncertainty.

**Decision ladder** (applied in order; the first match wins):

1. `collapsed_to_clip`: PPC_T chose τ = ∞ in at least 3 of the 4 folds. Δ is then about 0 by construction.
2. `budgeted_pooling_reduces_max_regret`: lower 95% bound of Δ > 0, **and** Δ ≥ **0.005 (absolute)**, **and** the
   upper 95% bound of CLEAN(PPC_T) − CLEAN(PERSONAL) ≤ 0.005.
3. `gain_below_practical_margin`: lower bound > 0 and clean safeguard met, but Δ < 0.005.
4. `gain_without_clean_safeguard`: lower bound > 0, clean safeguard not met.
5. `clipped_global_better`: upper 95% bound of Δ < 0.
6. `inconclusive`: otherwise.

**The margin is absolute on purpose.** E31C's relative 20% margin stops being a margin when MaxRegret(SHRINK_T) ≤ 0
(acceptance C5, LEVIATHAN §6). Regret against A0 can be negative for tuned arms, so a relative margin is never used
here.

## 6. Secondary and descriptive reports (no decision attached)

- SHRINK_T − PPC_T; PP_T versus MOD_T (the value of pooling without a budget); PERSONAL − CLIP_T.
- Per fold:
  - τ, λ_m, r;
  - effective parameter count;
  - whether the arm collapsed to the global rule;
  - the training max regret of every arm.
- **Missingness:** contract B, retrospective (LEVIATHAN T6). Report the uniform radius r per fold as the guaranteed
  bound on excess loss against the population reference, for every observed mask.
- **Acquisition versus correction budget (LEVIATHAN §20):**
  - Refit CLIP_T and PPC_T using only the earliest k ∈ {1, …, 5} physical support slots, in chronological slot order.
  - Report clean MAE and signed max regret per k.
  - This is descriptive, and not yet implemented in a runner.

## 7. Synthetic operating characteristics (evidence class: synthetic; says nothing about physiology)

**Setup** (`synthetic_oc.py` → `SYNTHETIC_OC.json`): 80 training sessions and 200 fresh test sessions, 4 replicates per
truth. Signed max regret was scored on the test sessions.

| Truth | CLIP_T − PPC_T (4 replicates) | Best arm on test | PPC_T clean − PERSONAL clean |
|---|---|---|---|
| homogeneous personal signal (0.5 in every modality) | +0.0002 to +0.0004 | PPC_T in all 4 | −0.0008 to +0.0027 |
| heterogeneous (EEG 1.0, ECG 0.5, EDA 0.0, respiration 0.3) | +0.010 to +0.023 | MOD_T in all 4 (PPC_T second or third) | −0.018 to −0.003 |

**Reading:**

- Without a budget, partial pooling (PP_T) and modality shrinkage (MOD_T) lose badly under homogeneous truth. Their
  max regret is 0.07–0.11, against 0.037–0.041 for the budgeted arms, because SCALE3 and the shifts inflate unbounded
  corrections.
- The budgeted global rule (CLIP_T) loses under heterogeneous truth (0.021–0.028).
- PPC_T is the only arm close to the best under both truths.
- Under homogeneous truth its gain over CLIP_T is below the absolute margin, so the ladder would **not** call it a
  practical gain.
- Synthetic truths were declared by us. A real run can fail in either direction.

**Design changes made on synthetic evidence only, before this freeze:**

1. A fixed pooling price τ = 0.005 over-fitted homogeneous truth, giving 3–4 effective parameters. It was replaced by
   inner cross-fitting that includes τ = ∞.
2. The original candidate (PP_T against SHRINK_T) was demoted to secondary once the synthetic study showed CLIP_T to
   be a much stronger comparator. The candidate became PPC_T against CLIP_T.

## 8. Engine facts (tested in `test_e32a.py`, 12 tests)

- The SHRINK_T LP is at least as good as the λ grid, and it satisfies the clean cap.
- Nesting holds in training: MOD_T ≤ PP_T ≤ SHRINK_T, up to the penalty.
- A large τ collapses PP_T to SHRINK_T. τ = ∞ makes PPC_T identical to CLIP_T, and a finite τ is never worse in
  training.
- PPC_T corrections respect the radius in every condition.
- MOD_T recovers the heterogeneous order (λ_EEG > λ_EDA + 0.2).
- Fits are deterministic, and fewer than four training sessions fails closed.
- Runtime on 80 synthetic sessions: 40–140 s per fold, including inner cross-fitting. **Risk:** together with the
  E31C-style analysis, a mounted run could approach the 1,500 s analysis budget. That must be measured before any
  dispatch.

## 9. Before any run (not done)

1. Write a mounted runner and a strict fail-closed scorer that mirror E31C, with exact key sets from the start.
2. Get an independent read-only acceptance of the runner, the scorer and this design.
3. Owner approval of the exact revision.
4. The team key has been revoked and reissued.
5. Written organiser permission for post-deadline runs.
6. One dispatch owner and an empty queue.
7. `process.py` on `main` restored to blob `99297dc0…` afterwards.

None of these is done. E32A is a frozen proposal.
