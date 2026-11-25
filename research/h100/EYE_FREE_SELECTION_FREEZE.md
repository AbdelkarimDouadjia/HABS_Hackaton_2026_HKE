# Pre-registered candidate M18: eye-free penalty selection for the M13 pipeline

Frozen 2026-11-24, before any run of M18. Base: public main `3dd3c23`. M0–M17 unchanged.

## Why

The eye-dependence audit (`3dd3c23` plus the cross-visit receipt) found that M10–M17 choose per-coordinate penalties
on training rows complete on **all 12** outcomes, pupil included (`median_baseline.py:71`). That holds in every
design. So even in the available-coordinate design, the non-eye predictions depend on which rows have pupil data.
Organizer guidance excludes eye data.

## Candidate

**M18** is M13, except that the penalty for each **non-eye** coordinate is selected on training rows complete on the
10 non-eye coordinates. The selection procedure is otherwise unchanged: same grid, folds, criterion and iterations.

- Pupil coordinates keep the penalties M13 selected. They never enter a non-eye fit, and they are not scored in no-eye
  results.
- Rest models and EB rules are re-fitted with the M18 baseline exactly as M13's are (`train_m13_calibrators`).

**Invariant:** if the selected non-eye penalties equal M13's, M18 equals M13 on every non-eye coordinate. Each
coordinate is fitted independently, so this must hold exactly. In that case the code reuses M13's errors and records
it.

## Where M18 is eye-free

| Design | Eye dependence of M18's non-eye predictions |
|---|---|
| `held_id/available` | none: rows, queries and selection are all eye-free |
| strict designs | penalty selection only; training and query rows still require all 12 outcomes, by the population definition |

## Evaluation (local C2 mounted data now; H100 only with separate approval)

- **Primary:** `held_id/available`, no-eye, budget 5. Contrast M13 → M18, with ID CI and IDs improved/worsened.
- **Also reported:** the number of folds whose non-eye penalties changed, and the strict cells.
- **Interpretation (fixed now).** M18 is a validity correction, not a performance claim:
  - |M13 → M18| < 0.5% with the CI including 0 means eye-free selection costs or gains nothing measurable.
  - A CI excluding 0 is reported as a difference caused by eye-dependent row selection.
- **No advancement rule.** M18 cannot replace M7 or change M13's status.

**Exposure:** local C2 is exposed development data.
