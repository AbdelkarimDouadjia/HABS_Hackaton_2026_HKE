# NEXUS decision-value study: freeze (2026-12-06, before any outcome)

**Question.** Do calibrated physiological forecasts support more correct research decisions, and less review, than
the strongest simple references at the same decision risk? One frozen run. Exploratory development evidence.

## Data role
- The local Day-1 cache already used by PHYSIO-DYNAMICS (sha256 `483eafda…`; 100 non-C1 participants, cohorts 2
  and 4). It is exposed: no untouched population remains, so every result is **exposed development evidence**.
- Outer folds: `sm.folds(frame, 4, "session-outer", seed)`, each participant held once. Inside each outer training
  set, the E16/E19 split `sm.folds(train, 3, "e16-split", seed)`: FIT (2/3) fits the population, the scale
  function and the shapes; CAL (1/3) chooses every multiplier. HELD is scored once. Nothing from HELD is used to
  choose anything.
- Budget 5 (M18's point prediction from the session's first 5 calibration slots). Queries: the engine's validated
  query set (later clips, first exposures).

## The research decision
For each held query clip and each of the 10 coordinates: **will this session's response lie above or below the
population expectation for that clip?** In residual units the population expectation is 0. The truth is the sign of
the measured residual y. The forecast is M18's personalised shift p. A policy with half-width h either
**supports a direction** (when |p| > h, deciding sign(p)) or **sends the coordinate to review**. Only finite y and p
count. Ties (y = 0) count as incorrect.

- **Incorrect supported decision rate (risk)** = wrong supported decisions / supported decisions.
- **Supported-decision availability (action rate)** = supported decisions / eligible coordinates.
- **Review burden** = 1 − action rate (abstention).
- All rates are participant-balanced: per-participant counts are divided by that participant's eligible count, then
  averaged. Risk is the ratio of the balanced wrong rate to the balanced action rate.
- Mean half-width of supported and unsupported entries (normalised units) is reported.

## Policies (identical queries, targets, masks, scaling and budget; h = m × shape)
| Policy | Shape per coordinate j |
|---|---|
| REVIEW | always review (no action) |
| POINT | h = 0 (act on every point forecast) |
| GLOBAL | 1 (one global calibrated multiplier) |
| EQ_COORD | τ_j, the FIT ID-mean absolute error at budget 5 (equal-coordinate intervals) |
| EQ_MOD | the mean of τ_j within the modality (equal-modality intervals) |
| E19 | σ_j × c_j, the E16/E19 personal scale times the FIT coordinate normaliser (the E19 joint construction shape) |
| NEXUS (proposed) | σ_j, the session's personal scale, with **one multiplier per modality**, each chosen on CAL |
| NEXUS_SHUF (negative control) | NEXUS with the σ vectors permuted among sessions within CAL and within HELD (seed 20261206) |

## Matched comparisons (multipliers chosen on CAL only)
- **Matched risk (primary):** target risk R* = 0.10. For each policy, the smallest m on the grid
  `m = 0` and `geomspace(1e-3, 50, 600)` whose CAL risk ≤ R* (NEXUS: per modality, on that modality's coordinates).
- **Matched action rate:** target A* = 0.30. The largest m with CAL action rate ≥ A* (NEXUS: per modality).
- The **strongest simple reference** is the one of GLOBAL, EQ_COORD and EQ_MOD with the highest CAL action rate at
  matched risk (chosen on CAL, never on HELD).

## Decision rule (HELD, participant bootstrap, 2,000 draws, seed 20261206)
- **nexus_decision_gain:** at matched risk, NEXUS review burden ≤ 0.80 × the reference's (at least 20% lower), the
  95% CI of the burden difference excludes 0, NEXUS HELD risk ≤ R* + 0.02, and NEXUS beats NEXUS_SHUF on action rate
  with a CI excluding 0.
- **no_decision_gain:** otherwise. Every comparison is still reported, including E19 and the matched-action risks.
- Nothing is claimed about real acquisition or review savings: review burden is a retrospective proxy.
