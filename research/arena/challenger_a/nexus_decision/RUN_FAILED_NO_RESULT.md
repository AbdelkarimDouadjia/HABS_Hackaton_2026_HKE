# NEXUS decision-value study: execution failed, no result (2026-12-06)

- Frozen protocol `FREEZE_NEXUS_DECISION.md` and code `decision_study.py` were committed before the run
  (commit 4e6a1e6). Launched 16:50 Paris; four spawn workers, one per outer fold.
- At 18:36 the pool raised `MemoryError` inside `drecs` → `DayPopulation.residualize` → median-baseline IRLS
  (`numpy.linalg.solve`). The failure came before any HELD fold was scored and before
  `NEXUS_DECISION_RESULTS.json` was written. Full traceback: `decision_study.log`.
- At the time the machine had about 2.2 GB of 23.9 GB RAM free, with other processes (not part of this study)
  using memory, and a concurrent test-suite fit and preview server.
- **No outcome was observed**, so nothing was selected or tuned on it. The study is **not executed** rather than
  negative or positive. It was not rerun: before the 20:00 research cutoff a rerun with the identical frozen code
  could not be expected to finish safely. The protocol may be run later, unchanged, as post-cutoff work.
- Consequence for claims: no statement about decision risk, action rate or review burden is made. The question
  "does calibrated uncertainty reduce review at matched decision risk?" stays open, and the product says so.
