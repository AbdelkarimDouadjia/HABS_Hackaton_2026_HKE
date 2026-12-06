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

## Addendum (19:15): attempt 2 completed, result `no_decision_gain`
- A second execution was launched at 18:45 from this worktree by a session other than the one that wrote this
  record: `run_attempt2.py` imports the frozen `decision_study.py` unchanged (sha256 `08b55f99…`, equal to commit
  4e6a1e6; freeze `64d5903c…` also unchanged) and only lowers the worker pool from 4 to 2. Folds are seeded and
  independent, so the pool size cannot change any number. It finished at 19:08 (`decision_study_attempt2.log`).
  Output `NEXUS_DECISION_RESULTS.json` (sha256 `db0b4d7b…`), aggregates only, 100 participants, exposed development.
- The frozen rule gives **no_decision_gain**. See `PHYSIO_DYNAMICS_DOSSIER.md` §16 for the numbers. The heading of
  this file describes attempt 1 only.
