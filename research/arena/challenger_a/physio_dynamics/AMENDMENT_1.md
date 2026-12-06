# PHYSIO-DYNAMICS Amendment 1 (2026-12-06): pre-outcome, from the independent pre-run audit

Written **before the single run**. Nothing in the evaluation has been computed. The only data read since the freeze
was the availability of the pre-onset **predictors** (never a target).

1. **Feature set.** `pre_eda_late_change` is never computable in a 6-s window (availability 0.000, because its
   late segment needs more than 5 s). It is dropped, so A2/A3/N1/N2 use **11** pre-onset features, not 12.
   - Availability of the others: EEG 0.95, ECG 0.905, EDA rise and level 0.803, respiration 0.973.
   - The (participant, marker) join covers 100% of clip rows. `load()` now asserts ≥ 90% row coverage.
2. **Missing values.** A missing pre-onset deviation is set to 0 ("no deviation from the session's support centre")
   *before* standardisation, as §3 intended.
3. **N2 lag.** The lag-1 control now uses exactly the clip with order − 1, otherwise missing. The held-fold missing
   share is reported.
4. **Auxiliary A.** POP against M18@3 is added, as §5(A) states.
5. **Robustness of the single run.**
   - `RUN_STARTED.json` is written first, and the runner refuses a second start.
   - Non-finite numbers are written as null instead of crashing.
   - Hashes now cover `session_models.py`, `robust_rest_eb.py`, `calibration.py` and `protocol.json`.
6. **Disclosures.**
   - Inner α selection has a small training-only leak: the records an inner split trains on were residualised by
     Population models that included the inner fold being tested. Held outer folds are unaffected.
   - A3 and N1 (one fixed random shuffle) are descriptive. Only A2 carries the decision label.
   - Rest priors exist for the 32 cohort-4 sessions only. Whether their rest blocks precede the videos was not
     re-verified here; this affects all arms equally.
