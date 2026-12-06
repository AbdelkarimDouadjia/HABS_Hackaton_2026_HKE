# Median-regression diagnostic freeze (2026-12-06, before it runs). Exploratory, training side only

**Question.** Did PHYSIO-DYNAMICS fail because of the estimator (ridge mean regression with an intercept, under an
absolute-error endpoint) or because the pre-onset information is weak? This is one bounded diagnostic. The frozen
NO-GO stands whatever it shows.

## Data role

- The same day-1 cache (sha256 `483eafda…`), already exposed.
- **Training side only.** Inside each of the 4 outer training sets, 4 participant-disjoint inner folds are formed
  (`sm.folds(train, 4, "mdiag-inner", seed)`). The outer held folds are never scored again.
- Every number here is exploratory development evidence. A participant appears as inner validation in 3 of the 4 outer
  training sets, so the participant bootstrap pools those entries.

## Fully isolated inner fitting

For inner validation fold i of outer training set T:
- Validation records: fold i, residualised by `Population(T − i)`.
- Meta-training records: each fold j ≠ i, residualised by `Population(T − i − j)`.

Neither the meta-training residuals nor their Populations ever see fold i. Every selection (α and SEL's per-coordinate
choice) uses leave-one-fold-out over the three meta-training folds only.

## Arms (scored on validation records, identical queries)

| Arm | Role | Definition |
|---|---|---|
| Z0 | zero correction | exact M18@5 |
| S1 | static robust comparator | M18@5 + per-coordinate participant-balanced weighted **median** of meta-training residuals |
| C0 | static + chronology | conditional median (`QuantileRegressor`, q = 0.5, L1 α) on [order/54, (order/54)²] |
| **C1** | candidate 1 | C0's features + 11 session-centred pre-onset deviations |
| C1s | negative control | C1 with pre-onset rows permuted within each session (fit and validation) |
| **SEL** | candidate 2 | per coordinate, choose among {Z0, S1, C1@α for each α} by leave-one-fold-out participant-balanced MAE on meta-training. **The no-update option Z0 takes part** |

**Estimator details**
- Weights: 1 / (number of queries in the session), so each participant counts equally.
- α grid: {0.001, 0.01, 0.1}, chosen per coordinate by leave-one-fold-out.
- **Missing-feature fallback:** pre-onset deviations are divided by their training SD but **not centred**, and a
  missing value is 0. A missing measurement therefore contributes exactly nothing, and the forecast falls back to the
  intercept and chronology part (C0-like). This is asserted on the validation rows whose pre-onset features are all
  missing.
- **Level/change split:** per-coordinate MAE for every arm, and SEL's per-coordinate choices. The level coordinates are
  EEG relative power, rr_mad and resp_log_amplitude.

## Reference-integrity section (same records, at most one integrity-aware policy)

| Arm | Definition |
|---|---|
| M18@5 | exact (= Z0) |
| TRIM1 | strong simple robust reference: the M18 rule after dropping the support value farthest from the support median (E30C `_trim1`), per coordinate |
| QGATE | integrity-aware: a support clip's values for a modality are treated as missing when that modality's measured quality q is in (0, 0.8). This is independently observable signal quality, never a target |
| QRAND | negative control: the same number of support (clip, modality) entries per session removed at random |

Coverage is matched: all four are scored on identical queries, and the count of altered support entries is reported.

## Decision rules

**Pre-onset direction**
- **estimator_explains_failure:** C1 against Z0 ≥ +1.0% with a 95% lower bound > 0, **and** C1 − C0 ≥ 0.5 points,
  **and** C1 − C1s ≥ 0.5 points. The direction is then open, but only for a fresh confirmation, not today.
- **static_correction_only:** S1 or C0 ≥ +1.0% with a lower bound > 0, but C1 − C0 < 0.5 points.
- **closed:** otherwise. The pre-onset direction is then closed for today's submission.
- SEL is read with the same thresholds against Z0.

**Integrity**
- QGATE must beat QRAND and must not be worse than M18 by more than 0.5% on clean validation records.
- If it alters fewer than 2% of support entries, the verdict is "insufficient natural integrity variation".

**Uncertainty.** Participant-cluster bootstrap, 2,000 draws, seed 20261206.
