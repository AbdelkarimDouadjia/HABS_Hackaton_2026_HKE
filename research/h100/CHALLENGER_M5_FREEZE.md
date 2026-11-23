# Pre-registered H100 challenger: rest + level empirical Bayes (M5)

Frozen 2026-11-23 before any mounted outcome for M5/M6 exists. Base: public main `030f468` (the Nov 23 H100 study).
The method was designed on C2 Day 2 (branch `research/claude-noeye-rest-eb-20261123`, no-eye C2 +2.33% over level EB,
+3.02% over rest + adaptive). This run tests it on the full mounted non-C1 population with unchanged folds and seed.

## Arms added (everything else unchanged)

- **M5** = rest offset (existing M2 respiration-amplitude ridge) + level-coordinate EB posterior of the rest-adjusted
  early residuals, `sum(r - rest) / (n + kappa_rest)`. Changes keep M3's adaptive correction, which equals M1's on
  change coordinates (asserted).
- **M6** = level-coordinate EB without rest (`kappa` from unadjusted residuals), adaptive changes. This is the C2
  incumbent analogue.
- `kappa` = within/between variance ratio per level coordinate, estimated only from inner-fold training sessions'
  exposed, training-stimulus support residuals with order <= 5 (possibly fewer than five), in outer-fold scale. Not identifiable → no level correction (rest only for M5).
  The rest-adjusted kappa uses the outer training-fold rest model. That is training-only, and the in-sample prior was
  shown immaterial on C2.

## Decision (pre_video / held_id / strict / budget 5, the existing primary grid)

**Primary challenger contrast M3 → M5.** Promote M5 to development champion only if all hold:
1. Relative gain >= 2% of M3's MAE.
2. Recorded-ID 95% interval and crossed ID x clip interval lower bounds > 0.
3. Minimum leave-one-ID-out gain > 0.
4. More IDs improved than worsened.
5. Held-clip and held-theme M3 → M5 relative gains >= -1%.
6. The same direction on the no-eye endpoint (pupil excluded) and in the available-coordinate population.
7. **Out-of-design replication:** in `pre_video / all_days_held_id / strict / budget 5`, stratum
   `excluding_design_cohort` (C3 + C4 + C5; 83 IDs on the Nov 23 grid), M3 → M5 gain > 0 **and** recorded-ID 95% lower
   bound > 0. The method was designed on C2. On the Day 2 primary grid, non-C2 is only C3 (10 IDs), which is reported
   but not gating.

Reported, not gating: M1 → M6, M6 → M5, M1 → M5, cohort strata (C3/C4/C5 are the cohorts the method was *not*
designed on, so they are the cleanest replication), all-days, support budgets 0–10, levels/changes, no-eye cohorts.
SAGE (M4) and all existing arms are unchanged and must reproduce the Nov 23 values (same query hashes).

One HABS dispatch only, after the owner approves the exact main update. No reruns driven by outcomes.

Amendment before dispatch (after independent pre-dispatch review, no M5 outcome yet on the mount): gate 7 added;
EB-identification and strict-population tests added. kappa_rest also applies to query sessions without rest (rest
offset 0). M6 -> M5 differs only on respiration level; M3 -> M5 only on level coordinates. Nov 23 M0–M4 values must
reproduce within 1e-12 with identical query key hashes (CPU/CUDA device choice may differ by geometry).
