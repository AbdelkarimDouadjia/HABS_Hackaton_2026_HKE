# PHYSIO-DYNAMICS post-run acceptance (2026-12-06)

The independent `habs-evidence-auditor` read the dossier, the JSON outputs, the freeze, both amendments, the runner,
the diagnostic and `predictor.py`. It worked read-only, without re-running anything.

**Verdict.** No BLOCKER.
- Every table value, CI and label matches `DYNAMICS_RESULTS.json` and `SLOPE_DIAG.json`.
- `dev_gain_excluded` follows Freeze §4: the upper bound is −4.16%, below the 1% margin.
- Amendment 2 is labelled post hoc and its code removes the intercept.
- The intercept explanation is supported:
  - A1 −5.44% → D1 0.00%;
  - A2 −5.26% → D2 +0.20%;
  - EDA MAE 2.285 → 2.051.
- No participant codes or credentials were found in committed files.

**Findings and their resolution**

| Rank | Finding | Resolution |
|---|---|---|
| MAJOR | `clean_0_1_relative` is region-0 **theta** (4–8 Hz), not alpha | Corrected in the dossier and `predictor.py` |
| MAJOR | "Signal is real and specific to the trial" overstated a post-hoc, single-use diagnostic | Reworded as post hoc, unconfirmed, with no shuffle control and no per-coordinate CI |
| MINOR | Per-coordinate percentages and sign convention | Corrected to +1.6% and +2.1% (improvement) |
| MINOR | "Within 0.15%" | Corrected to 0.16 points |
| MINOR | "About −6%" inner-CV gain | Exact ranges given |
| MINOR | Diagnostic runtime | 186 s from the JSON |
| MINOR | Source of availability figures | Pointed to `AMENDMENT_1.md` and the fold-level JSON |
| MINOR | α re-selected with the slope model | Disclosed |

**Test evidence.** `test_predictor` and `test_joint_eb`: 10 tests OK (`tests.log`).
