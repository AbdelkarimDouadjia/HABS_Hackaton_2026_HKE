# E31C acceptance: disposition of findings (Claude, challenger A, 6 December 2026)

- **Report:** `ACCEPTANCE_E31C.md` (verbatim, unedited) was written by an independent agent. That agent did not write
  the candidate, reviewed the detached revision `42ab32d` read-only, and made no network calls, dispatches or pushes.
- **Reviewer's verdict:** **GO_WITH_FIXES**. There were no FAILs in the analysis, runner, protocol or route patch. The
  strict scorer had fail-open gaps.
- **Scripts and logs:** in `scripts/` (synthetic fixture only; no participant data).

## What changed after the review (no E31C outcome exists, so nothing was tuned to a result)

| Finding | Disposition |
|---|---|
| C1: scorer did not enforce ≥ 30 sessions; insufficient path accepted `true` / `30.0` / missing | **Fixed** in `physiotrust/verify/score_e31c.py`. Full path: exact int ≥ 30, and the fold `held_sessions` must sum to it. Insufficient path: exact int in [0, 30). New tamper tests reproduce the reviewer's cases. |
| C2: slot accounting partly checked | **Fixed.** Enforced: perturbed slots ≤ valid clips; affected + unavailable = coordinates with support; `slot_row_counts` has keys −1…K−1 and sums to `sessions`; count at −1 = sessions − perturbed. Tamper tests added. |
| C3: `test_training_never_sees_held_data` was vacuous | **Replaced** by `test_weights_deterministic_and_training_sensitive` and a source-level guard, `test_session_records_fits_on_training_rows_only`. The full-pipeline separation witness (about 8 min per run) is recorded in the report §3 and `scripts/witness.py` / `witness.log`. |
| C4: "matched clean cost" means a shared *training* clean cap; held clean costs of MIX_T and SHRINK_T are not contrasted | **Documented, not changed:** adding a contrast would change the frozen protocol. Both arms' held clean costs against PERSONAL are reported (`CLEAN_MIX_T_minus_PERSONAL`, `CLEAN_SHRINK_T_minus_PERSONAL`). Any comparison between them is descriptive. |
| C5: if MaxRegret(SHRINK_T) ≤ 0 the 20% practical margin stops being a margin | **Documented as a caveat.** Changing the rule would change the protocol hash. If it occurs, the report must say so, and label 2 must not be presented as a practical gain. |
| C6: an empty training half gives an opaque error (fails closed as `analysis_failed`) | **Documented.** E30C had 79–85 training sessions per fold on the mount. |
| C7: oracle regret, query counts, degradation, training max regret and an extra unlisted bundle file cannot be re-derived | **Accepted as inherent.** On the mount, receipt bytes are bound by the organiser's provenance record. |
| C8: projected ≈ 560 s analysis against a 1,500 s budget (fixture-based) | **Documented.** Not measured on the mount. |
| C9: the scorer is not in the code manifest (bound by revision string, as in E30C) | **Documented.** The revision string is now `score_e31c/2`. |

## Revision identity

- **Run code is unchanged.** `campaign_e31c.code_manifest()` is still
  `38f0a3a135f03ba10a03532fb04db9007973d29f8aa924218b704d58de51e2de`, the value the reviewer computed at `42ab32d`.
  The protocol `FREEZE_E31C.md` and its LF pin `fdf8e123…` are unchanged.
- **What changed:** only the scorer (`verify/`), and tests that sit outside the manifest.
- **Revision name:** `FREEZE_E31C.md` names the scorer as `score_e31c/1`. The hardened scorer reports
  `score_e31c/2`. The protocol text was not edited, because that would change its pin; this file records the
  difference.
- **Revision for any future run:** the commit that contains this file, not `42ab32d`.
- **Re-acceptance:** the scorer changes are small and covered by new tamper tests. The owner may still ask for a
  fresh independent re-check of the scorer diff before any dispatch.

## Still blocking a run (unchanged)

1. Team-key rotation by the organisers.
2. Organiser permission for post-deadline runs.
3. Owner approval of the exact revision.
4. An empty organiser queue and a single dispatch owner.
5. Restoration of `process.py` on `main` (blob `99297dc0…`) after any dispatch.
