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
| C7: oracle regret, query counts, degradation, training max regret and an extra unlisted bundle file cannot be re-derived | **Accepted as inherent** under `/2`. **Partly corrected under `/3` (LEVIATHAN):** degradation and worst modality are now re-derived; oracle regret must be ≥ max regret; query counts must be ≥ sessions; training numbers must be finite and nested. The rest stays bound by the organiser's provenance record. |
| C8: projected ≈ 560 s analysis against a 1,500 s budget (fixture-based) | **Documented.** Not measured on the mount. |
| C9: the scorer is not in the code manifest (bound by revision string, as in E30C) | **Documented.** The revision string is `score_e31c/3`. The scorer now also reports its own LF SHA-256 (`scorer_file_lf_sha256`), so a receipt names the exact scorer bytes. |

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

## LEVIATHAN §4 second hardening: `score_e31c/3` (6 December 2026, before any E31C outcome)

- **Why.** A witness suite (`../../leviathan/scorer_witnesses.py`) built 16 internally consistent but impossible
  receipts. `score_e31c/2` accepted all 16 (`SCORER_WITNESSES_BEFORE.json`).
- **What `/3` enforces** (`physiotrust/verify/score_e31c.py`; 14 new tamper cases in
  `physiotrust/tests/test_campaign_e31c.py`):
  - **Folds.** Exactly folds 0–3. In each fold:
    - training sessions are an integer ≥ 2;
    - the training cap and the SHRINK_T, MIX_T and CLEAN_FIT training max regrets are finite;
    - MIX_T ≤ SHRINK_T + 1e-5 (MIX_T's feasible set contains SHRINK_T's);
    - held sessions are each ≥ 1 and sum to the total.
  - **Slot bounds.**
    - valid clips ≤ K · perturbed;
    - perturbed ≤ affected ≤ J · perturbed;
    - unavailable ≤ (J − 1) · perturbed;
    - perturbed ≤ supported ≤ J · perturbed (J = 10 coordinates).
  - **Counts.** Query count ≥ session count, and a well-formed 64-hex query-key digest.
  - **Re-derived values.** Degradation and worst modality are recomputed and compared. Oracle regret must be ≥ the
    corresponding max regret.
  - **Population.** The E19 population-parity flags must all be true on the full (non-insufficient) path.
- **Self-identification.** The output carries `scorer_file_lf_sha256`. At this commit it is
  `7ef6e480a492425e3180a16c7e91ecd138d6c56761f398a06318e86bdd241635`.
- **Result.** All 17 witnesses are rejected, and the genuine fixture still scores (`SCORER_WITNESSES_AFTER.json`).
- **Tests.** 42 tests pass (E31C plus reference stability, 341 s).
- **Unchanged.** The run code (manifest `38f0a3a1…51e2de`) and the protocol pin `fdf8e123…`. The protocol text
  still names `score_e31c/1`; this file records the difference.
- **Re-acceptance.** A fresh independent read-only review of `/3` at `b5609c9` returned **GO_WITH_FIXES**: no
  BLOCKER, no MAJOR, nine MINOR and three INFO findings. It is archived verbatim in
  `../../leviathan/acceptance_v3/ACCEPTANCE_V3.md`; the only edit replaces the local scratch path with `<SCRATCH>`.

## Third hardening: `score_e31c/4` (6 December 2026, before any E31C outcome)

The run code (manifest `38f0a3a1…51e2de`) and the protocol pin `fdf8e123…` are unchanged. Only the scorer and its tests
changed. The scorer file's LF SHA-256 is `1952b84240da88debc97c84485a9e9a68605cd3fb7e8fdd6b8e13142e9bbc026`.

| Finding | Disposition |
|---|---|
| V3-01: the insufficient path skipped content checks | **Fixed.** Exact analysis key set. Meta keys must be a subset of the frozen set; parity and digest are validated when present; fold held sessions must sum to `sessions`; the flag must be a real Boolean. |
| V3-02: frozen constants compared with `==` | **Fixed.** `strict_eq`: `shift: true` and `K: 5.0` are refused. |
| V3-03: predictions stored as 1/0 | **Fixed.** Decisions compared type-strictly, with an exact decision key set. |
| V3-04: crashes on 400-digit integers and non-UTF-8 sums | **Fixed.** Mapped to `refused` (`_num` catches OverflowError; `sha256sums_not_utf8`; `score()` wraps every parse error as `scorer_exception:*`). |
| V3-05: completeness flag trusted | **Fixed.** Re-derived as in `campaign_e31c`: unresolved manifest = SHA-256 of empty; timed-out and unattempted counts are 0; attempted = planned ≥ 1. |
| V3-06: off-grid weights flip the label | **Fixed.** Every fold weight must lie on the optimiser's 0.001 grid. |
| V3-07: missing construction bounds and open key sets | **Fixed:** <ul><li>valid clips ≤ Σ_k rows[k]·(K − k);</li><li>1 ≤ training sessions ≤ population;</li><li>training clean cap ≥ 0.0025;</li><li>queries ≤ 500 × sessions;</li><li>oracle regret ≤ Σ_e MAE_e(arm);</li><li>modality keys exact, modality MAEs ≥ 0;</li><li>exact key sets for analysis, meta, fold, slot accounting, contrast node and decisions.</li></ul> **Not bounded:** plausible but unusual values such as 2 training sessions (D07) or one query per session (Q04), because no construction identity rules them out. |
| V3-08: E19 population parity blocked mounted runs | **Reverted to disclosure, owner may override.** FREEZE_E30C called a mismatch "not blocking", `_e19_parity` documents it as reported, and FREEZE_E31C does not list it as a refusal condition. `/4` reports it in a new `disclosures` field and in `e19_key_parity`. A run whose population differs must say so next to its result. The owner may still ask for it to block before any dispatch; that would be a scorer change and would need re-review. |
| V3-09: protocol pin overridable when mounted | **Fixed.** `protocol_pin_override_refused_when_mounted`. The output now carries `mode` and `protocol_pin`. |
| V3-10: a coherent fabricated receipt scores | **Inherent; stated in the output** (`provenance_note`). Only the organiser provenance record binds bytes to a run. |
| V3-11: duplicated or moved sessions are undetectable | **Inherent.** The receipt has no session identities, and adding them would change the run code. |
| V3-12: housekeeping | **Partly done.** The unused `mounted` parameter was removed and the training-sessions reason corrected (≥ 1, not ≥ 2). The 16-versus-17 witness count is explained: the "after" file adds the training-cap case. FREEZE still names `/1`, recorded here rather than edited, to keep the pin. |

**Re-verification of `/4`** (`../../leviathan/acceptance_v3/post_fix_s4/`):

- **Original suite** (`adversarial.py`): 53 of 57 caught, as under `/3`. The four that still score are the inherent
  training-max-regret case, the extra unlisted file, and two no-ops.
- **Reviewer's suite** (`adversarial_v3.py`): 37 caught. The 18 that still score are:
  - controls: K00, K01, F10, N04, L02b, M00, M04;
  - inherent: D01, D03, D04, L03;
  - plausible values: D07, Q04;
  - informational or by design: Q03, M07, N03;
  - M01 and M02, which now score with `disclosures: ["population_differs_from_e19"]`, checked directly.
- **Witnesses:** all 17 LEVIATHAN witnesses are rejected, and the genuine fixture scores.
- **Tests:** 28 E31C tests pass (660 s), including the 25 V3 reproducers and a "never raises" sweep.
- **Re-acceptance:** done; see the next section.

## Independent re-acceptance of `/4` (V4, 6 December 2026, before any E31C outcome)

- **Reviewer and scope.** A fresh read-only agent reviewed revision `42708e0` in its own detached worktree, using a
  synthetic fixture only. Archive: `../../leviathan/acceptance_v4/ACCEPTANCE_V4.md`, with logs.
- **Verdict:** GO_WITH_FIXES. No BLOCKER and no MAJOR.
- **Claims C1–C8 pass.**
  - Run-code manifest `38f0a3a1…51e2de` and protocol pin `fdf8e123…` are unchanged.
  - The scorer hash `1952b842…` matches.
  - Its own V3 reproducers are refused.
  - 0 exceptions in 241 hostile cases.
  - The fixture still scores.
  - Original suite 53/57 caught; v3 suite 37 caught, 0 exceptions; witnesses 17/17.
  - 28 E31C tests and 16 reference-stability tests pass.
  - The V3-08 disclosure is consistent with the frozen protocol text.
- **C9 fails partly:** 4 of 74 new attacks fail open.

| Finding | Severity | Disposition (proposed; owner decides) |
|---|---|---|
| V4-01: the grid tolerance (1e-9) lets a 5e-10 off-grid weight flip prediction P1 | MINOR | **Open.** V4-04 shows that an *on*-grid weight change flips the label too, so a tighter tolerance does not change the threat class (a coherent forged receipt, V3-10). Candidate for `/5`: snap weights to the 0.001 grid before deriving labels. |
| V4-02: sessions are not bounded by recordings planned | MINOR | **Open.** Candidate for `/5`: sessions ≤ recordings planned. |
| V4-03: `analysis_wall_seconds` is not type-checked | MINOR | **Open.** Candidate for `/5`: require a finite non-negative number when present. |
| V4-04…V4-12 | NOTE | Recorded. V4-09 (re-reading the receipt file after the checksum) and V4-11 (a parity mismatch exits 0, shown only in `disclosures`) deserve a look in any `/5`. |

**Not done:** a `/5`. Every gap needs forged receipt bytes, and a mounted receipt is bound to the organiser provenance
record, the code manifest and the protocol pin. The owner chooses one of two paths:

1. Accept V4-01…03 as documented gaps (GO at `/4`).
2. Ask for `/5` before any run. That needs a new scorer hash and another independent check.

## Still blocking a run (unchanged)

1. Team-key rotation by the organisers (`../../leviathan/SECURITY_RESOLUTION_RECORD.md`, item 1).
2. Organiser permission for post-deadline runs.
3. Owner approval of the exact revision.
4. An empty organiser queue and a single dispatch owner.
5. Restoration of `process.py` on `main` (blob `99297dc0…`) after any dispatch.
