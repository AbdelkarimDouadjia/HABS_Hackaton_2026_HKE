# Independent acceptance review v3: `score_e31c/3` at b5609c9

- **Reviewer:** an independent, read-only acceptance agent. It did not write the scorer, the run code or the tests.
- **Date:** 2026-12-06.
- **Revision:** `b5609c9a05824303cc89d37cab652174eba4bbfa`, tree `7119c71a3700e6aa3cf7a3db7f8c57019c020967`.
- **Worktree:** a detached scratch worktree at `accept_v3/wt`. `git status --porcelain` was empty after all runs, and the worktree was removed at the end.
- **Python:** `F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe -B` (Python 3.12.1, numpy 2.4.6, scipy 1.17.1).
- **No external actions:** no network, no fetch, push, commit or dispatch, and no participant data. Only a synthetic fixture was used.

## Verdict: GO_WITH_FIXES

- **The `/3` claims hold.**
  - The run code and protocol are byte-identical to 42ab32d (manifest `38f0a3a1…51e2de`, pin `fdf8e123…`).
  - Only `physiotrust/verify/` and `physiotrust/tests/` changed.
  - The scorer's file hash is `7ef6e480…241635`, and the scorer reports the same value about itself.
  - All 17 LEVIATHAN witnesses are rejected, and the genuine fixture still scores.
  - In the original 57-case adversarial suite, nothing regressed: 10 cases that passed under `/1` are now caught.
  - The test suites pass: E31C 26/26 and reference stability 16/16, 42 in total as claimed.
- **No BLOCKER and no MAJOR.**
  - Every gap below needs forged receipt bytes.
  - A mounted receipt's bytes are bound to the organiser provenance record (receipt SHA-256), to the code manifest at the execution revision and to the protocol pin. My mock-mounted cases (M00–M07) confirm that this binding works.
- **Where `/3` still fails open.** It still lets internally consistent but impossible or mis-typed receipts score:
  - an attacker-chosen `insufficient_sessions=true` turns off almost every content check (V3-01);
  - Booleans and floats are accepted for frozen integers and for stored Boolean predictions (V3-02, V3-03);
  - a 2e-9 off-grid weight flips the primary label (V3-06);
  - extraction completeness is trusted from a flag (V3-05);
  - several bounds that hold by construction are missing (V3-07);
  - three inputs crash `score()` instead of being refused (V3-04).
- **Owner decision needed.** `/3` also made E19 population parity **blocking** on the mounted path. That is a scoring-semantics change that the frozen protocol text does not state. It contradicts the function's own docstring and the E30C precedent (V3-08).
- **These fixes are optional for a mounted run.** None of them is needed for a genuine mounted receipt to be scored correctly. If the owner accepts V3-01…V3-07 as documented defence-in-depth gaps and explicitly accepts the V3-08 semantics, the scorer is acceptable as is (GO). Any fix changes the scorer bytes and needs a new hash check.

## Findings

| ID | Sev. | Description | Evidence | Suggested fix (not implemented) |
|---|---|---|---|---|
| V3-01 | MINOR | `insufficient_sessions: true` (attacker-controlled) selects a path that checks only `frozen` and `0 <= sessions < 30`. It skips folds, held-sum, parity, MAE, slot accounting and E19 parity. A receipt can carry a complete 60-session analysis (held sum 60) yet claim 29 sessions and score as `insufficient_sessions`. A receipt with garbage `meta`, parity 7.0 and 0 recordings planned/attempted also scores. This can only *suppress* a decision, not fabricate a positive one. | adversarial_v3 I01, I02 (PASSED, label `insufficient_sessions`); M03 (mounted mock) | On the insufficient path require: the exact key set that `evaluate()` emits (no `mae_equal_modality`, `contrasts`, and so on); `meta.folds` keys `"0".."3"` whose `held_sessions` sum to `sessions`; finite parity ≤ 1e-9 when present; `recordings_planned >= 1`. |
| V3-02 | MINOR | `a["frozen"] != FROZEN` uses Python equality, so `True == 1.0` and `5.0 == 5`. `shift: true`, and `K`/`day`/`n_boot`/`seed_boot`/`min_sessions` as floats, all pass. | F04, F05 PASSED | Compare type-strictly, for example `json.dumps(a["frozen"], sort_keys=True) == json.dumps(FROZEN, sort_keys=True)`, or check `type()` per key. |
| V3-03 | MINOR | The stored `predictions` comparison also uses `!=`, so integer `1/0` passes in place of `true/false`. | F06 PASSED | Compare type-strictly, as in V3-02. |
| V3-04 | MINOR | Three inputs raise uncaught exceptions instead of returning `refused`. A 400-digit integer literal anywhere `_num` reads (MAE, contrast mean) raises `OverflowError` in `RC.exact_finite_float` (`float(int)`). A non-UTF-8 `SHA256SUMS` raises `UnicodeDecodeError` in `verify_bundle` (outside the `try`). The CLI exits non-zero, so this fails closed, but an API caller gets an exception, not a verdict. | F02, F03, B01 EXCEPT | `receipt_contract.py` is in the code manifest, so fix this in the scorer: wrap `verify_bundle` and `_content` (or all of `score`) and map exceptions to `refused` with a problem code. Alternatively, pre-scan the receipt for `int` values with `abs > 1e300`. |
| V3-05 | MINOR | Extraction completeness is taken from `extraction.complete`. The other counts that the run code uses to compute it are not re-derived: `timed_out_recordings`, `unattempted_recordings` and `unresolved_recording_manifest_sha256 == sha256(b"")`. | X01 PASSED | Re-derive `complete` exactly as `campaign_e31c.run` computes it. |
| V3-06 | MINOR | Fold weights are only checked for simplex membership. The optimiser only produces multiples of 0.001, but a MIX_T TRIM1 weight of 2e-9 (> the 1e-9 threshold) is accepted. Setting TRIM1 to 0 in every fold gives `trim_component_not_selected`. Setting it to 2e-9 in every fold flips the primary label to `max_regret_difference_inconclusive`, and both receipts score. | L02b vs L02c | Require `abs(1000*w - round(1000*w)) <= 1e-6` for every weight, i.e. grid membership. |
| V3-07 | MINOR | Bounds that hold by construction but are not enforced. **Slot rows:** a session whose slot row is i has at most K−i valid clips, so `valid_clips <= Σ_i rows[i]·(K−i)`; every row at "4" with K·n valid clips passes. **Training:** `training_clean_cap >= eps_train` (−1.0 passes), and `training_sessions` has no upper bound (2 and 10^6 pass). **Upper bounds:** `queries` (10^9) and `participant_oracle_regret` (99) have none. **`mae_modality`:** modality keys are not checked against the four modalities (arbitrary names pass) and values may be negative (−5 passes). **Extra keys:** accepted in `slot_accounting`, `worst_modality`, `decisions`, contrast nodes and the analysis root. | S01, D07, D08, D09, Q01, N02, F07, F08, F09, S05, L04, L05 PASSED | Add these identities and bounds, and exact key sets for `mae_modality` / `worst_modality` / `decisions`. Optionally add `training_sessions <= recordings_planned`. |
| V3-08 | MINOR (owner decision) | `/3` makes E19 parity (109 sessions, 4195 queries, key `85c7cded…`) **blocking** on the mounted full path (`population_differs_from_e19`). **Conflicts:** FREEZE_E31C §2 says only "identical to E19 / E30C" and states no rule. FREEZE_E30C states that a mismatch is "disclosed with the result, not blocking". `_e19_parity`'s own docstring still says "Reported, not blocking", and the module docstring does not list the check. **Consequence:** a genuine one-shot run on a drifted mount would end as `problems`, not as a disclosed decision. The mounted insufficient path is exempt. | Code lines 394–395 vs 403–404. M00 scored; M01 and M02 were caught with only `population_differs_from_e19`. | The owner should accept the blocking semantics explicitly before any run, record that in the disposition and correct the docstrings, or revert to reporting only. |
| V3-09 | MINOR | `score()` honours `pinned_protocol` on the mounted path, whereas `expected_manifest` is correctly ignored there. The output does not echo the pin, the mode or the execution revision used. A programmatic caller could therefore score a mounted receipt from another revision against that revision's protocol, and the output would look identical. The CLI does not expose the parameter. | Code line 309; M05 (a zero pin is refused, but the override is honoured); M04 (manifest correctly ignored). M07: a fixture output is distinguishable only by `trusted_provenance: null`. | Ignore `pinned_protocol` when mounted (or refuse it if it differs from `PINNED_PROTOCOL_LF_SHA256`). Add `mode`, `protocol_pin` and `revision` to the output. |
| V3-10 | INFO | **Trust boundary.** A coherent fabrication scores `mixture_reduces_max_regret`: MIX_T MAEs lowered, every derived field recomputed, CIs fabricated to exclude 0, clean CI ≤ margin, trim weights 0.4. Content checks cannot replace the provenance binding. Also by design: a max-regret contrast whose whole CI lies 1.0 below its point estimate scores (label `tuned_shrinkage_better`). | L03, N03 PASSED | No code change. State in any write-up that a `scored` result is only as trustworthy as the provenance record. Optionally flag a point estimate outside the max-regret CI as a reported (non-blocking) anomaly. |
| V3-11 | INFO | **Undetectable fold changes:** a duplicated fold (fold 1 a copy of fold 0, held sum kept), moving one held session between folds, and a double-counted session with every count adjusted. These are inherent: the receipt carries no session identities. | D01, D03, D04 PASSED | None (inherent). The per-fold query digest that E19 uses would be the only remedy, and it would change the run code. |
| V3-12 | INFO | **Housekeeping.** `_content(..., mounted)` never uses `mounted`. The rationale for `training_sessions >= 2` ("two cross-fitted halves") is not strictly guaranteed by `training_set` (one half may be skipped); this is fail-closed only. `SCORER_WITNESSES_BEFORE.json` has 16 cases and AFTER has 17 (the nesting witness was never run against `/2`). FREEZE_E31C still names `score_e31c/1` (documented in the disposition). | Code reading | Docstring and record cleanup. |

## Per-check results

1. **Identity — PASS.**
   - HEAD is `b5609c9a05824303cc89d37cab652174eba4bbfa`, tree `7119c71a…`.
   - `git diff --stat 42ab32d b5609c9 -- physiotrust/` lists only `physiotrust/tests/test_campaign_e31c.py` (+125), `physiotrust/tests/test_reference_stability.py` (+10/−) and `physiotrust/verify/score_e31c.py` (+87/−). `process.py` is unchanged, as blob `99297dc0…`.
   - `campaign_e31c.code_manifest()["sha256"]` is `38f0a3a135f03ba10a03532fb04db9007973d29f8aa924218b704d58de51e2de` (80 files, no `verify/` or `tests/` entries). It equals `manifest_at_revision(b5609c9)` and `manifest_at_revision(42ab32d)`, and `hashes.py` reports the files equal.
   - **FREEZE_E31C.md:**
     - LF SHA-256 `fdf8e123c2794fc74447b9a402be84436b7ae0523c75a16d7b9b3025cca5c223`, the same as the raw-byte hash; the file has no CRLF (`i/lf w/lf`).
     - This equals `PINNED_PROTOCOL_LF_SHA256`, the manifest entry and the fixture receipt's `protocol_lf_sha256`.
     - The test `test_campaign_e31c.py:250` asserts the pin.
   - **score_e31c.py:**
     - LF SHA-256 `7ef6e480a492425e3180a16c7e91ecd138d6c56761f398a06318e86bdd241635`.
     - `scorer_file_lf_sha256()` returns the same value, and so does the `score()` output on the fixture.
     - `SCORER_REVISION` is `score_e31c/3`.
   - The archived acceptance scripts are unchanged since df298c2.
2. **Route patch and provenance contract — PASS, with V3-08 and V3-09.**
   - **Route patch:** `dispatch/route_e31c.patch` (unchanged since 42ab32d) changes one line, `physiotrust.cloud` → `physiotrust.campaign_e31c` `import process as run_mounted_study`.
     - `git apply --check` against `b5609c9:process.py` exited 0, and so did the apply.
     - `diff` shows only line 41. No run code is touched.
   - **How provenance is bound in mounted mode:** the scorer requires all of the following.
     - A 40-hex revision. `FREEZE_E31C.md` at that revision must equal the pin.
     - A code manifest recomputed from git at the revision, which must equal the receipt's `code_sha256` and `code_files`. Any caller-supplied manifest is ignored, as M04 confirms.
     - `RC.verify_trusted_provenance`: schema, source, campaign, protocol, code SHA, scorer revision string, scope, job and run IDs, stage and SHA256SUMS flags, GO_TECHNICAL, and the receipt-bytes SHA-256.
     - The provenance revision must equal `--revision` (M06 caught).
     - A valid mounted exclusion proof.
   - **Fixture mode cannot leak into mounted scoring:**
     - `allow_fixture` only admits `mode == "synthetic_fixture"`, which never enters the mounted branch.
     - Without `expected_manifest` the result is `code_binding_unavailable`, so the CLI can never score a fixture. I confirmed this.
     - A mounted receipt with `allow_fixture=True` still gets every mounted check (M04).
   - **Residual gaps:**
     - The provenance binds the scorer only by revision string, not by `scorer_file_lf_sha256` (C9 in the earlier review, still open).
     - `pinned_protocol` is honoured on the mounted path (V3-09).
3. **Fixture — PASS.**
   - The original `fixture.py` (`campaign_e31c.run(mounted=False)`, 60 synthetic people, seed 42) gave `job_status completed`, elapsed 552 s, exit 0, frame 960 rows and 60 IDs.
   - The receipt has 60 sessions, 300 queries, held sessions [15, 15, 15, 15] and training sessions [45 × 4].
   - Scoring it with `allow_fixture=True, expected_manifest=receipt manifest, pinned_protocol=receipt pin` gave `scored`, no problems, label `max_regret_difference_inconclusive` (the same label as the archived fixture), decision_class `scientific`.
4. **Original adversarial suite — PASS (no regression).**
   - Run against a fresh `adv/`: exit 0, 57 cases.
   - **Before (archived log):** 43 caught, 12 genuine passes, 2 no-ops.
   - **Now:** 53 caught, 2 genuine passes, 2 no-ops.
   - **Every case caught before is still caught.**
   - **Newly caught (10):**
     - degradation tampered;
     - insufficient path with sessions missing, `true` or `30.0`;
     - sufficient path claimed with 5 sessions;
     - participant_oracle_regret tampered;
     - queries tampered;
     - slot_row_counts not summing;
     - perturbed > valid;
     - unavailable 10^6.
   - **Still passing:**
     - `training_max_regret` MIX_T set to −1.0. This is consistent with the nesting inequality, so it is inherent.
     - An extra unlisted file in the bundle directory (INFO, as before).
     - The two no-ops.
   - **Other scripts** (output equal to the archived values):
     - `hashes.py`: exit 0, 48 s.
     - `units.py`: exit 0, 65 s. 0 slot violations; 12000 score-identity cases, max diff 6.66e-16.
     - `boot.py`: exit 0, 19 s. CIs reproduced to the bit.
   - **Not re-run:** `witness.py`, `optim.py`, `profile.py`. Each takes more than about 8–10 minutes, and they test run code that has not changed.
5. **New witnesses — PASS.** `scorer_witnesses.py <fresh fx_out> --json witnesses_v3.json` exited 0. The baseline is `scored` and all 17 cases are CAUGHT. That every specific problem code fires is also asserted by the unit test `EndToEnd.test_tampering_detected` (subtests, `assertIn(problem, ...)`), which passed.
6. **Own adversarial cases — FAIL (fail-open gaps found; none BLOCKER).**
   - **Totals:** 55 cases in `adversarial_v3.py`; 15 CAUGHT, 37 PASSED, 3 EXCEPT. Of the 37 PASSED, 8 are controls expected to score (K00, K01, F10, F11, N04, L02b, M00, M04), 9 are by-design, inherent or informational (S05, D01, D03, D04, Q03, N03, L03, M03, M07), and the remaining 20 are fail-open gaps (S01, D07, D08, D09, Q01, Q04, F04–F09, N02, L02, L02c, L04, L05, I01, I02, X01). Q04 (queries = sessions) is a weak plausibility case only.
   - **Genuine fail-open:** V3-01, -02, -03, -05, -06, -07.
   - **Exceptions:** V3-04.
   - **Correctly caught:**
     - perturbed > sessions;
     - huge `valid_clips`;
     - a Boolean slot row;
     - a duplicate fold key in the raw JSON;
     - float or Boolean `held_sessions`;
     - an uppercase query digest;
     - a string MAE;
     - a negative MAE;
     - a CI moved while the stored label was unchanged;
     - in mock-mounted mode: parity broken by sessions or by key, a pin override, and a revision mismatch.
   - **Label reconstruction:** the scorer re-derives every label and prediction from the stored numbers, and never trusts the stored label (L01 caught). It cannot re-derive the numbers themselves (L03 scored a coherent fabrication). See the table in the log.
7. **Tests — PASS.**
   - `python -B -m unittest -v physiotrust.tests.test_campaign_e31c`: **Ran 26 tests in 765.0 s, OK**, exit 0.
   - `python -B -m unittest physiotrust.tests.test_reference_stability`: 16 tests in 8.4 s, OK, exit 0. Together that is 42, as the disposition claims.
   - `python -B -m unittest research/arena/challenger_a/leviathan/test_leviathan.py`: **14 tests in 83.2 s, OK**, exit 0.
   - The suite has no score()-level test of the mounted `population_differs_from_e19` branch; only the helper is tested. M00–M02 exercised it here.
8. **Fail-open audit by reading the code — CONCERN.**
   - **Swallowed exceptions:** only the `try` around `worst_modality` swallows exceptions, and it maps them to a problem, so it is fail-closed. Nothing is swallowed into `scored`.
   - **Uncaught exceptions:** `OverflowError` and `UnicodeDecodeError` escape `score()` (V3-04).
   - **Insufficient path:** it skips almost every content check, and the receipt chooses that path (V3-01).
   - **`bool` taken as a number:**
     - Content numbers go through `exact_finite_float` / `exact_int` / `exact_bool`, which reject `bool`.
     - The exceptions are the dict equality used for `frozen` and `decisions.predictions` (V3-02, V3-03).
     - `insufficient_sessions` is read with `exact_bool`, so `1` falls through to the stricter full path, which is safe.
   - **Tolerances:**
     - `TOL` / `PARITY_TOL` are 1e-9, and the simplex tolerance is 1e-9. These are appropriate because the run computes identical float expressions.
     - The nesting tolerance is 1e-5. It is justified by TIE = 1e-6 × the clean-risk difference, which assumes |ΔR_CLEAN| < 10. That is fine for normalised MAE.
   - **Extra keys:** accepted in `slot_accounting`, `worst_modality`, `mae_modality` (modality names), `decisions`, contrast nodes and the analysis root (V3-07, INFO).
   - **Fields that choose which checks run:**
     - `mode` chooses the mounted or fixture checks. Fixture scoring needs an explicit API flag and a manifest.
     - `insufficient_sessions` chooses the short path (V3-01).
     - The mounted branch is not attacker-selectable in a harmful direction: choosing it only adds checks.

## Commands and exit codes

Here `S` = `<SCRATCH>/accept_v3` and `PY` = the venv python with `-B`.

| Command | Exit | Result |
|---|---|---|
| `git -C F:/HABS_Competition_Sprint_2026/arena-claude worktree add --detach "$S/wt" b5609c9…` | 0 | HEAD b5609c9…, tree 7119c71a… |
| `git diff --stat 42ab32d b5609c9 -- physiotrust/` | 0 | 3 files, all under verify/ or tests/ |
| inline hash script (code_manifest, FREEZE LF, scorer LF, manifest_at_revision) | 0 | see check 1 |
| `git apply --check -v dispatch/route_e31c.patch` (scratch repo, process.py from b5609c9) | 0 | one line changed |
| `$PY fixture.py "$S/wt" "$S"` | 0 | completed, 552 s |
| `$PY -m unittest -v physiotrust.tests.test_campaign_e31c` | 0 | 26 OK, 765 s (`test_e31c.log`) |
| `$PY -m unittest physiotrust.tests.test_reference_stability` | 0 | 16 OK (`test_rs.log`) |
| `$PY -m unittest research/arena/challenger_a/leviathan/test_leviathan.py` | 0 | 14 OK (`test_leviathan.log`) |
| `$PY hashes.py "$S/wt"`; `units.py`; `boot.py` | 0, 0, 0 | `hashes.log`, `units.log`, `boot.log` |
| `$PY adversarial.py "$S/wt" "$S"` | 0 | `adversarial_orig.log` (53 caught / 57) |
| `$PY scorer_witnesses.py "$S/fx_out" --json "$S/witnesses_v3.json"` | 0 | 17/17 caught (`witnesses_v3.log`) |
| `$PY "$S/adversarial_v3.py" "$S/wt" "$S"` | 0 | `adversarial_v3.log`, `adversarial_v3.json` |
| `git -C arena-claude worktree remove --force "$S/wt"` | 0 | scratch worktree removed |

## Limits

- **Mounted mode was mocked.** The `organizer_mount` receipt and the provenance JSON were written locally to exercise the mounted code path, and the mounted-exclusion constants came from code. No organiser record exists or was used, so the real provenance chain (organiser retrieval, workflow IDs) was not verified.
- **Some original scripts were not re-run.** `witness.py`, `optim.py` and `profile.py` were skipped for runtime. They exercise run code that is byte-identical to the accepted 42ab32d.
- **The synthetic fixture is complete data,** with slot row 0 in every session. Missingness-dependent slot identities were only checked through `units.py` and the scorer's arithmetic.
- **Runtime on the mount** was not measured (C8 from the earlier review still stands).
- **Not in scope:** I did not assess the scientific design beyond the scorer, and I did not verify governance preconditions such as key rotation, organiser permission and queue state.
