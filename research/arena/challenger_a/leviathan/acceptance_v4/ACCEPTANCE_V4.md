# Independent acceptance review v4: `score_e31c/4` at 42708e0

- **Reviewer:** an independent, read-only acceptance agent. It did not write the scorer, the run code or the tests.
- **Date:** 2026-12-06.
- **Revision:** `42708e07939638986c17cd751684505ac80ea693`, tree `2903dc3bc9977aed7ca78ebe1082961d989140d3`, branch `research/arena-claude-20261205`.
- **Worktree:** a detached scratch worktree at `<SCRATCH>/accept_v4/wt`. `git status --porcelain --ignored` was empty after all runs. The worktree was then removed (`git worktree remove`, exit 0).
- **Python:** `F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe -B` (Python 3.12.1, numpy 2.4.6, scipy 1.17.1).
- **No external actions:** no network, no fetch, pull, push, commit, branch or dispatch. No participant data. Only a synthetic fixture was used. The author's worktree was not edited. The challenger directories named in the brief were not opened.
- **Scratch note:** `<SCRATCH>/accept_v4` already held files from an earlier session (`adv/`, `adv3/`, `fx_out/`, `*_on_s4.log`, `witnesses_s4.json`, `adversarial_v3.json`, 11:38–11:44). I did not create them, did not use them and left them untouched. All my runs used a fresh fixture in `<SCRATCH>/accept_v4/r`.

## Verdict: GO_WITH_FIXES

- **The `/4` claims hold.**
  - The run code and protocol are byte-identical to 42ab32d. The manifest is `38f0a3a1…51e2de` (80 files) and the pin is `fdf8e123…`.
  - From 42ab32d to 42708e0, only `physiotrust/verify/score_e31c.py` and `physiotrust/tests/` changed. `process.py` and `dispatch/` are unchanged.
  - The scorer's LF SHA-256 is `1952b842…bc026`. The scorer reports the same value about itself.
  - My own reproducers show V3-01…V3-07 and V3-09 refused, each with a specific problem code.
  - V3-08 now scores and adds a disclosure. That matches the protocol text.
  - No hostile input made `score()` raise.
  - The genuine fixture scores with the same label as the run's `labels()`.
  - No regressions: the original suite gives the same verdicts as under `/3`, and all 17 witnesses are caught.
  - Tests: 28 + 16 OK.
- **No BLOCKER and no MAJOR.** Every new gap needs forged receipt bytes. In mounted mode, the receipt bytes stay bound to the organiser provenance record, the manifest at the revision and the pin. The mock-mounted cases confirm this.
- **Three new MINOR fail-open gaps (V4-01…V4-03):**
  - A sub-grid weight (0.3 + 5e-10) passes the new grid check and flips prediction P1.
  - Nothing bounds sessions by the number of recordings: 10^6 sessions from 60 recordings score.
  - `analysis_wall_seconds` may hold any JSON value.
- **The fixes are optional for a mounted run.** None of them is needed to score a genuine mounted receipt correctly. If the owner accepts V4-01…V4-03 as documented defence-in-depth gaps, the scorer is acceptable as is (GO). Any fix changes the scorer bytes and needs a new hash check.

## Findings

| ID | Sev. | Description | Evidence | Suggested fix (not implemented) |
|---|---|---|---|---|
| V4-01 | MINOR | **The grid tolerance admits sub-grid weights at the P1 boundaries.** `_on_grid` allows 1e-6 grid units, which is 1e-9 in absolute terms. P1 uses strict inequalities at grid points (0.3 < s < 0.9). The optimiser emits exactly i/1000. A SHRINK_T PERSONAL weight of 0.3 + 5e-10 (POP 0.7 − 5e-10) passes both the grid and simplex checks and turns P1 from False into True. 0.9 − 5e-10 does the same. The TRIM1 threshold is consistent with the grid: 1e-9 and 1.0000001e-9 are both refused as off-grid. | N06 vs N07, N08 vs N09: all four scored; P1 False → True | Tighten the tolerance to about 1e-9 grid units (1e-12 absolute), or snap each weight to `round(1000 v)/1000` before `derive_labels` and require the stored value to equal the snapped value within float error. |
| V4-02 | MINOR | **Sessions are not bounded by recordings.** A coherent receipt scored with 10^6 sessions (250 000 held per fold, 5×10^6 queries, slot accounting scaled to match) built from 60 planned recordings. By construction `sessions ≤ distinct participants ≤ recordings_planned`. `session_records` raises if a participant holds two held sessions, and every participant comes from an extracted recording. | N31 scored (`max_regret_difference_inconclusive`) | Require `sessions ≤ recordings_planned`, and `≤ counts.successful_recordings` when that count is present. Also require `training_sessions ≤ recordings_planned`. |
| V4-03 | MINOR | **`analysis_wall_seconds` is never type-checked.** The run always writes a rounded float. The key is optional on both paths, but its value can be anything. A dict carrying `{"label": "mixture_reduces_max_regret", "p": 0.001}` scored. (A 900-deep nested list in the same key was refused, through a `RecursionError` mapped to a refusal.) | N33 scored; N34 refused | Require a finite, non-negative, non-Boolean number (`exact_finite_float`). |
| V4-04 | NOTE | **The V3-06 fix closes only the sub-grid variant.** An on-grid TRIM1 weight of 0.001 in every fold flips the primary label exactly as V3-06 did (`trim_component_not_selected` → `max_regret_difference_inconclusive`). The receipt never binds fold weights to the MAEs, so the TRIM1 vertex (0, 0, 1) also scores. This belongs to the V3-10 trust boundary. | N10 vs N11 (both scored), N17 scored | No code fix. State it with V3-10. |
| V4-05 | NOTE | **The insufficient path is still lenient** (suppress-only). These all score `insufficient_sessions`: an empty `meta`; a single fold; folds with garbage fields (`weights: "x"`, `selected_arm: 7`); and sessions 0 with four empty folds. `session_records` always produces all three meta keys and full fold records. | N37–N40 scored | On the insufficient path, require `set(meta) == META_KEYS` and `FOLD_FIELDS` in each fold. Keep `folds ⊆ FOLD_KEYS`, because a tiny population can have fewer than four folds. |
| V4-06 | NOTE | **Extra keys are accepted at the receipt root and in the `E31C` node.** Examples: a sibling key `Е31C` (Cyrillic Е) with a fabricated decision, and `E31C.decisions_final` with a different label. The scorer output is unaffected because it reads only the real keys. A person reading the raw receipt could be misled. | N29, N35 scored; the output label is unchanged | Require the exact key set `{"status", "analysis", "decisions"}` in the `E31C` node. Optionally add a root allow-list. |
| V4-07 | NOTE | **Fixture mode does not bind the protocol hash to the manifest entry.** With receipt `protocol_lf_sha256 = "ab"*32`, caller `pinned_protocol` set to the same value and `code_files["FREEZE_E31C.md"]` unchanged, the receipt scored and the output echoed `protocol_pin = abab…`. Mounted mode is bound through the revision. | N36 scored | In every mode, require `code_files["FREEZE_E31C.md"] == pin`. |
| V4-08 | NOTE | **`--revision` accepts any 40-hex object that resolves `<sha>:physiotrust/…`, including a tree SHA.** A mock-mounted receipt with revision = tree `2903dc3b…`, and provenance naming that tree, scored with `trusted_provenance: true`. The bytes are still bound through the manifest and the provenance. Only the meaning of "execution revision" is looser. | N03 scored | Require `git cat-file -t <rev>` to return `commit`. |
| V4-09 | NOTE | **The receipt file is read several times:** once to check the SHA256SUMS hash, once to parse, once for `receipt_sha256`, and again for provenance. In a simulated race, the bytes were swapped after the checksum check (fixture mode). The swapped content was scored (label `trim_component_not_selected`), and SHA256SUMS (`1f2113a1…`) no longer matched the receipt (`b63beb58…`). In mounted mode the provenance re-read narrows this to a two-swap window. Exploiting it needs local write access during scoring. | T01 (monkeypatched `verify_bundle`) | Read the bytes once, then hash and parse that buffer. |
| V4-10 | NOTE | **Some rules are not strictly true by construction.** Each carries a small risk of refusing a genuine receipt. The risk is negligible for the E19 population (109 sessions, four modalities, 38.5 queries per session). Such a refusal would still turn a one-shot receipt into `problems`. **(a)** If a modality is absent in every session, `nanmean` gives NaN and `_json_safe` writes `null`, which is refused. This rule has been there since `/3`. **(b)** `training_sessions ≤ sessions`: training and held sessions are filtered under different residualisations. **(c)** `queries ≤ 500 × sessions`. **(d)** Every fold has at least one held session. | N68 refused; code reading of `training_set` and `session_records` | The owner should know these rules. No change is needed for the E19 mount. |
| V4-11 | NOTE | **The parity disclosure is easy to miss.** A parity mismatch now gives `status: scored` and CLI exit code 0, and only `disclosures` lists it. The mounted insufficient path emits no disclosure, although `e19_key_parity` shows mismatches. | R36, R37 (scored, `disclosures: ["population_differs_from_e19"]`); N05 (`disclosures: []`) | Put a check of `disclosures` on the run checklist. Optionally disclose on the insufficient path too. |
| V4-12 | NOTE | **Housekeeping.** The module docstring does not mention `disclosures`, the grid check, the exact key sets or the re-derived completeness. FREEZE_E31C still names `score_e31c/1`; it is frozen and cannot change, so keep the disposition record. The exception wrapper catches named classes only: none of 241 hostile cases escaped, but `MemoryError`, `OSError` or `IndexError` would propagate. A 400-digit parity returns only `scorer_exception:OverflowError` and discards the other diagnostics. | Code reading; R14, R15 | Update the docstring. Optionally catch `Exception` in `score()`, and run the parity through `_num`-style guarded parsing. |

## Claims

| Claim | Result | Evidence |
|---|---|---|
| C1 run code and protocol identical to 42ab32d | **PASS** | `code_manifest()` on the worktree, `manifest_at_revision(42ab32d)` and `manifest_at_revision(42708e0)` all give `38f0a3a135f03ba10a03532fb04db9007973d29f8aa924218b704d58de51e2de` (80 files, no `verify/` or `tests/`). FREEZE_E31C LF = raw SHA-256 = `fdf8e123c2794fc74447b9a402be84436b7ae0523c75a16d7b9b3025cca5c223`, which equals the pin and the manifest entry. `git diff --stat 42ab32d 42708e0 -- physiotrust/ process.py dispatch/` lists only `verify/score_e31c.py`, `tests/test_campaign_e31c.py` and `tests/test_reference_stability.py`. The last one is unchanged since b5609c9. Outside `research/`, nothing else differs. (`identity_v4.log`) |
| C2 scorer hash | **PASS** | `git show 42708e0:physiotrust/verify/score_e31c.py \| sha256sum` and the worktree file both give `1952b84240da88debc97c84485a9e9a68605cd3fb7e8fdd6b8e13142e9bbc026`. The file is `i/lf w/lf` with no CRLF. `scorer_file_lf_sha256()` and the fixture `score()` output report the same hash, with `SCORER_REVISION = score_e31c/4`. |
| C3 V3-01…07, 09 refused with specific codes | **PASS** | All my own reproducers were refused with the expected code. **V3-01:** R01 `insufficient_analysis_keys_not_exact`, R02 `insufficient_folds_inconsistent`, R03 `personal_parity_invalid`, R04 `extraction_counts_inconsistent`; the consistent control R05 still scores insufficient, by design. **V3-02:** R06–R10 `frozen_constants_differ`. **V3-03:** R11 `stored_predictions_differs_from_rederived`. **V3-04:** R12/R13 refused through the content checks, R14/R15 `scorer_exception:OverflowError`, R16 `sha256sums_not_utf8`. **V3-05:** R17–R21 `extraction_completeness_not_rederived`. **V3-06:** R22 `fold_weights_off_grid:MIX_T`. **V3-07:** R23 `slot_accounting_inconsistent`, R24 `fold_training_numbers_invalid`, R25 `fold_training_sessions_invalid`, R26 `queries_invalid`, R27 `oracle_regret_above_bound`, R28/R29/R31 `worst_modality_not_rederived`, R30 `slot_accounting_malformed`, R32 `decision_keys_not_exact`, R33 `contrast_malformed`, R34 `analysis_keys_not_exact`. **V3-09:** R35 `protocol_pin_override_refused_when_mounted`; the output now echoes `mode` and `protocol_pin`. V4-04 records that the V3-06 fix covers only the sub-grid case. |
| C4 `score()` never raises | **PASS** (with the V4-12 caveat) | 0 exceptions across all 241 replayed and new cases. Inputs tried: 200 000-deep nesting; NaN, −Infinity and 1e400 tokens; a 5000-digit literal; 10^400 and 10^4000 ints; non-UTF-8 receipt, SUMS and provenance; a BOM; array, `null` and empty receipts; duplicate nested keys; strings, lists and Booleans in typed fields; `bundle_dir=None`; a file as bundle; a directory as provenance. The 3 v3 EXCEPT cases (F02, F03, B01) are now refused. |
| C5 genuine fixture scores and matches `labels()` | **PASS** | Fresh fixture (60 people, seed 42; `job_status completed`; run time 489 s): `scored`, no problems, `mode synthetic_fixture`, `disclosures []`, label `max_regret_difference_inconclusive`. `derived == A.labels(analysis)` is True, and `stored decisions == A.labels(analysis)` is True. |
| C6 no regressions | **PASS** | **Original suite:** 57 cases, 53 caught, 4 passed; per-case verdicts identical to the `/3` run. **v3 suite:** 55 cases, 37 caught, 18 passed, 0 EXCEPT (was 15/37/3); details under Replay counts. **Witnesses:** 17/17 caught, baseline scored. |
| C7 tests | **PASS** | `unittest -v physiotrust.tests.test_campaign_e31c`: **28 tests in 704.5 s, OK**, exit 0. `unittest -v physiotrust.tests.test_reference_stability`: **16 tests in 19.9 s, OK**, exit 0. |
| C8 V3-08 disclosure | **PASS** | See the V3-08 judgement below. |
| C9 new attacks | **FAIL (partial)** | 74 new cases (N01–N72, N28b, T01). 4 fail open: N07 and N09 (V4-01), N31 (V4-02) and N33 (V4-03). None is BLOCKER or MAJOR. The NOTE-level observations are V4-04…V4-11. |

### V3-08 judgement (C8)

- **The protocol supports the change.** FREEZE_E31C §2 is titled "Setting (identical to E19 / E30C)" and states no rule for a mismatch. FREEZE_E30C states the rule explicitly: a mismatch "is disclosed with the result, not blocking". The `_e19_parity` docstring says "Reported, not blocking". So treating parity as a non-blocking disclosure is consistent with the frozen text. The blocking rule in `/3` was not. (`evaluate()` has no docstring; the E31C module docstring says the setting is "E19/E30C exactly".)
- **Parity cannot steer the outcome.** `disclosures` is computed after `status` and never feeds into it. Mock-mounted receipts that break parity (sessions 108, or a different key) score with `disclosures: ["population_differs_from_e19"]` (R36, R37, and v3 M01/M02). The intact control M00 scores with `disclosures: []`. A receipt can only add or remove the disclosure string, and in mounted mode its bytes are provenance-bound.
- **Remaining gaps** (V4-11):
  - an exit-code-only consumer cannot see the disclosure;
  - the mounted insufficient path emits none.

## Replay counts

| Suite | Cases | Caught | Passed | Exceptions | Notes |
|---|---|---|---|---|---|
| Original `adversarial.py` | 57 | 53 | 4 | 0 | Identical to the `/3` run. The passes: `training_max_regret` tampered (inherent), extra unlisted bundle file (INFO), and 2 no-ops (the "Infinity literal in parity" setp case writes 0.0, plus the no-op control). |
| v3 `adversarial_v3.py` (REV 42708e0) | 55 | 37 | 18 | 0 | **Passes:** 7 controls (K00, K01, F10, N04, L02b, M00, M04), 2 now disclosed by design (M01, M02), D07 (`training_sessions = 2`; no sound lower bound above 1), Q04 (plausible), and inherent/info cases (D01, D03, D04, Q03, N03, L03, M07). **Newly caught:** 23 previously passing gaps or EXCEPT cases. F11 (`insufficient_sessions = 0`) is also caught now. That is an intended tightening: the run always writes a JSON Boolean. M03 is caught now too, because its folds sum to 60 while sessions are 12 (the V3-01 fix). |
| `scorer_witnesses.py` | 17 | 17 | 0 | 0 | The baseline scored. |
| `new_attacks_v4.py` | 112 | 80 | 32 | 0 | Outcomes: 88 as expected, 4 FAIL_OPEN, 18 info, 2 inherent. **Own reproducers:** R01–R37 plus the M00 control, all as expected. |

## Commands and exit codes

Here `S` = `<SCRATCH>/accept_v4`, `R` = `$S/r`, `W` = `$S/wt` and `PY` = the venv python with `-B`.

| Command | Exit | Result |
|---|---|---|
| `git -C F:/HABS_Competition_Sprint_2026/arena-claude worktree add --detach $W 42708e0…` | 0 | HEAD 42708e0…, tree 2903dc3b… |
| `git diff --stat 42ab32d 42708e0 -- physiotrust/ process.py dispatch/`; `git diff --name-only 42ab32d 42708e0` | 0 | 3 files, all under `verify/` or `tests/`; nothing else outside `research/` |
| `git show 42708e0:physiotrust/verify/score_e31c.py \| sha256sum`; `git ls-files --eol` | 0 | `1952b842…`; `i/lf w/lf` |
| `$PY $S/identity_v4.py $W` | 0 | `IDENTITY_OK True` (`identity_v4.log`) |
| `$PY …/acceptance_e31c/scripts/fixture.py $W $S` | 1 | Refused because the earlier session had left `$S/fx_out` behind (`fixture_attempt1_failed.log`). Not used. |
| `$PY …/acceptance_e31c/scripts/fixture.py $W $R` | 0 | completed, run 489 s, frame 960 rows, 60 IDs (`fixture_v4.log`) |
| `$PY -m unittest -v physiotrust.tests.test_campaign_e31c` (cwd `$W`) | 0 | 28 OK, 704.5 s (`test_e31c_v4.log`) |
| `$PY -m unittest -v physiotrust.tests.test_reference_stability` (cwd `$W`) | 0 | 16 OK, 19.9 s (`test_rs_v4.log`) |
| `$PY $W/…/acceptance_e31c/scripts/adversarial.py $W $R` | 0 | `adv_orig_v4.log` |
| `$PY $W/…/acceptance_v3/adversarial_v3.py $W $R 42708e07939638986c17cd751684505ac80ea693` | 0 | `adv_v3_v4.log` |
| `$PY $W/…/leviathan/scorer_witnesses.py $R/fx_out --json $S/witnesses_v4.json` | 0 | `witnesses_v4.log`, `witnesses_v4.json` |
| `PYTHONIOENCODING=utf-8 $PY $S/new_attacks_v4.py $W $R` | 0 | `new_attacks_v4.log`, `new_attacks_v4.json`. Earlier attempts: one hit a cp1252 console error (exit 1), and one had N28 as a no-op. I fixed both, cleared `$R/adv4` and reran everything. |
| `git -C $W status --porcelain --ignored` | 0 | empty |
| `git -C F:/HABS_Competition_Sprint_2026/arena-claude worktree remove $W` | 0 | removed |

## Limits

- **Mounted mode was mocked.** The provenance JSON and the `organizer_mount` receipt were written locally. No organiser record exists or was used.
- **V4-09 was simulated** by monkeypatching `verify_bundle`, not by a real concurrent writer.
- **The fixture is complete data,** with slot row 0 everywhere. Missingness-dependent rules (V4-10) were judged by reading the run code, not by running it on incomplete data.
- **Not re-run:** `witness.py`, `optim.py`, `profile.py`, `hashes.py`, `units.py` and `boot.py`. They exercise run code that is byte-identical to the accepted 42ab32d (C1).
- **Not assessed:** the scientific design, and governance preconditions such as key rotation, organiser permission and queue state.
