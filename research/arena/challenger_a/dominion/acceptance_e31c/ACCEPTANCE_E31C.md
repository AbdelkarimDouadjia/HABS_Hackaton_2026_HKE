# Independent acceptance review: E31C at 42ab32daa294ec9adcad0a9c78c72a6a540423a6

Reviewer: independent acceptance agent (did not write the candidate). Date 2026-12-06.
Worktree: F:/HABS_Competition_Sprint_2026/accept-e31c (detached at 42ab32d; `git status --porcelain` empty before and after).
Python: F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe -B. No network, no gh/habs, no dispatch.
Scratch (all scripts, logs, fixture bundle): this folder (`accept_e31c/`).

## Verdict: GO_WITH_FIXES

- The analysis (`e31c_ambiguity.py`), runner (`campaign_e31c.py`), protocol and route patch are technically acceptable for a single run as they stand.
  I found no FAIL in them: no leakage path, the protocol and code agree, the slot intervention is correct, the score identity holds, the optimiser is near-optimal, and the bootstrap is correct.
- The strict scorer (`verify/score_e31c.py`) has fail-open gaps. Tampered receipts pass it silently (C1, C2). A genuine receipt from this code cannot produce them, and a mounted receipt's bytes are bound by trusted provenance, so these are defence-in-depth gaps.
- The scorer is frozen by name (`score_e31c/1`) in this revision. Fixing it afterwards needs a new revision, and so a new acceptance. I therefore recommend the two minimal scorer fixes below before the revision is used. If the owner accepts the scorer as is, the verdict for the run code alone is GO_TECHNICAL.

## Checklist

| # | Item | Result |
|---|------|--------|
| 1 | Tests | PASS: e31c 21/21 OK (exit 0, 730 s); reference_stability 16/16 OK (exit 0, 28 s) |
| 2 | Hashes | PASS: protocol LF sha = pin; code_manifest == manifest_at_revision (80 files, identical) |
| 3 | Training/held separation | PASS: numerical witness in the full pipeline; existing unit test is tautological (C3) |
| 4 | Protocol and code agreement | PASS: no mismatch; wording concern C4, edge case C5 |
| 5 | Physical-slot semantics | PASS: adversarial missingness, 2000 random masks, 0 violations |
| 6 | Score identity | PASS: 12000 cases, max abs diff 6.7e-16, 0 NaN mismatches |
| 7 | Optimiser | PASS / CONCERN: gap to brute force <= 2.0e-4; nesting, cap and SHRINK_T TRIM1 = 0 hold; degenerate inputs fail closed but with an opaque error (C6) |
| 8 | Bootstrap | PASS: independent re-implementation reproduces the CIs to the bit; worst condition and A0 reference are resampled; sessions are resampled |
| 9 | Scorer fail-closed | CONCERN: 57 cases; 43 caught, 12 genuine silent passes (C1, C2, C7), 2 no-op controls |
| 10 | Route patch | PASS: exactly one import line; `git apply --check` exit 0 on blob 99297dc0 |
| 11 | Receipt privacy | PASS: aggregates only |
| 12 | Other scientific risks | CONCERN: C4, C5, C8 (runtime margin), C9; no blocker |

## Commands and exit codes

| Command | Exit | Output |
|---|---|---|
| `python -B -m unittest -v physiotrust.tests.test_campaign_e31c` | 0 | Ran 21 tests in 730.388s, OK (log: test_e31c.log) |
| `python -B -m unittest physiotrust.tests.test_reference_stability` | 0 | Ran 16 tests in 28.118s, OK (log: test_rs.log) |
| `python -B hashes.py <worktree>` | 0 | see section 2 |
| `git -C patchcheck1 apply --check -v route.patch` (process.py from `git show 42ab32d:process.py`) | 0 | `Checking patch process.py...` |
| `git -C patchcheck1 apply route.patch`, then `diff --strip-trailing-cr` | 0 / diff 1 | a single line changed (41) |
| `python -B fixture.py` (campaign_e31c.run(mounted=False), write_release n_people=60 seed=42) | 0 | job completed, elapsed 664 s, analysis_wall 527 s |
| `python -B units.py` (#5, #6) | 0 | see sections 5 and 6 |
| `python -B optim.py` (#7) | 0 | see section 7 (optim.log, task output) |
| `python -B boot.py` (#8) | 0 | see section 8 |
| `python -B adversarial.py` (#9) | 0 | see section 9 (adversarial.log) |
| `python -B witness.py` (#3) | 0 | see section 3 (witness.log) |
| `python -B profile.py` (runtime) | 0 | E30C 239.9 s, E31C 466.3 s on the fixture (ratio 1.94) |

## 2. Hashes

- `FREEZE_E31C.md` LF SHA-256 is `fdf8e123c2794fc74447b9a402be84436b7ae0523c75a16d7b9b3025cca5c223`, equal to `score_e31c.PINNED_PROTOCOL_LF_SHA256`. The file is stored LF (`i/lf w/lf`) and the raw bytes contain no CRLF.
- `campaign_e31c.code_manifest()['sha256']` is `38f0a3a135f03ba10a03532fb04db9007973d29f8aa924218b704d58de51e2de`. `score_e31c.manifest_at_revision('42ab32d…')` gives the same sha. The files dict is identical: 80 files, none present on only one side, no per-file differences.
- Note (C9): `verify/score_e31c.py` is not in the code manifest. The scorer is bound only by the `SCORER_REVISION` string and the provenance envelope. E30C was bound the same way.
- FREEZE §7 baseline: the local tracking ref `origin/main` (not fetched) has tree `031bd2a707a6…` and `process.py` blob `99297dc09067…`, matching the protocol. The blob at 42ab32d is also `99297dc0…`.

## 3. Training/held separation

Code: `session_records` (e31c_ambiguity.py:292) calls `fit_fold_weights(training_set(train, cfg))`, and `train = frame[outer != f]`.
- `training_set` (241-260) splits `train` by participant (`sm.folds(train, 2, "e31c-weights", seed)`). Each half is residualised by a `DayPopulation` fitted on the other half.
- `held` reaches only `DayPopulation(train).residualize(held)` and `held_record`.
- `fit_fold_weights` is a pure function of the `TrainingSet`.

The scorer and labels read the weights only through `meta.folds`.

Numerical witness (witness.py, full `session_records` on the fixture frame, fold 0):
- (a) The fold-0 held targets were replaced by `-2*y + N(0,5)`, keeping the NaN pattern. The fold-0 SHRINK_T, MIX_T and CLEAN_FIT weights, the clean cap, the selected arm and the training max regret were all identical. The held scores changed.
- (b) Training-participant targets were perturbed with t(1.5) noise. All three weight vectors and the cap moved: MIX_T went from (0.18, 0.368, 0.452) to (1, 0, 0).

C3 (CONCERN, test quality): `test_training_never_sees_held_data` (test_campaign_e31c.py:123-127) only calls `fit_fold_weights(_toy_training())` twice. It is tautological and does not exercise the held path. The witness above covers that path.

## 4. Protocol and code agreement

The following agree exactly across FREEZE, e31c_ambiguity.py and score_e31c.py:
- **Conditions:** SPIKE 4, SHIFT 1, SCALE 3. Family E = (CLEAN, SLOT_SPIKE, SHIFT, SCALE3). COORD_SPIKE is descriptive only. Variants are averaged per session.
- **Arms:** A0 = (POP, PERSONAL, FIXED_SHRINK, TRIM1). FIXED_SHRINK = (½, ½, 0), identical to E30C's `prior + 0.5(pers - prior)`.
- **Training optimisation:**
  - SHRINK_T is on the face {POP, PERSONAL}. MIX_T is on the full simplex and includes the SHRINK_T solution. CLEAN_FIT minimises clean risk with no constraint.
  - SELECTED is the lowest training max regret among A0 arms under the cap, with ties broken in A0 order.
  - TIE 1e-6 on R̂_CLEAN. Cap R̂_CLEAN(PERSONAL) + 0.0025. Grid 0.01, refined to 0.001 within ±0.02.
- **Endpoints:** clean margin 0.005 on the one-sided upper (q .95). Practical margin 0.20 × MR(SHRINK_T) on the point estimate. Bootstrap 2000 draws, seed 20261231. MIN_SESSIONS 30. Decision ladder rules 1-6 identical, with the TRIM1 threshold > 1e-9.
- **Secondary labels and predictions:** secondary labels identical. P1 open interval (0.3, 0.9); P2 lower bound > 0; P3 worst condition in {SHIFT, SCALE3}; P4 point estimate ≥ 0; P5 `2*trim_used >= len(folds)`.
- **Scorer:** `FROZEN` equals `A.frozen()` (also asserted in the test). The scorer's `derive_labels` is a line-by-line copy of `labels`.

No mismatch found.

- C4 (CONCERN, wording): §1 asks "at a matched clean cost". The implementation matches the training clean budget: SHRINK_T and MIX_T share the cap. Held clean cost is not matched or tested between MIX_T and SHRINK_T; the only held safeguard is MIX_T vs PERSONAL. There is no `CLEAN_MIX_T_minus_SHRINK_T` contrast. A positive Δ could partly reflect MIX_T sitting at a different held clean cost. This should be stated in the write-up; there is no code change.
- C5 (CONCERN, edge): rule 2's practical margin `d >= 0.20*MR(SHRINK_T)` stops being a margin if MR(SHRINK_T) ≤ 0, i.e. SHRINK_T is at least as good as the best A0 arm in every condition. In that case any `d >= negative` passes. This is unlikely given E30C (SHRINK_T's CLEAN regret vs PERSONAL is expected ≥ 0) but not excluded. Minimal fix if desired: `d >= PRACTICAL_REL * max(mr["SHRINK_T"], 0)`, together with a positivity requirement. Otherwise record it as a caveat.

## 5. Physical-slot semantics

Adversarial matrix (units.py):
- Row 0 is all NaN; the slot row 1 observes 3 coordinates; row 2 is full; row 3 is partial; row 4 is empty.
- `SLOT_SPIKE_±` changed exactly 3 cells, all in row 1, by exactly ±4. The NaN pattern was identical and the input was not mutated.
- `slot_accounting` matched hand values: valid 3, slot_row 1, affected 3, unavailable-on-slot-but-observed-elsewhere 7, with-support 10. COORD_SPIKE hit rows {1, 2}, as expected for E30C's per-coordinate rule.

Degenerate supports leave the input unchanged and report `slot_perturbed 0`, `slot_row -1`: a (0, J) matrix and a fully NaN (5, J) matrix.

2000 random masks with n = 0..5 rows gave 0 violations of:
- affected = number of changed cells;
- affected + unavailable = with_support;
- valid ≤ min(n, 5);
- NaN pattern preserved.

The fixture data are complete, so end-to-end slot accounting was trivial there (slot_row 0 in 60/60 sessions, unavailable 0). Missingness is covered only by these unit checks.

## 6. Score identity

3000 random sessions × 4 weight vectors = 12000 cases, covering:
- the vertices, (0.3, 0.5, 0.2) and a random Dirichlet mixture;
- ~1/3 of sessions with some NaN priors;
- every 5th session with one modality entirely without finite targets;
- mixed rule kinds normal/huber/laplace/zero.

`session_score(B, w@th, term_weights(B, isfinite(pr)))` versus `R30._session_scores(B, w@th)[0]`: max abs diff 6.66e-16, 0 NaN/finite mismatches.

The `ok_j` mask equals R30's implicit mask because a NaN prior gives a NaN estimate for every kind (checked for normal, huber, laplace and zero). In practice `rr.predict_rest` returns 0 for missing rest values, so priors are always finite.

## 7. Optimiser

Brute force (optim.py) on 5 nontrivial TrainingSets: heavy-tailed t(2) support, mixed rules, 15-40 sessions, n_sup 3 or 5, shift 0 to 1.

| seed | MIX_T obj − brute(0.002 full simplex) | SHRINK_T obj − brute(0.0005 edge) | CLEAN_FIT − min over 0.002 grid |
|---|---|---|---|
| 1 | −2.7e-06 | 0 | −7e-08 |
| 2 | −3.4e-06 | +1.4e-04 | −9e-09 |
| 3 | 0 | +1.8e-04 | 0 |
| 4 | +1.4e-04 | +2.0e-04 | −6e-08 |
| 5 | −4.4e-06 | 0 | −1.4e-06 |

In every case:
- the nesting objective(MIX_T) ≤ objective(SHRINK_T) held;
- the clean cap held for SHRINK_T and MIX_T;
- SHRINK_T had TRIM1 = 0.0 exactly;
- weights summed to 1 (max float error 2.2e-16 over the 0.001 grid);
- the fit was deterministic across repeats.

The residual gaps of ~1-2e-4 are grid resolution, as declared ("grid 0.01 refined to 0.001").

Degenerate cases:

| Case | Behaviour |
|---|---|
| Empty TrainingSet, all-NaN targets, all-NaN prior | raises `ValueError: not enough values to unpack`; the analysis ends `analysis_failed:ValueError` (fail-closed) |
| Infeasible cap | raises `RuntimeError: no feasible weight on the grid` |
| Single session | returns PERSONAL |
| All-empty support (all arms identical) | returns SHRINK_T = MIX_T = PERSONAL; SELECTED = POP by tie order |

C6 (CONCERN, low): the empty-TrainingSet failure is an opaque unpacking error, not an explicit guard. It is fail-closed, but it would waste the single run if a training half produced no sessions. E30C's analogous cross-fitted training sessions were 79-85 per fold on the mount, so the risk is low.

## 8. Bootstrap

boot.py builds 60 synthetic session records in which SHRINK_T's worst condition is near-tied, and re-implements the bootstrap independently with the same RNG stream.
- Both CIs reproduce bit-for-bit: Δ CI [−0.0244019, 0.0060535]; clean up95 0.0212494.
- The worst condition of SHRINK_T changed across draws: SHIFT 1434, SCALE3 566.
- The A0 reference arm tuple per condition took 11 distinct values across draws.

So the condition means, the A0 minimum and both maxima are recomputed in every draw (`max_regret(SF, i)`, e31c_ambiguity.py:360-361). Resampling is `rng.integers(0, n, n)` over session records. The code enforces one held Day-2 session per participant (line 304), so this is participant resampling, not query resampling.

## 9. Scorer fail-closed behaviour (fixture bundle from my own `campaign_e31c.run(..., mounted=False)`)

The untouched baseline was `scored`, label `max_regret_difference_inconclusive`.

Each mutation was resealed with `_seal` unless noted, so that only content checks are tested. 57 cases (adversarial.log): 43 caught, 12 genuine silent passes, and 2 no-ops that scored as expected (the no-op control and the mislabelled "Infinity literal in parity" case).

**Caught (43):**
- **Booleans and non-finite values:**
  - Boolean parity (True and False), Boolean MAE, Boolean weight.
  - NaN and Infinity literals are refused by the strict JSON loader.
  - Parity null (`_json_safe` turns NaN into null) is rejected.
- **Intervals:**
  - lower > upper on a max-regret contrast;
  - mean outside a clean-contrast interval;
  - one-sided upper outside [lo, hi].
- **Structure:**
  - missing or extra arm, missing pool, missing or extra contrast;
  - missing max_regret arm;
  - worst_condition tampered.
- **Fold weights:**
  - weights summing to 1.01, a negative weight, an extra weight key;
  - SHRINK_T with TRIM1 = 0.05 (sum kept at 1);
  - three folds, `selected_arm` outside A0.
- **Fabricated decisions:** fabricated primary label, secondary label, prediction P3, extra prediction key.
- **Frozen constants:**
  - altered on the sufficient path; extra frozen key;
  - on the insufficient path: eps_train altered, n_boot altered, sessions = 200.
- **Slot accounting:** `nominal_clips` wrong.
- **Binding and bundle:**
  - mounted mode without revision or provenance;
  - job_status not completed;
  - eye violations = 1 and = false;
  - bundle hash mismatch (no reseal);
  - extra file listed in SHA256SUMS;
  - duplicate JSON key;
  - contract version, protocol hash or code_files changed.

**Pass silently (12):**
- C1 (CONCERN, scorer: protocol rule not enforced):
  - (a) The sufficient path is accepted with `sessions = 5`. The scorer never checks `sessions >= 30` when `insufficient_sessions` is False.
  - (b) On the insufficient path, `sessions` missing, `true` or `30.0` is accepted, because `(RC.exact_int(...) or 0) >= 30` treats non-int as 0.
  - Minimal fix in `score()` / `_content`: require `n = RC.exact_int(a.get("sessions"))` to be not None. On the insufficient path, require `n < FROZEN["min_sessions"]`. On the sufficient path, require `n >= FROZEN["min_sessions"]`. Optionally also require `n == sum(f["held_sessions"])`.
- C2 (CONCERN, scorer: slot accounting partially checked): these pass:
  - `slot_row_counts` not summing to `sessions` (the field is never validated);
  - `physically_perturbed_slots` > `valid_clips` (valid_clips = 0 accepted);
  - `unavailable_on_slot_but_observed_elsewhere` = 10^6.
  - Minimal fix: add `perturbed <= valid_clips`, `affected + unavailable == coordinate_sessions_with_support`, and `slot_row_counts` keys {"-1".."4"} with exact ints summing to n, where count["-1"] == n − perturbed. The first two identities were verified as invariants in section 5.
- C7 (CONCERN, inherent; no fix proposed): descriptive or secondary fields are not re-derivable from the receipt and pass when tampered: `participant_oracle_regret`, `queries`, `degradation`, `meta.folds[*].training_max_regret`. An extra unlisted file in the bundle directory is also accepted; only listed files are verified.

**No-op cases (2):** the no-op control, and my case "Infinity literal in parity", which set 0.0 by mistake. The genuine raw-Infinity case is the one caught above.

For mounted receipts, every content gap above requires forging bytes that also match the organizer-retrieved provenance envelope. They are defence-in-depth gaps, not a path for a genuine run to produce a wrong label.

## 10. Route patch

`dispatch/route_e31c.patch` changes exactly one line:
- before: `from physiotrust.cloud import process as run_mounted_study`
- after: `from physiotrust.campaign_e31c import process as run_mounted_study`

The patch was applied to `git show 42ab32d:process.py` (blob 99297dc0, equal to `origin/main:process.py`) in a scratch repo.
- `git apply --check` exited 0. The LF-insensitive diff shows only line 41.
- The scratch copy was rewritten with CRLF because of the global `core.autocrlf=true`. That is a property of my scratch repo, not of the patch.
- The comment above the import still describes the E3-E5 hand-in route. This is cosmetic.
- `campaign_e31c.process(data_dir, out_dir)` calls `run(..., mounted=True)`, which requires `root == cloud.MOUNT == /data`.

## 11. Receipt privacy

I scanned my fixture receipt:
- **Lists:** the only lists are the six 2-element `ci95` lists, `frozen.a0` and `frozen.family` (4 each), and `coverage_audit/by_day/2/cohorts` (2). None has length ≥ 10.
- **Identifiers:**
  - No `\bP[0-9]+\b` pattern (also enforced by `cloud._write`). The prediction keys `P1_…` do not match because `_` is a word character.
  - The only occurrence of "participant" is the key `participant_oracle_regret`.
  - No pid fields. Cohort evidence holds counts only (`masked_recorded_codes_excluded = len(masked)`).
- **Per-session data:** none exported. Fold entries hold counts, weights, cap, selected arm and training max regret. `query_key_sha256` is a single hash, the same practice as E19/E30C.

## 12. Other scientific and operational observations

- C8 (CONCERN, runtime margin): this machine was shared with two other jobs while profiling.
  - On the fixture, E31C `session_records` took 466 s against E30C's 240 s (×1.94).
  - A realistic-size TrainingSet (82 sessions × 38 queries, 24.9k clean cells) took 81 s per fold for `fit_fold_weights`. On the fixture the grid cost was negligible.
  - Estimate on the mount: E30C analysis 122 s × 1.94 ≈ 240 s, plus grid solves ≈ 4 × 81 s ≈ 325 s, giving ≈ 560 s against `analysis_seconds` 1500.
  - The margin is about 2.7×. Acceptable, but it is an estimate, not a measurement on the mount.
- C9 (note): the scorer is not hash-bound in the receipt (see section 2), the same as E30C.
- Expected outcome (already stated in FREEZE §6):
  - E30C showed POP is unaffected by SHIFT/SCALE3, so max regret of the capped arms will be driven by the coherent conditions, where TRIM1 cannot help.
  - Labels 1, 5 or 6 are the most likely outcome. This is not misleading as long as it is reported as declared.
  - The population is exposed (E30C seen), so the result is explanatory only, as declared.
- I found no label that cannot occur. All six primary labels are reachable (the decision-ladder test exercises all six), and the secondary labels are symmetric.
- On the fixture, MIX_T put positive TRIM1 weight in 2 of 4 folds, so the run reached rule 6 through the TRIM1 path.

## Approval needed

Owner decision:
- either apply the minimal scorer fixes C1 and C2 (scorer-only; they change the revision and require a re-check of the new SHA);
- or accept them as documented defence-in-depth gaps and run at 42ab32d.

Dispatch itself stays blocked by the governance conditions in FREEZE §7, none of which this review can verify: key rotation, organizer permission, an empty queue and a single dispatch owner.
