# Full historical test suite: record (2026-12-05)

**Interpreter:** `F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe` (Python 3.12, Windows,
`core.autocrlf=true`).

**Command:** `python -B -m unittest discover -s physiotrust/tests -t .`

## Run 1: live `arena-claude` worktree (not a valid clean run)

**Timing:** started 10:10:19Z with HEAD `2e4b17e`; ended 12:04:21Z.

**Result:** **Ran 301 tests, FAILED (failures=4, errors=4, skipped=1), EXIT 1**, 6,823 s.

**Why the run is not clean:**

- **The tree changed during the run:** commits `de45dc9` and `cc69bd8` (new `physiotrust/*.py` files) were made in
  this worktree while it ran.
- **Effect on the scorers:** several historical scorers hash every `physiotrust/*.py` file both at import time
  (`expected_provenance()`) and again at scoring time. A mid-run file addition therefore produces
  `provenance_mismatch:code_sha256` or refused receipts.

**The 8 non-passing tests:**

- `test_cloud.Scorer`: `test_valid_receipt_scores_identical_parity`, `test_e4_labels`, `test_e5_rules` and
  `test_population_and_number_differences`;
- `test_campaign_e13.FixtureRun.test_scorer`;
- `test_campaign_e14` and `test_campaign_e15`: `EndToEnd.test_scorer_rederives_labels_and_refuses_tampering`;
- `test_empirical_closure_acceptance` test L (`test_L_process_py_dispatch_route_and_rollback`).

## Run 2: the 8 tests rerun in clean detached worktrees

The 8 tests above (11 test methods, because the whole `test_cloud.Scorer` class was rerun) were run in clean
detached worktrees at two revisions:

| Revision | Result |
|---|---|
| `2e4b17e` (pre-E24C base) | Ran 11, **FAILED (errors=1)**, EXIT 1; only test L fails |
| `5656f7b` (E24C head) | Ran 11, **FAILED (errors=1)**, EXIT 1; only test L fails |

**Conclusion:** the 7 scorer and campaign failures do not reproduce on a static tree at either revision. That is
consistent with the mid-run tree change.

## Test L root cause: checkout line endings, not code

**Mechanism:** `core.autocrlf=true` checks out `dispatch/route_e19.patch` and `route_e20.patch` with CRLF line
endings. `git apply --cached` against the LF `process.py` blob then fails with "patch failed: process.py:38".

**Fix check:** in the `5656f7b` scratch worktree, the two patch files were replaced with their committed blob bytes
(`git show HEAD:dispatch/<p>.patch`). Test L then gave **Ran 1 test, OK, EXIT 0** (331 s).

**Same hazard for E24C:** `route_e24c.patch` fails the same way from a Windows checkout. The blob form applies,
changes one line, and reverses to the exact HEAD tree. `DISPATCH_REQUEST_E24C.md` step 2 now uses the blob form.

## Run 3: single clean full run, `core.autocrlf=false`, byte-exact detached worktree at `6e06a1a`

**Revision:** `6e06a1a1d117dc8d711f03690e978115de8b88ee`.

**Timing:** started 2026-12-05T12:41:17Z; ended 14:11:42Z.

**Result:** **Ran 315 tests in 5,413 s: OK (skipped=1), EXIT 0.** The worktree was unchanged afterwards
(`git status` printed 0 lines).

**Count reconciliation:** run 1 discovered tests at `2e4b17e`, before the 14 E24C tests were committed. 301 + 14 = 315.

## Status

**The full historical suite passes at `6e06a1a` in a byte-exact checkout.** On a Windows `core.autocrlf=true`
checkout, test L fails because of patch-file line endings (see above). That is an environment condition, not a code
defect.

**Physiotrust code at this revision:** `6e06a1a` contains the same `physiotrust/` tree as `cc69bd8`, the Part M
candidate (`git diff --stat cc69bd8 6e06a1a -- physiotrust/` is empty).
