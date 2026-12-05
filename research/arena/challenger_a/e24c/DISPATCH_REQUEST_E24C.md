# E24C Part M: exact dispatch request (NOT dispatched)

**Status:** prepared for the neutral dispatch owner. **No organizer job has been started.**

**Why no job was started:** the mission requires:

- exact-revision owner approval;
- a single neutral dispatch owner;
- no overlapping organizer jobs, because another challenger is active.

Broad research permission does not replace these.

## Candidate

| Item | Value |
|---|---|
| Repository | AbdelkarimDouadjia/HABS_Hackaton_2026_HKE (private; checked 2026-12-05) |
| Candidate revision | `cc69bd8b5f1e3ede7779cf2af636e49943fd4c6d` (branch `research/arena-claude-20261205`) |
| Protocol | `physiotrust/FREEZE_E24C.md`, with naming-only Amendment A1. LF sha256 `6042691ac38dfd3b80e7c03a6b4a639cedb52505f6c9e5baa49827f342a867ac` |
| Code manifest (`campaign_e24c.code_manifest()`, equal to `score_e24c.manifest_at_revision(cc69bd8)`) | `6259d09d34ba851f71472e0809f85bbe47cd37e23d5c75b71988c90f673689f4` (68 files) |
| Entry point | `physiotrust.campaign_e24c.process`, via `dispatch/route_e24c.patch`, which changes one import line in `process.py` |
| Strict scorer | `physiotrust/verify/score_e24c.py`, revision `score_e24c/1`, pinned to `6042691a…` |

**Primary question:** does clip physiology improve scale-invariant individual ordering beyond REF + taste? The frozen
primary is PH1 − T.

## Data scope and runtime

**Data scope:**

- **Population:** the same organizer-mounted non-C1 population and the same gating as E20, E22 and E23C. This means
  the Stage-0 metadata gate, eye-free streaming extraction under `physiotrust/raw` guardrails and the mounted
  exclusion proof.
- **Outputs:** aggregate outputs only; `_write` refuses participant-code patterns.
- **Never used:** C1 reserve, masked targets and eye streams.

**Runtime and device:**

- **Expected device:** CPU. The analysis is ridge plus logistic models, and no GPU is required. Workflow success is not
  proof of GPU use, and the receipt declares "cpu": no device measurement is available.
- **Expected runtime:**
  - **Total job:** about 6–8 min, compared with about 6 min for E23C.
  - **Analysis stage:** estimated 2–5 min. For reference, the Part L labels analysis (382k pairs, 1,000 bootstrap
    draws, 100 control draws) took 88 s locally. Part M adds 2 × 6 × 5 ridge fits for the physiology scores.
  - **Budget plan:** analysis 1,500 s and wall 3,300 s.
- **Resources:** last-known quota is about 1.9 of 40 GPU-hours. This was not re-verified, because `habs status` needs
  the in-process credential.

## Blockers and disclosures (from independent audit, 2026-12-05)

**Blockers:**

- **Deadline:** AGENTS.md records a 30 Nov 2026 22:00 Paris deadline.
  - **Mitigating evidence:** E22 and E23C organizer jobs ran successfully on 5 December, and
    DISPATCH_AUTHORIZATION_AUDIT.md records a key bound to the canonical repository.
  - **Why it is still open:** a successful workflow does not establish that post-deadline runs are accepted for
    judging.
  - **Required:** written organizer confirmation that post-deadline organizer runs are permitted, and that the team key
    is valid for the canonical repository.
- **Device:** the receipt's `device` field is a declared "cpu", not a measurement.
- **Coverage fields:** the coverage fields `distinct_participants_scored`, `videos` and `themes` are inherited from
  E22/E23C and will read 0 for E24C. They are inert, and the scorer ignores them. The real counts are in
  `E24C.analysis.design`.
- **Tie-inclusive accuracy:** `tie_inclusive_accuracy` counts ties as 0, not the frozen 0.5 (see the Part L erratum).
  Not decision-bearing.
- **Route patch line endings:** on a Windows checkout with `core.autocrlf=true`, `dispatch/route_*.patch` files do not
  apply. Use the blob form in procedure step 2. The same cause fails historical test L (see `SUITE_RECORD_E24C.md`).

## Acceptance and authorization

**Independent technical acceptance:** the first audit at cc69bd8 returned **NOT GRANTED**.

- **Why:** three mechanical facts were unproven. No Part M analysis-code defect was found.
- **Since then:** the facts are now recorded in `VERIFICATION_RECORD_cc69bd8.txt`: protocol hash at revision, the
  de45dc9→cc69bd8 diff, and 40 tests passing with exit 0 in a clean worktree.
- **Next step:** re-audit for GO_TECHNICAL. See `AUDIT_E24C.md`.

**Authorization required (not present):** an explicit owner "yes" for **this exact revision**, `cc69bd8`, and a
confirmation that no other challenger job is queued or running.

## Procedure, if authorized

0. Record that `git diff --stat cc69bd8 <route-commit> -- physiotrust/` is empty, and that
   `campaign_e24c.code_manifest()` equals `6259d09d…` at the route commit.
1. Fast-forward `main` to the candidate, or merge the candidate into main without rewriting history.
2. Apply the route patch **from the committed blob**, not from a checked-out file:
   `git show <candidate>:dispatch/route_e24c.patch | git apply --index -`. Make that one route commit and push it.
   - **Why:** with `core.autocrlf=true` (this Windows host), checkout rewrites the `.patch` file to CRLF, and it then
     fails with "patch failed: process.py:38".
   - **Verified 2026-12-05:** in a clean detached worktree at `5656f7b`, the blob form applies, changes exactly one
     line (`physiotrust.campaign_e24c`), and its reverse restores the HEAD tree exactly.
3. Run `gh workflow run submit.yml --ref main` once.
4. After the build step, revert the route commit so `process.py` is byte-identical to `a03e78d`
   (blob sha256 `e519b229…`), and push the revert.
5. Retrieve the outputs with `habs get` (credential used in-process only, never printed).
6. Run `sha256sum -c SHA256SUMS.txt`.
7. Write the provenance envelope `TRUSTED_PROVENANCE_E24C.json` (run id, job id, execution revision = route commit,
   habs status) and obtain an independent GO_TECHNICAL on it.
8. Run:

   ```
   python -B -m physiotrust.verify.score_e24c <out>/physiotrust_e24c_study.json --sums <out>/SHA256SUMS.txt \
       --revision <route-commit-40-hex> --provenance <out>/TRUSTED_PROVENANCE_E24C.json
   ```

9. Report the actual device, the workflow id and the job id.

## Expected artifacts and rollback

**Expected artifacts:**

- `physiotrust_e24c_study.json`
- `PHYSIOTRUST_E24C_COVERAGE.json`
- `SHA256SUMS.txt`

**Rollback:** revert the route commit; no force-push. `main` then equals the candidate plus a revert, with
`process.py` identical to a03e78d. A failed job is preserved as a negative execution record and is not retried more
than once.
