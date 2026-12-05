# Independent audit of E24C (habs-evidence-auditor; read-only; 2026-12-05)

## Round 1, at cc69bd8

**Verdict:** **GO_TECHNICAL NOT GRANTED.**

- **Code:** no defect was found in the Part M analysis code. The information boundary was judged sound by
  inspection.
- **Freeze:** the code matches FREEZE_E24C: arms, constants, weights, bootstrap, donor control and decision rules.
- **Part L label:** independently re-derived as `inconclusive`.

The disposition column was written by the implementer, not the auditor.

| Finding | Severity | Disposition (implementer) |
|---|---|---|
| Deadline passed and AGENTS.md treats dispatch as blocked until the organizers confirm the key and repository | BLOCKER (dispatch) | Added to `DISPATCH_REQUEST_E24C.md` as a blocker; not dispatched |
| "Personal scale does nothing to ordering … theorem observed": B2 accuracy ≈ 0 holds by construction; the log-loss gain departs from H0 | MAJOR | `PART_L_DECISION.md`, the figure, the ledger and the matrix were rewritten |
| "~61%" is a point ratio; SCALE_SUP gives 45%; "indistinguishable" and "a tenth" overclaim | MAJOR | Now reported as 45–61% point ratios with no CI and not an attribution; wording fixed. The cc69bd8 commit message "scale explains ~61%" is superseded by this record (history is not rewritten) |
| "Pushed before the run" had no evidence | MAJOR | GitHub server push log: de45dc9 pushed at 10:25:29Z, run started at 10:25:40Z (`VERIFICATION_RECORD_cc69bd8.txt`). Exposure is still stated |
| Hash at revision, diff, and tests at a clean revision were unproven | MAJOR | Recorded in `VERIFICATION_RECORD_cc69bd8.txt`: hashes 048dbb1a… (de45dc9) and 6042691a… (cc69bd8); the diff is the PH rename plus appended mounted entry points only; 40 tests pass with exit 0 in a clean detached worktree |
| tie_inclusive_accuracy counts ties as 0, not the frozen 0.5 | MINOR | Erratum in the Part L decision with corrected values; dispatch disclosure |
| The freeze's fold text differs from the Part L frame | MINOR | Erratum |
| Coverage fields inert; device declared, not measured | MINOR | Dispatch disclosure |
| Wording ("bit-identical", "previous clip", +0.7 basis, unweighted availability, DD margin line) | MINOR | Fixed |
| P2 caveats and alternative explanations | MINOR | Added to the Part L limits |
| Scorer hardening (valid_draws, flag, minimum participants) | MINOR, optional | Not done |

## Round 2, at 1638ff81 (docs only)

**Auditor verdict, verbatim:** "GO_TECHNICAL for Part M candidate cc69bd8: GRANTED" (technical readiness only;
dispatch is not authorized).

**Basis:**

- The three facts are established. They were reported by the implementer, are consistent with every file the
  auditor read, and were not recomputed (no shell).

**Remaining minor items:** fixed after round 2.

- slope-drift labelling;
- 4-decimal figure labels;
- "or model misspecification";
- "conditional CI, exposed population";
- inspection versus execution wording;
- the device declaration;
- derivation versus software wording;
- the pre-dispatch check that physiotrust/ is unchanged at the route commit (step 0).

**Disclosed:** `X.FEATURES` and the mounted entry point were committed after the Part L outcome. They are the same
static set as E22/E23C and are fixed by the freeze's Section 3 frame.

**Process note:** the branch pushes (10:25:29Z, 10:35:49Z) were made under the owner's standing instruction in this
session ("u have all permission for everything"). No organizer dispatch was made.

## P0 referee audit of the Part M dispatch (2026-12-05, read-only independent auditor, same instance across rounds)

### Round 1 on `a4513d5`: **NOT_GRANTED**

**Blockers (all mechanical; no defect found in the frozen analysis code):**

1. No binding was recorded between `a4513d5` and `cc69bd8`.
2. The supplementary verifier could refuse a valid result (mean outside its percentile CI).
3. The procedure did not include the verifier.

**Wording findings:**

- the "conservative" direction claim holds for accuracy only;
- "previous retained row";
- the surrogate statistics were not reproducible.

**Fixes:** `5b59dcc`, which adds the dispatch commit X = `82b8c49` and `BINDING_RECORD_X.txt`.

### Round 2 on `5b59dcc` plus local X: **GO_TECHNICAL for dispatching X = `82b8c49`**

**Scope:** technical readiness only. This is not scientific confirmation and not authorization.

**Minor items:**

- **Verifier test:** rerun on committed bytes, with the verifier's sha256 recorded (`p0_audit/VERIFY_BUNDLE_TEST.txt`,
  second block: 5 tests OK, EXIT 0).
- **Rollback paragraph:** corrected.

**Outside GO_TECHNICAL (disclosed):**

- judging eligibility of post-30-Nov runs is unverified;
- the device is declared, not measured;
- the step-3 pre-flight checks must be done just before the push.
