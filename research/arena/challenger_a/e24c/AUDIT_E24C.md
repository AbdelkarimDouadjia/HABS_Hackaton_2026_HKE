# Independent audit of E24C (habs-evidence-auditor; read-only; 2026-12-05)

## Round 1, at cc69bd8

**Verdict:** **GO_TECHNICAL NOT GRANTED.**

- **Code:** no defect was found in the Part M analysis code. The information boundary was judged sound by
  inspection.
- **Freeze:** the code matches FREEZE_E24C: arms, constants, weights, bootstrap, donor control and decision rules.
- **Part L label:** independently re-derived as `inconclusive`.

| Finding | Severity | Disposition |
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

## Round 2

Requested after the corrections; see below.
