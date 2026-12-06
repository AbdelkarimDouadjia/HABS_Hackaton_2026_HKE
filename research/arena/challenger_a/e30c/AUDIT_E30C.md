# E30C independent acceptance audit (candidate 87bea58)

**Auditor:** `habs-evidence-auditor`, a read-only subagent separate from the implementer. Run on 2026-12-06 against
the worktree files of commit `87bea5896f9774256a0e6f2db09fa3eba496fb2f`.

**Verdict:** GO_TECHNICAL. No technical blocker was found. This is technical clearance only; it is not
authorization to dispatch.

The audit was a code reading. The auditor ran no tests and computed no hashes. The implementer covered both
afterwards:

- The committed `FREEZE_E30C.md` blob has LF sha256 `dc70caa5…7d7f`, equal to the scorer pin.
- The full suite passed on files identical to 87bea58: 54 tests OK.
- The E30C suites passed again at the dispatch commit (see `BINDING_RECORD_X_E30C.txt`).

## Checklist

| # | Item | Verdict |
|---|---|---|
| 1 | Leakage: τ uses training-fold support widths only; held participants raise an error if present in training; the after-the-fact strongest robust comparator favours the comparator | PASS |
| 2 | Data role: exclusions, cohort-1 guard, masked codes and eye-free extraction match E19 line for line; receipt is aggregate-only | PASS |
| 3 | Constants and labels: module constants equal the scorer's `FROZEN`; label logic equals freeze §6–7 | PASS |
| 4 | Scorer: re-derives labels; contrast = MAE difference; frozen constants; comparator choice; exact SHA256SUMS; refuses fixture by default; E19 parity reported, non-blocking | PASS, with notes |
| 5 | PERSONAL equals the operational `apply_eb` estimator on CLEAN | PASS, with notes |
| 6 | Route patch changes only the `process.py` import | PASS |
| 7 | Wording: "explanatory, not independent confirmation"; "CPU only; no CUDA claim"; no emotion-decoding claim | PASS |

## Findings and how they are handled

The code is not changed for any of these: an edit would change the frozen revision and the pin.

| Rank | Finding | Handling |
|---|---|---|
| MAJOR (process) | The route patch moves the hand-in route; the date is past the reported 30 Nov deadline; the key status after the repository move is not organizer-confirmed | X goes to main only for the image build and is reverted right after, as for E27C and E28C. E30C is labelled **post-deadline research, not a hand-in result**. The key status is disclosed in `DISPATCH_AUTHORIZATION_E30C.md`. |
| MINOR | The scorer does not check lower ≤ mean ≤ upper for intervals | An extra post-hoc check on the retrieved receipt, reported separately from the frozen scorer verdict. |
| MINOR | A NaN parity value would be hidden by `max` | An extra post-hoc check: the parity value must be finite and ≤ 1e-9. |
| MINOR | τ is computed under half-sample models but applied under the full-training model | Disclosed as a limit in the decision record. |
| MINOR | F1 and F2 hold almost by design (0.95 quantile; a 4-unit spike) | Reported as sanity checks, not falsification evidence. |
| MINOR | The too-few-sessions path skips the frozen-constants check | Disclosed. Relevant only if that path occurs. |
| MINOR | The bootstrap is conditional on the fitted models and the comparator choice | Already disclosed. Kept next to every interval. |

Run-time risk: the auditor had no evidence that the analysis fits in its 1,500 s budget. E19's analysis stage took
635 s on the runner. A timeout produces a sealed `partial_stages` receipt, which is reported as such.
