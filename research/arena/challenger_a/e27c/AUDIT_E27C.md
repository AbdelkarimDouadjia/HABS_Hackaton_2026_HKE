# E27C independent acceptance audit (exact revision 898ceeb)

**Auditor:** `habs-evidence-auditor`, a read-only subagent (Read, Grep and Glob only). It is separate from the
implementer. The audit ran on 2026-12-05. The first pass was cut off by a rate limit; the auditor then re-ran the
whole audit from the start.

**Verdict: GO_TECHNICAL for revision `898ceebdbd266c31214e078dd5cff7e328b8c564`.** No blocking issues.

This is technical clearance only. It is not a scientific result: no E27C outcome exists. It is not authorization to
dispatch.

## Items checked: all pass

1. The frozen protocol matches the code: constants, arm columns, contrasts, seeds, labels and gate values.
2. Information time, all verified:
   - the crop is [onset, onset+D);
   - the EDA filter is causal (`sosfilt` with a steady-state initial condition);
   - prefix features are recomputed, with a test;
   - ECG needs ≥ 2 beats in each half, and no HRV is computed;
   - respiration is a single whole-window excursion;
   - no rating is read in physiology;
   - zero-phase filtering is labelled "not streaming".
3. Eye safety: every read goes through the guarded reader. The scorer requires the eye-access violation count to be
   exactly the integer 0.
4. T matches E24C (a test checks agreement below 1e-12). The model has no intercept and is antisymmetric. Ties score
   0.5. Standardisation uses training rows only.
5. Support gate: outcome-blind and pair-level. A failed gate is scored as `structural_insufficient_support`, never as a
   negative result.
6. Donors: each comes strictly before its target, is usable, distinct, and neither a nor b. A witness test covers the
   old bug.
7. Scorer:
   - exact listing and hashes;
   - revision, pin, manifest and trusted provenance in mount mode;
   - re-derived support arithmetic and labels;
   - frozen draws and margin;
   - Boolean substitution rejected.
8. Campaign: no legacy decision route. Output is aggregates only. Device probe present; extraction-completeness gate.
9. Route patch: differs from the E26C route only in the module name; LF.
10. Feasibility evidence: outcome-blind, non-C1, aggregates only; the JSON and markdown agree.
11. No crash path on 10-s real clips; degenerate cases fail closed.

## Non-blocking issues (to disclose; the freeze is not edited)

| ID | Issue |
|---|---|
| m1 | The unchanged E20 pass in the same job reads EDA from 2 s before onset, for static columns that no E27C arm or gate uses. Report this as "no pre-onset sample enters any E27C feature, gate or arm", not "no pre-onset sample is read". |
| m2 | `_delta` maps non-finite values inside a valid block to 0 without counting them. |
| m3 | In the full population, P falls back to Δ = 0 for an invalid target block, while P_DONOR's donors are always valid. This makes the Q1 donor contrast conservative, not liberal. |
| m4 | The bin-0 slope uses a 39/40 interval factor. It is constant for every clip, so standardisation removes it. |
| m5 | Scorer hardening for a later revision: the log-loss CI bound of ±1; checking `pairs_total` against `candidate_pairs`; checking `l2_*` and `abstain_cost`. |
| m6 | The freeze says "< 1% outside" but the code accepts ≤ 1%. The theme-sensitivity seed (+7) is not in the freeze; it is descriptive only. |
| m7 | `process.py` would carry the E27C route. Restore the hand-in route afterwards (the planned revert does this). |
| m8 | Duration audit wall time: 87 s in the markdown against an internal timer of 81.1 s. The audit splits halves at d/2; E27C splits at a fixed 5 s. |
| m9 | An old E20 docstring says "streaming". Do not repeat it in E27C reports. |

## Not verified by the auditor (read-only)

- Hashes and test runs. These are implementer-reported in `BINDING_RECORD_X.txt`.
- Extraction time on the mount.
- Real E27C validity rates, so whether the gate passes is unknown.
- The organizer key or repository-move status.
- Whether December runs are eligible for judging.

## Dispatch status

**NOT DISPATCHED.** Every technical precondition is met. Still open: "Actual organizer permission" (mission
contract §26) and AGENTS.md's organizer confirmation of the repository move. No written organizer instruction allowing
post-30-November runs was found in the repository or in `docs/Hackathon_Guidelines.pdf`. The dispatch commit X
(`5b75090`) exists only locally and has not been pushed.
