# E28C independent acceptance audit (candidate cbd6f04)

**Auditor:** `habs-evidence-auditor`, a read-only subagent separate from the implementer. Run on 2026-12-05.

**Verdict:** GO_TECHNICAL_WITH_DISCLOSURES. No technical blocker was found. This is technical clearance only; it is
not authorization to dispatch.

## Checklist

Passed:

- protocol/code agreement;
- nested isolation (outer fold k never reaches coefficients, rates or choices);
- information-time contract;
- comparators (ORACLE never enters a label);
- inference;
- campaign (E27C extractor unchanged, aggregates only);
- strict scorer;
- mount-scale estimate;
- route patch (differs from E27C only by module name).

Partial:

- the A1 distinction (M1);
- tests (m6, m7).

## Recommended before freezing the run revision (protocol edit, then re-pin and short re-audit)

- **M1:** FREEZE §2 misdescribes A1. A1's endpoint was the MAE of physiological response coordinates, not
  calibrated ratings. A1 already had a matched-random comparator and an oracle arm. What is new in E28C: the learned
  value ranking, the per-query choice between P and T, and the decision-loss endpoint.
- **M2:** add a reachability rule. If the ORACLE reduction is below the 0.005 margin, report the primary label as
  "not testable at margin" rather than "excluded".

## Disclosures

- **m1:** E27C's 2.22% are sign reversals of p, not act/abstain decision differences.
- **m2:** rate matching uses raw counts including ties; the comparators' weighted use rates are not reported.
- **m3:** a text slip: `history` is used only by ACQUIRE.
- **m4:** RANDOM_* report decision loss only; the participant-balanced figure equals the participant-weighted one.
- **m5:** scorer hardening for later (fold count, row totals, betas present, acquire accounting, theme draws).
- **m6:** the scientific path is tested on synthetic frames and on a graft into the raw-fixture receipt, not on a
  frame built from extracted trials end to end.
- **m7:** the isolation test checks `beta_use` only.
- **m8:** a reproduction mismatch would not block scoring; it must be disclosed prominently.
- **m9:** inner models use 3/5 of the data versus 4/5 outer; USE is retrospective conditional; a negative applies
  only to this linear value model.
- **m10:** the population has already been seen, so any label is explanatory only.
- **m11:** governance: replacement team key, deadline and eligibility unverified; restore main after any dispatch.

## Not verified by the auditor

Revision binding, hashes, test results, runtime, and organizer key or eligibility status.

## Dispatch status

**NOT DISPATCHED.** The local dispatch commit `b0f0f82` exists and has not been pushed. It must be rebuilt after the
M1/M2 protocol edit.
