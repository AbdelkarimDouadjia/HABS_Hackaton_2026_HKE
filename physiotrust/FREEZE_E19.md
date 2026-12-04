# FREEZE E19: assurance frontier (draft frozen 2026-12-03; not dispatched)

**Operational question (primary):** what does a guarantee that "at least 80% of a new session's declared queries are
jointly covered with probability ≥ 0.90" cost, in finite width and usability, on the E16 population?

## Stages

**A. Parity:**

- **Population:** the E16 population (109 Day-2 sessions, 4,195 queries, query key `85c7cded…`, verified in the
  receipt).
- **Arms:** CF, split SUB, legacy pooled and max-score.
- **Rule:** historical RNG and ranks, with **parity only**.
- **Records:** fold assignment, target masks, support histories and m_eff per coordinate.

**B. Exact hierarchical conformal prediction:**

- **What is known:** it is identical to legacy pooled on E16 cells (receipt arithmetic).
- **What it reports:** usability only (finite and infinite thresholds, refusal), on the same masks.
- **Rule:** no efficiency claim from infinite intervals.

**C. Fixed vs adaptive budget (secondary, exploratory):**

- **References:** fixed K = 5 and K = 10, against one FIT-selected causal stopping policy.
- **Causality:** the decision at k uses support 1..k only.
- **Horizon:** a common late-query horizon, t > 10.
- **Prior evidence:** the guided-acquisition negative result is preserved, and no solution of it is claimed.

**D. Fraction-of-session (primary):**

- **The score:** for each eligible session, T_i is the ⌈0.8 n_i⌉-th ordered joint max-score.
- **Calibration:** at 90% across exchangeable participant bags, with the same FIT-only predictor and score.
- **Comparator:** per-query max-score intervals inflated to the same target via a Bonferroni-type session bound.

**E. Selective risk:** feasibility only. Stage E reports nonvacuity, and no policy is selected on CAL.

## Acceptance (primary)

- **Validity:** the observed fraction of test sessions with at least 80% coverage has a participant-bootstrap lower
  bound ≥ 0.85.
- **Usability:** at least 70% of queries carry finite intervals.
- **Reporting:** widths are reported against Stage A CF.
- **Failure:** failing usability is a valid measured limitation, not a reason to retry.

## Exposure and resources

- **Exposure:** this is the 18th look at an exposed population, so the result is explanatory.
- **Resources:** one job, CPU (no GPU claim), at most 3,300 s.
- **Stop conditions:** a hash mismatch; any query-key mismatch in Stage A; m_eff < 9 in any coordinate (reported, not
  repaired).
