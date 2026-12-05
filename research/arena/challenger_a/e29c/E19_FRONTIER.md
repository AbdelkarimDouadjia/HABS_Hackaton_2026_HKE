# E19 assurance and acquisition frontier: exact values and what they do and do not support

**Source of every number:** `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` → `mounted_executions.E19` (git blob at HEAD
`09a75bd15fbfe53677ffaec37ec8db4a459b12e2`). The same values are mirrored in
`research/arena/challenger_a/final/jury/figures/FIGURE_VALUES.json`.

**Protocol:** `physiotrust/FREEZE_E19.md` (blob `ff2ff96961640f20ad722af58c634a446390bd9f`).

## Execution

| Item | Value |
|---|---|
| Workflow run | 47458157945 |
| Job | `<TEAM_KEY>--20261205T005920-9f83eb` (redacted) |
| Execution revision | `97fad349…` |
| Revert | `a95f388f…` |
| Device | `cpu` |
| Elapsed | 786.807 s |
| Receipt sha256 | `92d25af7…` |
| Status | scorer `scored`, trusted provenance verified, `primary_e19_status = session_fraction_accepted` |

The population was exposed (the 18th look in the E16 population; FREEZE_E19 says so), so these results are
explanatory.

## Exact values

| Quantity | Value | Stage |
|---|---|---|
| Sessions / queries | 109 / 4,195 (query key `85c7cded…`) | A (E16 parity) |
| Session fraction with ≥ 80% joint coverage | 0.908256880733945, participant-bootstrap 95% CI [0.8532110091743119, 0.9541284403669725] | D (primary) |
| Acceptance rule | CI lower bound ≥ 0.85: met (0.8532) | D |
| Finite-query availability | 1.0 (rule: ≥ 0.70) | D / E |
| Useful and covered (query-pooled) | 0.9079856972586412 (3,809 / 4,195) | E |
| Useful and covered (participant-balanced) | 0.9102367966955798 | E |
| Worst-modality coverage | 0.9409445527741173 | E |
| Width ratio vs Stage A CF | 2.3187448021862447 | E |
| Adaptive causal stopping: mean usable support | 7.440366972477064 clips | C (secondary, exploratory) |
| Fixed K = 10: mean usable support | 9.522935779816514 clips | C |
| Adaptive: late-query interval score (t > 10) | 7.1033621981478765 | C |
| **FIXED_K5**: late-query interval score | 8.392772001978825 | C |

## Derived, arithmetic only

- **Support saved vs fixed K10:** 1 − 7.4404/9.5229 = **21.87%** (2.08 fewer usable clips per session).
- **Late interval score, adaptive vs FIXED_K5:** 15.36% lower (7.1034 vs 8.3928).

## What this supports

1. **The primary assurance claim (Stage D).** On the exposed E16 population, a session-level guarantee ("≥ 80% of a
   session's queries jointly covered at 90%") was met by its frozen rule: the CI lower bound 0.8532 ≥ 0.85, and every
   query has a finite interval.
2. **The price of that guarantee.** Intervals are 2.32 times as wide as the per-coordinate cross-fitted intervals of
   Stage A. Assurance was bought with width; it did not come for free.

## What this does NOT support

- **Not equal-quality evidence.**
  - The −21.87% support figure compares adaptive with **FIXED_K10**.
  - The only interval-score comparison in the receipt is adaptive against **FIXED_K5**, not K10. The adaptive policy
    used *more* support than K5 (7.44 vs 5) and *less* than K10 (7.44 vs 9.52).
  - No source value says the adaptive policy reaches K10's interval quality.
  - So the true statement is: "the adaptive policy used 21.87% less support than K10 and had a lower late interval
    score than K5". It is **not** "the same quality for 21.87% less evidence".
- **No global Pareto claim.**
  - These are point estimates with no interval for the Stage C differences.
  - Stage C is secondary and exploratory: one FIT-selected policy, on an exposed population.
  - The campaign code emits a `pareto_dominated` flag (`physiotrust/campaign_e19.py:660`). The mounted receipt itself
    is not in this checkout, and the values file does not reproduce that flag, so nothing here relies on it. Point
    estimates could not establish dominance anyway.
- **The guided-acquisition negative result (A1) stands.** FREEZE_E19 Stage C says explicitly that it is preserved
  and not solved.
- **No CUDA claim.** The device is `cpu`.

## Link to E29C

- E19 measures the cost of *assurance* given the reference/support the pipeline collects.
- E29C (synthetic) asks what happens when that reference is corrupted.
- Taken together: adaptive stopping trims support. Each support clip removed raises the weight of any single corrupted
  reference clip in the shrunk mean, sum/(n + 5). E29C W3 shows that the mean-based PERSONAL arm is the one harmed by
  sparse high-amplitude artefacts.
- An adaptive policy built on fewer clips therefore leans more on upstream quality masks. This is a design implication,
  not a measured effect.
