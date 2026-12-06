# E25-B: what a fair comparison must hold (requirements note, 2026-12-06)

Neon owns E22-B and E25-B. This note was written **without** opening Neon's code, branches, hypotheses or results.
It states what any E25-B comparison has to satisfy before it can be cited next to the PhysioTrust evidence.

## Units, denominators and budgets
1. **One unit of analysis.** Every arm is scored on the same query keys, with the same targets, the same masks and
   the same normalisation (equal-modality normalised MAE or the declared decision endpoint). Report the key-set hash.
2. **One denominator.** Rates are per recorded ID (participant-balanced) for all arms, or per query for all arms;
   never mixed. Report the number of IDs and queries behind every rate.
3. **One budget definition.** "Budget" counts planned calibration slots before outcomes are seen. If an arm stops
   early, adds slots, or skips unusable clips, its realised slots are reported and charged against it.
4. **External budget enforcement.** The slot budget is enforced by the harness, not by the policy. A policy that
   can read more data than its budget allows is invalid regardless of its score.
5. **Matched comparisons.** Compare at matched realised budget (error) or matched error (budget), with the matching
   chosen on training-side data only. Do not report "fewer slots" without the error at those slots, and vice versa.

## References that must be present
- The fixed-budget M18 policy at the same realised budget (and at budget 0).
- A random-order acquisition control with the same realised budget.
- The best simple reference (equal-coordinate or equal-modality) where intervals or decisions are involved.

## Robustness that must be reported
- **Saturation:** results when the budget cap binds for most sessions (whether the policy still differs from fixed).
- **Missingness:** results with each modality removed, and with clips lost to quality, using the engine's fallback.
- Participant bootstrap intervals on paired differences; leave-one-cohort-out direction.

## Claims rules
- Data role stated (exposed development unless a population was untouched). No C1 reserve use.
- MILP or other optimisers are not promoted for sophistication: they must beat the fixed-budget M18 policy and the
  random-order control under the rules above.
- Guided acquisition previously failed in this project; a new acquisition claim needs its own frozen protocol.
