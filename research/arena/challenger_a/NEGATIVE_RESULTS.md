# CHALLENGER_A negative and qualifying results

1. **The frozen primary gate failed:** the lower bound 0.0084 is at most 0.01, so the gain is unestablished at the
   frozen margin.
2. **Context adds nothing beyond calibration:** A2 − A1 is about 0.
3. **Attempt 1 stopped on its own frozen invariance guard** (`RUN_attempt1_guard_stop.txt`), before any outcome.
   - **Cause:** the test perturbed training participants, whose ratings legitimately feed the norms.
   - **Correction:** the test now perturbs only the held fold's own later ratings. Rerun once.
4. **The negative control passes:** the wrong-person offset gives 0.5026.

## E22 (mounted, organizer job `da8d0280…-d83571`)

5. **The primary is `inconclusive`:** T1C − T0C = −0.0086 [−0.0330, +0.0178]. The point estimate is negative,
   and the CI spans zero in both directions. Neither a gain nor its absence is established.
6. **The calibration gain is not significant on the mounted subset:** T0C − T0 = +0.031 [−0.012, +0.068], on 203 IDs
   and 61,256 pairs. That is about half the labels-only pairs.
7. **The wrong-person control passes on average (0.5066) under a 5-shift implementation, which deviates from the
   frozen all-shift rule; one shift reached 0.5317, with no CI.** Disclosed in
   `E22_DECISION.md`; the frozen label was kept.
8. **Process slip, local only and corrected before push:** the first route-revert command amended the route commit's
   message instead of reverting it. The commit was reset locally to `3fbf5cd`, reverted properly (`307d058`) and
   verified byte-identical before pushing. Nothing wrong reached the remote.
9. **The scorer did not implement Amendment A1.4's numeric Stage-0 threshold checks.** The thresholds were checked
   by hand: 203 ≥ 150 and 252 ≥ 200.
