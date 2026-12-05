# CHALLENGER_A negative and qualifying results

1. **The frozen primary gate failed:** the lower bound 0.0084 is at most 0.01, so the gain is unestablished at the
   frozen margin.
2. **Context adds nothing beyond calibration:** A2 − A1 is about 0.
3. **Attempt 1 stopped on its own frozen invariance guard** (`RUN_attempt1_guard_stop.txt`), before any outcome.
   - **Cause:** the test perturbed training participants, whose ratings legitimately feed the norms.
   - **Correction:** the test now perturbs only the held fold's own later ratings. Rerun once.
4. **The negative control passes:** the wrong-person offset gives 0.5026.
