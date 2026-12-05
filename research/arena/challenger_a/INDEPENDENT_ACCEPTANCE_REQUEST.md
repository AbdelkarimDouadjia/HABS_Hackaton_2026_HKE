# Independent acceptance request (CHALLENGER_A)

**What the referee should verify:**

1. The protocol hash and the freeze commit predate the results.
2. Eligibility: set-equal to the pinned exclusion policy.
3. The pair rules match E20's `same_fold_concordance_and_crossed_inference`.
4. Information time: the offsets use only earlier same-session ratings, and the invariance test is run.
5. Negative control and held-theme sensitivity.
6. The frozen decision is kept, with no promotion from the mean alone.

**Inputs:** the source, `RESULTS.json`, `RUN.txt`, `RUN_attempt1_guard_stop.txt`.
