> Published copy of a note from the team's local research archive. Receipts and logs it names stay local (they are aggregate-only, but tied to restricted runs); their values appear in `../evidence.json` with the sha256 of each source file.

# E1 and E2 on local C2 (exploratory): the eye-free engine reproduces M18 exactly; one calibration clip already improved the intervals in this cohort

**Status:** frozen protocol `FREEZE.md` (sha `66f3e7f1…`) written before the run, then a single run.

| Item | Value |
|---|---|
| Results file | `RESULTS_E1_E2.json`, sha256 `d52683669b50638c0f306db971f91443b0d08539f659f35ba18bcc2ae6132f43` |
| Log | `run_local.log`, exit 0 |
| Run time | 422.5 s on CPU, BLAS threads 1 (original module 213.4 s, engine 178.7 s) |
| Code | Local worktree, branch `research/physiotrust-engine`, base `56bb131`, uncommitted. Engine fingerprint at the run: `f363988c…` (local pre-run record) |
| Data | C2 Day-2 cache (sha256 `18166371…0c18`): 32 IDs, 1,349 later-clip queries. Exposed development cohort, so all results are **exploratory**. No H100, C1 or masked data |

## E1: the eye-free engine is the published M18 path, bit for bit (PASS)

The engine never sees an eye column: all 24 were dropped before fitting. The published module ran on the full table.

| Check (32 held sessions, all common queries, 10 non-eye coordinates) | Max abs difference |
|---|---:|
| Query errors at budgets 0, 3, 5 and 10 | **0** |
| Leave-one-out and raw support diagnostics at budget 5 | **0** |
| Personal and raw scales at budget 5 | **0** |
| Conformal multipliers (personal, global, raw; 80% and 90%; every fold) | **0** |

- **Query sets:** 0 queries only in the original, 0 only in the engine. Sessions are identical (32 / 32).
- **Meaning:** on this cohort, removing eye data from every stage, as the organizers asked, changes nothing in M18's
  predictions or reliability.
- **Transfer of the H100 evidence:** the H100 budget-5 reliability evidence came from the published computation, and
  the engine is expected to match it there too. Identity on H100 is **untested**. In the published code a query or
  session counts as valid if any of the 12 targets is present, pupil included, so sessions valid only through pupil
  could enter calibrator training on H100. C2 had none.
  - What E1 shows is computational identity on C2 only.
  - It does not show that the engine would reproduce the *strict* historical benchmark. That population is defined
    with pupil availability; the engine uses the available-coordinate design.

## E2: reliability by calibration budget (held ID, available coordinates, no-eye)

Same 32 people and same 1,349 later clips (order > 10) at every budget. Budget matching removed 0 values.
Each calibration fold has 24 IDs. Cap hits: 0 at every budget.

| Nominal slots | Usable clips (mean) | Point MAE | Personal coverage 80 / 90 | Personal interval score vs one-size, 80 / 90 | Personal error–coverage area vs random | Flagged − unflagged MAE (normalized units, 95% CI) |
|---:|---:|---:|---|---|---|---|
| 0 | 0.00 | 1.1212 | 0.842 / 0.942 | 0 / 0 (identical by construction) | +0.3% (CI includes 0) | no session flagged |
| 1 | 0.94 | 1.1212 | 0.840 / 0.940 | **−3.2%** / **−6.4%** (CIs exclude 0) | **−18.4%** (CI excludes 0) | **+0.73** [0.24, 1.21] |
| 3 | 2.91 | 1.0917 | 0.836 / 0.937 | **−5.2%** / **−7.9%** (CIs exclude 0) | **−20.5%** (CI excludes 0) | **+0.56** [0.15, 0.97] |
| 5 | 4.78 | 1.0743 | 0.835 / 0.939 | **−6.9%** / **−10.1%** (CIs exclude 0) | **−22.4%** (CI excludes 0) | **+0.79** [0.42, 1.13] |
| 10 | 9.56 | 1.0659 | 0.832 / 0.938 | **−10.0%** / **−13.8%** (CIs exclude 0) | **−23.3%** (CI excludes 0) | **+0.85** [0.44, 1.22] |

- Negative interval-score and area values mean the personal intervals are better.
- The CIs are ID-bootstrap intervals on the absolute differences (`RESULTS_E1_E2.json`); the percentages are point
  estimates.
- **Ranking has a fold component:** multipliers differ by fold, so the pooled ranking includes a between-fold part. At
  budget 0 this alone produces the +0.3%.
- **JSON key:** in the E2 nodes, the key `mae_no_eye_by_budget["5"]` holds the budget-k value (the frozen summarizer's
  slot). `coverage_min_id` is a single-ID statistic; it stays in the local results file and is never published.
- The budget-5 row equals the earlier local reliability study exactly, as E1 requires.

**Frozen rules:**

| Budget | C (calibrated) | P (personal better) | F (flag works) | Capability |
|---|---|---|---|---|
| 0 | pass | cannot hold (no support) | fail (no information) | one-size intervals, no flag |
| 1 | pass | pass | pass | personal intervals and flag (local exploratory) |
| 3 | pass | pass | pass | personal intervals and flag (local exploratory) |
| 5 | pass | pass | pass | personal intervals and flag (H100 governs) |
| 10 | pass | pass | pass | personal intervals and flag (local exploratory) |

The engine's `capabilities.json` was regenerated from these results by `physiotrust/tools/capability_matrix.py`, applying
the frozen rule mechanically.

### What is new

1. **In this cohort, reliability information arrived before accuracy** (exploratory).
   - With one calibration clip the mean point error is MAE 1.121203, against 1.121201 with none. The robust EB rules
     shrink a single observation to the prior.
   - *Correction (2026-11-25):* the later frozen equivalence test (F1, `REL-C2-ONE-SLOT` in `../evidence.json`) did
     **not** show equivalence within ±0.01. The 90% interval runs from −0.0132 to +0.0137, so "unchanged" is not
     established.
   - Yet that one clip's residual already gives intervals with 3–6% better interval score.
   - It also ranks sessions by trust: the error–coverage area falls 18% below random, with Spearman 0.46 between the
     score and the session error.
   - If this replicates on a larger independent sample, a system could flag doubtful sessions after the first
     calibration clip, before personalization lowers the error. That is not shown yet.
2. **The flag separates sessions sharply.**
   - The engine's caution flag marks sessions above the 75th percentile of calibration-session scores. Flagged
     sessions have about twice the error of unflagged ones: 1.67 against 0.88 at budget 5, CI on the difference
     [0.42, 1.13].
   - That is a subset comparison, not an improvement for the whole population.
3. **The point estimates rise with calibration** (descriptive; the trend was a pre-stated expectation, not a tested
   rule, and the CIs overlap).
   - The interval-score gain rises from 3.2% / 6.4% at 1 slot to 10.0% / 13.8% at 10 slots.
   - Ranking improves from −18.4% to −23.3%.
   - Coverage stays at or above nominal at every budget.
4. **Which scale is best depends on budget** (descriptive, not a frozen rule):
   - At 3 slots the plain support magnitude (RAW) beats the leave-one-out scale: interval score 1.3% / 3.1% better
     for RAW, CIs excluding 0.
   - At 10 slots leave-one-out beats RAW: 1.1% / 1.9% better, CIs excluding 0.
   - At 1 and 5 slots neither is detectably better.
   - With few clips the leave-one-out error is mostly noise. This is consistent with the H100 budget-5 null (S2).

### Limits

- **Population:** 32 IDs from one cohort that has been used throughout development, so all of this is exploratory.
  Only budget 5 has a larger replication (H100, 109 IDs). That sample is 81% cohort 2 and probably includes these 32
  IDs, so it is not independent. On H100 the budget-5 effects were about half the C2 sizes, so the C2 effect sizes
  above are probably optimistic.
- **Caution flag:** its 75th-percentile threshold is tested only here (F_k). H100 tested the ranking (AURC), not this
  threshold.
- **E1 pass condition:** the frozen harness did not include `sessions_only_original` in the pass condition. It was 0,
  so the stricter condition also passes.
- **Coverage:** above nominal on C2 (about 0.84 / 0.94) because there are only 24 calibration IDs per fold, and the
  intervals are cross-fitted (`CONFORMAL_ASSUMPTIONS_AUDIT.md`). Coverage is marginal and per coordinate.
- **Session ranking:** one session per ID, so ranking sessions is ranking people. Flag shares are small (7–10 of 32 IDs).
- **Budgets:** nominal slots, not usable clips. The usable counts are reported in the table.
- **Not shown:** acquisition time savings, cross-cohort transfer, or any emotion-related quantity.
