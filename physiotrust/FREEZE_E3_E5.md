# Frozen protocol: eye-free raw pathway, local mechanism check F1, cloud package E3–E5

Frozen on 2026-11-25. It was written before the F1 run below and before any cloud evaluation of E3–E5, and it is not
edited afterwards. Any later change is a dated addendum, and an addendum cannot change a rule for a result that has
already been seen.

## 0. Exposure disclosure

- **Exposed populations.** All authorized non-C1 populations have been examined before: the local C2 mount
  (32 recorded IDs, Day 2) and seven H100 looks at the non-C1 cohorts 2–5.
- **No independent holdout.** None of the results below is independent confirmation. Every result is labelled
  *exposed development*.
- **Prior observations.** The budget-5 reliability result on H100 (`20261125T065018-a0c31f`) and the local E2 budget
  curve were both seen before this protocol was written. The first-slot effect motivating E4 comes from E2 itself.
- **Protected data.** C1 candidate codes and organizer-masked rows stay excluded by the unchanged metadata policy
  (`cohort_filter.py`, pinned tables, frozen 36-code proof). No eye-tracking stream is read.

## 1. Eye-free raw pathway (definition)

The pathway consists of `physiotrust/raw/`, generated from `research/h100` at `56bb131` by
`physiotrust/tools/vendor_raw.py`, plus the hand-written `guard.py`.

**Guarantees enforced by tests:**

- Record maps are reduced to the EEG, ECG, GSR and Resp streams on parse.
- Every BDF reader is a `GuardedReader`. Any per-channel call outside those streams, or on an eye-labelled channel,
  raises an error and increments a violation counter.
- The extraction, rest and eligibility code contains no pupil or gaze logic.
- On synthetic recordings that carry eye channels, the eye-free fork gives the same non-eye features as the
  historical extractor. The fork gives the same output whether eye channels are present or absent.
- No module under `research.h100` is imported.

**Stated limit:** BDF interleaves all channels inside each record. MNE may buffer undecoded bytes of other channels
when it reads the requested EEG channels. Those bytes are never decoded or used.

**Population consequences, stated in advance:**

- **Available-case population:** the eye-free population can differ from the historical one only through extraction
  failures or timeouts that the gaze code caused. No row-level rule of the historical extractor depends on eye data.
- **Strict population:** the historical strict population is pupil-conditioned. The eye-free strict population is a
  different population, and the two are never compared.

## 2. F1 — local mechanism check of the one-slot effect (C2, exposed, exploratory)

**Data.** The same C2 cache as E2 (sha256 `181663717149…`), passed through `strip_eye`.

**Code.** `study.held`, `study.budget_nodes`, `study.one_slot_contrast`, `study.usable_support`,
`study.parity_node`.

**Prerequisite (correctness).** `study.budget_nodes` must reproduce `RESULTS_E1_E2.json` → E2 exactly. Otherwise F1 is
void.

**Parity method check.** `study.parity_node`, applied to the engine records, must equal the published summarizer
applied to the published held records. This uses `reliability_intervals.held_with_intervals` on the eye-containing
cache, compared key by key on `ids`, `queries`, `query_key_sha256`, `mae_no_eye_by_budget`, and the interval and
selective blocks. This validates the comparison that E3 will make on H100.

**Reported:**

- **F1a (usable observations):** the distribution of actual usable support observations per nominal budget. It
  includes the count of sessions with zero usable observations at one slot.
- **F1b (accuracy at one slot):** `one_slot_contrast`. The point-error difference between 1 slot and 0 slots is
  reported with its 90% ID-bootstrap interval and the margin δ = 0.01.
  - **Why δ = 0.01:** it is 1% of cold-start MAE. It is also smaller than every point-prediction step the project
    has reported as an advance (M7→M10: −0.0155 strict).
- **F1c (is the gain personal?):** at one slot, the wrong-person control (`shuffled-personal`: another session's
  scale) and the residual-only control (`raw-personal`), each with its ID interval. Both are read from the frozen
  summarizer.
- **F1d (where?):** the per-modality interval score at one slot, personal and global.

**Interpretation rules (fixed now):**

- **"Personal information carries the one-slot interval gain":** the shuffled-personal gain at 90% is above 0 and
  its 95% interval lies above 0.
- **"A simple support residual explains it":** the raw-personal 95% interval contains 0, or lies below 0.
- **"Accuracy unchanged at one slot":** equivalence within δ; a failed superiority test does not count as
  equivalence.

F1 has 32 IDs; its role is to fix the H100 E4 design, not to support a claim.

## 3. Cloud package (not dispatched; requires owner approval)

**Entry and run.**

- **Entry:** `process.py` → `physiotrust.cloud.process` on the organizer mount.
- **Exclusions:** cohort exclusion uses the unchanged `cohort_filter.mounted_exclusions`, run from the fork.
- **Inventory:** `prospective=True`, as historical. All days are extracted, as historical, because the historical
  reliability stage fitted on all days.
- **Seeds:** fixed and identical to the historical seeds.
- **Output:** aggregate only.

### E3 — clean raw execution and parity (primary, exact)

**Gate.** Total `eye_access_violations` = 0, and no extraction stage reads an eye stream.

**Parity hypothesis.** `study.parity_node` on the eye-free population equals the historical H100 receipt node
`reliability/pre_video/held_id/available`:

| Field | Required agreement |
|---|---|
| `ids` | equal (109) |
| `queries` | equal (4,195) |
| `query_key_sha256` | equal (`5f56efa2…`) |
| `mae_no_eye_by_budget` at budgets 0/3/5/10 | each within 1e-9 |
| 80% and 90% personal and global coverage and interval score | each within 1e-9 |

**Outcomes.**

- **Population matches but numbers differ:** E3 reports "population identical, numbers differ" with the differences.
- **Population differs:** E3 reports the counts and exclusion reasons on each side, and parity is "not assessable".
  It is not reported as a failure of the eye-free path.
- **Recording coverage:** reported by reason (failed, timed out, zero aligned, missing triplet) and by cohort
  (aggregate).

### E4 — reliability before accuracy (one primary contrast)

**Primary contrast.** `study.one_slot_contrast` on the eye-free held-ID population, with budgets matched within query.

**H4 is supported if both hold:**

1. **Accuracy:** the 90% interval of MAE(1) − MAE(0) lies inside (−0.01, +0.01).
2. **Reliability:** the global-minus-personal 90% interval score at 1 slot is above 0, and its 95% ID interval lies
   above 0.

Any other combination is reported as what it is, for example "both improve", "no reliability gain", or
"inconclusive".

**Secondary (descriptive, no claim without a CI):**

- `study.budget_nodes` at 0/1/3/5/10;
- actual usable support (`study.usable_support`);
- the frozen rules C/P/F per budget;
- modality blocks;
- the flag endpoint;
- the wrong-person and residual-only controls.

### E5 — leave-one-cohort-out

**Setup.** For each eligible cohort c, `study.loco(frame, c)` runs at budgets 0, 1, 5 and 10. The held cohort never
enters fitting, normalization, penalty selection or calibration.

**Size rule.** A held cohort with fewer than 8 evaluable IDs is reported as "insufficient" and is never pooled into
the result.

**Reported for each scored cohort:**

- **Cold start (budget 0):** observed global coverage at 80% and 90%.
- **Personal support (budget 5):** observed personal coverage; the global-minus-personal 90% interval-score gain with
  its ID interval; the AURC gain versus random.
- **Stimulus overlap:** the share of held queries whose video was seen in training.

**Decision.**

- **Calibration transfers:** in every scored cohort, personal and global coverage at budget 5 are at least
  nominal − 0.05, at both levels.
- **Personalization transfers:** in every scored cohort, the gain is above 0 and its ID interval lies above 0.

Results are reported per cohort. No exact coverage guarantee is claimed under cohort shift.

### E6 — reliability policy (secondary)

The policy is fixed in advance: flag a session when its personal score exceeds the 75th percentile of the calibration
sessions' scores. The endpoint is the existing flag endpoint at each budget. Error among unflagged sessions is not
reported as whole-population improvement. The tested uncertainty-guided acquisition remains unsupported, and the
engine says so.

### Runtime and acceptance

- **Wall budget:** 3,300 s hard wall.
  - Extraction: at most 1,500 s.
  - E3 and E4: one process, at most 900 s.
  - E5: one process, at most 900 s, run concurrently with E3/E4.
  - Finalization: 90 s.
- **Time-outs:** a stage that times out is reported as "time_budget_exceeded"; it is never a partial result.
- **Scorer:** `physiotrust/score_cloud.py` refuses the receipt when it is missing or malformed, or when any
  statistic is non-finite or a count is negative, before it applies the rules above.
- **Infrastructure:** a completed job is an infrastructure fact, not a scientific result.

---

## Addendum A1 — 2026-11-25 (after an independent audit; before any cloud evaluation)

No cloud evaluation has run. F1 had already run, so nothing below changes how F1 is reported, except where a rule
would have stated more than the data show (item 4).

1. **MNE removed from the eye-free path.**
   - **The problem:** the installed MNE converts every channel of each BDF data record to integers, eye channels
     included, before it keeps the EEG channels. Section 1's stated limit ("never decoded") was therefore wrong for
     that code path.
   - **The change:** the fork now reads EEG windows channel by channel through the guard (`guard.eeg_block`), and
     no MNE call remains.
   - **The limits now stated:**
     - the BDF header of all channels is parsed, because the format requires it;
     - the guard reads labels to recognize eye-labelled channels;
     - buffered I/O below the API can hold bytes of neighbouring channels, which this code never interprets.
   - **Measured effect on synthetic recordings:**
     - EEG features differ from the historical MNE path by at most 2.8e-13 (floating-point rounding);
     - all other features, rows and missing-value patterns are identical.
2. **E3 parity labels.**

   | Label | Condition |
   |---|---|
   | `identical` | population identical, and every compared number within 1e-9 (unchanged) |
   | `equivalent_within_reader_rounding` | population identical, every compared number within 1e-6, at least one beyond 1e-9 (new) |
   | `population_identical_numbers_differ` | population identical, a number beyond 1e-6 |
   | `population_differs_not_assessable` | population differs |

3. **Scorer hardening.**
   - The margin is fixed at 0.01 in the scorer. A receipt carrying another value is refused.
   - The receipt's protocol hash and whole-package code hash must equal those of the scoring checkout.
   - An E5 cohort node must have one of these statuses: `scored`, `insufficient_held_ids`, `training_refused`.
   - A scored cohort needs at least 8 IDs with finite budget-matched queries at each budget. `study.loco` and the
     scorer both check this.
   - E4 gains the label `reliability_gain_accuracy_worse`, for an interval gain with a 90% accuracy interval above 0.
   - `physiotrust.cloud.process` fails unless the job status is `completed`.
4. **F1 reporting correction.**
   - **The rule:** section 2's rule "a simple support residual explains it" would declare equivalence from a
     non-significant comparison, which is the fallacy the same section rules out for accuracy.
   - **How it is reported now:**
     - the residual-only control reads "not shown to differ";
     - the wrong-person control reads "a scale borrowed from another session scores worse".
   - **The numbers are unchanged.**
5. **Mount route.**
   - `process.py` routes the organizer mount to `physiotrust.cloud.process`.
   - The published test that pins the mount route (`research/h100/test_cohort_filter.py`) now pins the new route,
     with a comment. This is disclosed as a change to a historical file.
