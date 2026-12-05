# E26C feasibility decision (outcome-blind) and E27C successor

**Decision: `E26C_INFEASIBLE_ON_ACTUAL_CLIPS`.** E26C (candidate `6b1f1e8`, tree `65c147f`, protocol LF sha256
`f14de341…`) is preserved unchanged as a historical, unexecuted candidate. It was never dispatched and has no
mounted outcome. E27C is a new, pre-outcome campaign identifier; it is not a rewrite of the E26C freeze.

The independent referee's preliminary disposition, `NO_GO_PENDING_DURATION_FEASIBILITY`, is confirmed with actual
data.

## Evidence

Script: `duration_audit.py` (this directory), output `DURATION_AUDIT_E26.json`.

Command:

```
F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe research/arena/challenger_a/final/feasibility/duration_audit.py <local starter release>/sample DURATION_AUDIT_E26.json 8
```

Run facts: exit 0, 87 s wall time, 0 eye-access violations.

Scope:

- **Population:** the local organizer starter release. The pinned table hashes equal the audited release
  (`participants_train.csv` 07377e3e…, `labels_train.csv` c981a683…), and the pinned non-C1 policy
  `pinned_release_non_c1_v1` applies: 113 C1 recorded codes excluded; protection proof passed for 36 codes.
- **Available sessions:** 100 day-1 recordings (cohort 2: 68, cohort 4: 32). 260 eligible sessions are not
  in the local download; that includes all day-2 and day-3 sessions.
- **Trials:** 4,941 aligned trials. 1,509 label rows had no physical marker or metadata event; this is the same
  accounting as the mounted E24C run.
- **What was read:** annotation times, `onset_s`, `duration_s`, `trial_type`, `marker_id`, `media_file`, and the
  body channels within each crop. No rating value was used. The pre-existing eligibility filter only checks that a
  rating is present and in range, and rating fields were dropped immediately after inventory.
- **Output:** aggregates only, with no participant identifiers.

### Duration notions

| Notion | Result |
|---|---|
| A. Nominal stimulus duration | `videos/videos.csv` (34,388 bytes) exists in the gated HF release `HABSteam/multimodal-eeg-emotion` (metadata query only). It is **not** in the local starter download and was not downloaded, because B and C below decide feasibility. The stimulus folders (`videos/<theme>/`) are restricted stimulus files and were not touched. |
| B. Metadata-declared `duration_s` | 10.0 s for all 4,941 trials; source `protocol_csv` |
| C. Physical onset-to-end annotation | min 7.082 · p01 7.962 · p05 9.770 · p10 10.136 · median 10.254 · p90 10.342 · p95 10.363 · max 11.601 s |
| C − B | median +0.254 s; p05 −0.23 s; min −2.92 s (a few truncated clips) |
| Timing residual (BDF vs metadata onset) | within ±0.001 s for all trials |
| D. Usable crop | E26C rule D26 = min(C − 0.05, 120): **0 trials ≥ 12 s**. E20/E24C rule D20 = min(10, C − 0.05): median 10.0 s, p05 9.72 s, min 7.03 s |
| E. Modality-available duration | ECG and Resp median 10.20 s. EDA median 10.20 s, with p01 = 0 (channel missing or not readable for about 1–5% of trials) |
| F. Quality-valid on the D20 crop (existing static extractors) | ECG 0.982 · EDA 0.818 · Resp 1.000 · all three 0.800 |

The thresholded counts, the beat and breath counts per window, and the participant- and session-balanced support
are in `DURATION_AUDIT_E26.json`.

| Threshold on C − 0.05 | Eligible trials |
|---|---|
| ≥ 6 s | 4,941 |
| ≥ 8 s | 4,890 |
| ≥ 9 s | 4,806 |
| ≥ 9.5 s | 4,709 |
| ≥ 10 s | 4,505 |
| ≥ 12 s | **0** |
| ≥ 15, 20 or 30 s | 0 |

Under the E26C rule, participant-balanced and session-balanced support are both 0/100 participants. Pair support
is 0 of 75,065 candidate pairs (E24C rule, before tie exclusion). By cohort and day: cohort 2 day 1 max 10.33 s,
cohort 4 day 1 max 11.60 s.

### Physiological granularity on about 10 s (same detectors as the static extractor)

| Measure | Result |
|---|---|
| Beats per 10-s window | median 11 (p05 8, min 5) |
| Share of valid ECG windows with ≥ 2 beats in *every* bin | 2 halves 1.000 · 3 thirds 0.991 · 5 bins 0.257 · 6 bins 0.044 |
| Breath peaks per 10-s window | median 2 (p05 1, p01 0) |

**Implications.** E26C's six 1.6-s HR bins would have been physiologically meaningless even at 10 s. Per-bin
respiratory amplitude is not interpretable because the window holds incomplete cycles. EDA can carry 2-s bins:
it is densely sampled, and typical SCR onset latency is 1–3 s.

## Why the old tests did not catch it

The E26C synthetic generator set `e26_window_seconds = 30` and its extraction tests used clips of about 30 s;
the end-to-end test patched synthetic clips to 20 s. Those tests established software behaviour in a regime that
does not occur in HABS. Passing software tests is not real-data feasibility. E27C's tests use 10.0–10.25-s
windows, matching the audit.

## Legacy decision route in `campaign_e26c.py`

`campaign_e26c.decide` is the inherited E20 rule (T3 vs T2). It is **unreachable**:

- within the module, the only `decide(` calls are `E26C.decide(...)` (lines 151 and 224);
- no other module imports `campaign_e26c.decide`; `grep -rn campaign_e26c --include=*.py` finds only the E26C
  test, which uses `run` and `code_manifest`.

E27C's runner (`physiotrust/campaign_e27c.py`) is written clean, with no inherited decision function.

## Successor

`physiotrust/FREEZE_E27C.md`: same-horizon temporal physiology; arms T/S/O/P/P_DONOR; corrected pair-level support
gate; repaired donor control; two predeclared labels.
