# E27C Part M decision (organizer mount, strict-scored)

## Result

**Frozen decision:**

| Question | Label | Population |
|---|---|---|
| Q1 | `same_horizon_physiology_gain_excluded` | full (operational) population, contrast P vs T |
| Q2 (headline) | `temporal_order_gain_excluded` | population u (both clips usable), contrast P vs O |

**What this means.** On the organizer mount, within the same ≤10-s observation horizon, physiology adds no ordering
gain of the predeclared size (1 percentage point, pt). This holds for physiology beyond the strongest personal-history
reference (Q1). It also holds for the *time order* of the same physiological values beyond their order-insensitive
(sorted) version (Q2). For both, the whole 95% interval lies below the +1 pt margin.

This is a well-supported negative result, not an underpowered null: the support gate passed, with 126,064 usable
temporal pairs (62.1%) and 183 participants.

## Scoring

`python -B -m physiotrust.verify.score_e27c e27c/mounted --revision 5b75090… --provenance e27c/TRUSTED_PROVENANCE_E27C.json`

- Result: `status: scored`, `problems: []`, `decision_class: scientific`, exit 0.
- Both labels re-derived by the scorer.
- `SHA256SUMS.txt` checked with `sha256sum -c`: both files OK.
- The code manifest at X re-derives to `c771bcd2…`, equal to the receipt's `code_sha256`.
- Protocol LF sha256 `bfe2b1b2…` equals the scorer pin.

## Matched comparison

**Data:**

- 14,557 rows; 203 participants; 322 sessions; 252 videos.
- 202,996 candidate pairs; 200,423 untied pairs in the full population; 124,491 in u.
- Row validity: EDA 0.691; ECG 0.931; respiration 1.000.
- Crop D: median 10.0 s, p05 9.43 s.

All values are differences in pairwise ordering accuracy. Intervals are 95%, from a crossed participant × video
bootstrap with 1,000 valid draws.

| Contrast | Population | Mean | 95% CI |
|---|---|---|---|
| P − T (temporal physiology beyond history) | full | −0.04 pt | [−0.37, +0.23] |
| S − T (static physiology beyond history) | full | −0.06 pt | [−0.31, +0.15] |
| P − P_DONOR (true clip vs donor clip) | full | +0.02 pt | [−0.33, +0.33] |
| P − O (time order beyond sorted bins) | u | +0.11 pt | [−0.31, +0.57] |
| P − S (temporal beyond static) | u | +0.08 pt | [−0.28, +0.44] |
| log-loss reduction, P vs T | full | −0.0011 | [−0.0041, +0.0006] |

Arm accuracies in the full population: T 0.7067, S 0.7061, O 0.7056, P 0.7063, P_DONOR 0.7061.

**Consistency with earlier campaigns.** This agrees with E24C, where static clip physiology beyond T gave −0.003 pt
[−0.207, +0.179]. It extends that result to within-window temporal structure.

## Execution

| Item | Value |
|---|---|
| Execution commit X | `5b75090` (parent `c879e9a`); physiotrust tree identical to frozen candidate `898ceeb` |
| Workflow run | 47565969898. Build 20:32:12–20:33:32 UTC; job 20:33:33–20:38:35 UTC; habs elapsed 0:04:51 |
| Receipt elapsed | 284 s |
| Extraction | 322 recordings, complete, 0 eye-access violations |
| Device | `cpu`. The probe saw an NVIDIA H100 NVL with CUDA visible, but computation ran on CPU. No CUDA benefit is claimed. |
| Team GPU-hours | 2.1 of 40 after the run |
| Main restored | revert commit `327ff80`; tree `031bd2a7…` equals the `c879e9a` tree; `process.py` blob `99297dc0…` restored |

## Limits

- **Population:** exposed, so the result is explanatory, not an independent confirmation.
- **Information time:** retrospective conditional pair predictions; not streaming causality.
- **Pre-onset reads:** no pre-onset sample enters any E27C feature, gate or arm (audit m1). The unchanged E20 pass in
  the same job reads EDA from 2 s before onset, for unused static columns.
- **Donor contrast (full population):** conservative under unmatched missingness (audit m3).
- **EDA validity:** 0.69, lower than the local audit's 0.82. The local audit used static-extractor rules on day-1
  sessions only.
- **Authorization:** organizer permission was asserted by the owner; the agent has not seen the document. Whether
  December results are eligible for judging is **unverified**.
