# Pre-registration: pre-query reliability intervals around M18 on the full non-C1 data

Written 2026-11-24, before any H100 run of this code. The rules below are mechanical and applied by
`score_reliability.py`.

## Role and disclosure

- **Sixth look** at the non-C1 H100 data, which has been examined five times before (M5, M7, M10, M13, cross-visit
  rest). This is a **new endpoint**: interval validity, session ranking and acquisition value. It has never been
  computed on these data.
- **Local results seen first.** The design and the expected direction were shaped by an exploratory local study on C2
  Day 2 (32 IDs), whose results are known:
  - valid intervals, 7–10% sharper than global ones;
  - selective AURC 22% below random;
  - no acquisition value;
  - a plain support-magnitude scale as good as leave-one-out.
- **No status change.** No point predictor can become champion through this run. M7 stays the retained champion and
  M13 the lowest measured legacy and no-eye error.
- **M18 (eye-free penalty selection) is included.** It is the point predictor of the new stages. The run also reports
  M18 in every existing gating cell, as a validity check of the eye-free selection, not as a challenger.
  - Expectation: |M13 − M18| < 0.5% no-eye.
  - That contrast is reported, not gated.

## What runs

Two stages are appended after every existing stage of the H100 job (`runner.RELIABILITY_STAGES`, 900 s each). They
are excluded from the existing completion gates, so no earlier stage, budget or status can change.

- `reliability/pre_video/held_id/available`: **primary**.
- `reliability/pre_video/held_theme/available`: double-unseen; descriptive.

`reliability_intervals.evaluate` defines the method.

**Point prediction:** M18, recomputed exactly as `session_models.evaluate_folds`. Outer 4-fold recorded-ID split.

**Calibration (no held-ID access)**

- For each outer fold, the training IDs are split into 3 calibration folds (`reliability-cal`, seed 301121).
- M18 is refitted on two folds and predicts the third.
- Only permitted training stimuli are used, so in held_theme the held themes never enter calibration.

**Personal scale (pre-query, eye-free)**

- sigma_j = (sum over support clips s with order ≤ 5 of u_s,j + 5·tau_j) / (n_j + 5).
- u is the leave-one-support-clip-out error of M18.
- tau_j is the ID-balanced calibration MAE of coordinate j in that fold.

**Arms**

| Arm | Scale |
|---|---|
| PERSONAL | sigma as above |
| GLOBAL | sigma ≡ 1 |
| RAW | shrunk mean absolute support residual |
| SHUFFLED (control) | PERSONAL sigma cyclically deranged across held sessions, with the PERSONAL multiplier kept |

**Multipliers:** ID-cluster split-conformal multipliers, with weight 1/(N+1) per calibration ID, at levels 80% and
90%.

**Scoring**

- 10 non-eye coordinates. Coordinate → modality → query → ID aggregation.
- Budget 5 for intervals and selection.
- Acquisition compares budget 5 with budget 10 on the same queries.
- ID bootstrap: 4,000 draws, seed 301126.

## Validity (run invalid if any fails)

| Check | Condition |
|---|---|
| V1 code provenance | Every `code_sha256` entry equals the approved commit |
| V2 historical parity | Every M0–M17 value in every existing session node (MAE, ID CI, ID × clip CI, query hash, status) equals the cross-visit rest receipt (job `20261124T105022-374c19`, commit `3dd3c23`) |
| V3 internal M18 parity | The primary node's budget-5 no-eye MAE equals the M18 no-eye MAE of `session/pre_video/held_id/available` within 1e-12, and their query-key hashes are equal |
| V4 privacy | No `participant_id` and no rest feature keys in the receipt |
| V5 primary node | Status `scored`, at least 20 IDs, 0 conformal cap hits allowed or reported |

## Decision rules (primary node; fixed now)

| Rule | Condition |
|---|---|
| R1 validity | PERSONAL ID-balanced coverage ≥ nominal − 0.05 at 80% and 90% |
| R2 sharper | GLOBAL − PERSONAL interval score > 0 and ID-CI lower bound > 0, at both levels |
| R3 control | SHUFFLED − PERSONAL interval score > 0 and ID-CI lower bound > 0, at both levels |
| S1 selective | random AURC − PERSONAL AURC > 0 and ID-CI lower bound > 0 |
| S2 versus simple | RAW AURC − PERSONAL AURC > 0 and ID-CI lower bound > 0 |
| A1 acquisition | PERSONAL-guided value at rho = 0.5 > 0 and ID-CI lower bound > 0 |

Labels:

- **Replicates local reliability:** R1, R2, R3 and S1 all hold.
- **Guided acquisition helps:** A1 holds.
- **Hard is not fixable:** S1 holds and A1 fails.
- **Leave-one-out adds ranking value:** S2 holds. If it fails, "support magnitude suffices".
- Also reported: RAW − PERSONAL interval score at both levels, and the acquisition bound (upper CI limit).

**Double-unseen node:** the same quantities are reported with no labels.

## Limits

- Exposed population, so this is not independent confirmation.
- Coverage is marginal over exchangeable IDs. It is not guaranteed per ID or under shift.
- Calibration fits use about two thirds of the outer training IDs.
- Day-2 sessions are one per ID, so session ranking is ID ranking.
- "Extra clips" are early video clips (orders 6–10); real acquisition cost is not measured.
- A successful HABS workflow is not proof of CUDA use. Earlier analyses executed on CPU.
