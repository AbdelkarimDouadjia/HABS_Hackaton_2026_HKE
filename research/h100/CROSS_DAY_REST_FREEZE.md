# Pre-registered H100 mechanism test: does resting-state calibration transfer across visits?

Frozen 2026-11-24, before any outcome for the arms below. Base: public main `280faae` (M13 run, organizer job
`20261124T085221-5503c0`).

## Question

M13's same-session rest priors cut pre-video error by 7.0% with no video calibration (M11 → M13 at budget 0, primary
grid). Same-session rest shares two things with the later videos:

- **Person:** stable physiology or anatomy, i.e. trait.
- **Session:** sensor placement, respiration-belt gain, electrode impedance and same-day state, i.e. acquisition or
  state.

This test separates them. The rest models and EB rules fitted for M13 are applied to a **different rest input**: the
same person's rest from an earlier visit, or another person's rest. Nothing is refitted.

## Arms (pre-video gating cells only, same cells as M13; M0–M14 unchanged)

All three use M13's fitted rest models (`rest_m13`) and EB rules (`rules_m13`) from the same outer fold.

| Arm | Rest input at prediction time |
|---|---|
| **M15** (previous-visit rest) | The same participant's rest from their most recent **earlier** day in the mounted data (day index lower than the query session's). If that session does not exist, the arm falls back to no rest. |
| **M16** (other-person rest) | Rest of another held session in the same outer fold. Order: held sessions with all five matched rest features, sorted by `fraction(participant, seed, "cross-day-donor")`; the donor is the next session in cyclic order with a different participant. With no donor, the arm falls back to no rest. |
| **M17** (no rest) | Rest prior set to zero, so only the EB rule on support clips. |

Rest values are pre-video features of an earlier recording (M15) or of another person (M16). No outcome, rating or
quality value of any session is read. Day indices are taken as visit order, as in the dataset's file naming.

## Evaluation population

The **cross-day stratum** is the queries whose session:

1. has finite values for all five matched rest features (EEG relative 0–1, 2–2 and 1–3 bands, RR MAD, respiration
   log amplitude) in its own rest; and
2. has an earlier-day session of the same participant with all five finite.

Every arm is scored on exactly these queries, at every support budget. The node is
`budgets/<b>/cross_day` (overall), plus `budgets/<b>/cross_day_domains` (levels, EEG, ECG, Respiration, no_eye) at
budgets 0 and 5. Crossed ID x clip intervals are computed for overall at budgets 0 and 5.

## Contrasts and pre-registered classification

**Primary cell:** `held_id/strict`, cross-day stratum, **budget 0** (rest only, no video calibration).

**Replication:**

- `all_days_held_id/strict` at budget 0;
- both cells at budget 5.

| Effect | Contrast |
|---|---|
| E_same | M17 → M13 (same-session rest) |
| E_prev | M17 → M15 (previous-visit rest) |
| E_extra | M15 → M13 (session-specific extra) |
| E_donor | M17 → M16 (other-person rest) |

Retention is R = E_prev / E_same, a point estimate.

| Classification | Condition (mechanical, primary cell) |
|---|---|
| inconclusive (no effect) | E_same ID 95% lower bound <= 0, or fewer than 20 IDs in the stratum |
| not person-specific | E_donor > 0 (an other-person rest helps) |
| trait-dominant | E_prev lower bound > 0 and E_extra ID CI includes 0 |
| mixed | E_prev lower bound > 0 and E_extra lower bound > 0 |
| session-dominant | E_prev lower bound <= 0 and E_extra lower bound > 0 |
| inconclusive | any other pattern |

The conditions are evaluated in this order. Reported for every cell and budget: E_same, E_prev, E_extra, E_donor and
R, with ID CIs and IDs improved/worsened.

Per-modality retention at budget 0 (EEG, ECG, Respiration) is reported, not gated. The stated directional expectation
is that respiration retention is lower than EEG retention: belt gain is redone each session, while relative band power
is gain-invariant.

## Validity (checked first by `score_cross_day.py`; any failure means no conclusion and no rerun)

1. Every value of every arm in the M13 receipt (M0–M14, full) is identical to job `20261124T085221-5503c0`, in every
   gating cell, budget, domain and stratum it reports:
   - MAE and ID CI within 1e-12;
   - crossed CIs within atol 1e-10 and rtol 1e-9;
   - same query hashes.
2. The receipt's `code_sha256` equals the approved commit (`--revision`).
3. No `participant_id` key and no individual `rest_*` key in the receipt.
4. The cross-day node is scored in the primary cell at budgets 0 and 5, with every required contrast finite.

## Exposure

This is the **fifth look** at the same non-C1 H100 people. It is a mechanism test, not model selection:

- no arm can become champion or best measured;
- M13's status (lowest measured MAE, not adopted) and M7's status (retained champion) do not change.

The question and the arms were chosen after M13's results. The local C2 rest data cover Day 2 only, so this test has
never been run on real cross-day data. No protected C1 data and no masked targets are used.

Compute: prediction-time only. No new fits. Extra cost is in scoring only.
