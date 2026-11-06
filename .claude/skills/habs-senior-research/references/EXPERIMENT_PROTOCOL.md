# HABS experiment protocol, from Team 30 historical handoff (21 Nov 2026)

This is a design aid. Reopen primary code, split manifests, and original receipts before execution. Historical cloud numbers are inspected outcomes and MUST NOT be used to select a new model.

## Four workstreams

| Arm | CPU candidate | Fixed comparator | Primary concern |
|---|---|---|---|
| A | Common, full, frozen adaptive, full level + common change; optional dev-fold-selected small change factor | Same-key frozen adaptive | Level/change asymmetry and selection bias |
| B | Fixed residual mean, robust Huber/median, low-parameter empirical Bayes | Same-key baseline | Early-support noise, outliers, insufficient n |
| C | Reliability weight using only early-support availability/quality/dispersion | Same-key baseline plus quality-only control | Sensor-condition confounding and forbidden target-window quality |
| D | Read-only split, stimulus, chronology and feature-availability audit | Historical frozen splits/manifest | Leak-through ID, video, time, or normalization |

Never run A, B, or C against C1 protected reserve or the existing inspected cloud held grid as new selection data. A result on an already-inspected evaluation grid is exploratory even if it scores well.

## Mandatory metadata ledger

Record for each feature/row: cohort, recording code, session/day, canonical video, trial key, theme, target coordinate, modality, earliest availability, whether query target/window is used, split role, chronological support position, missingness and normalization-fit role. Ambiguous recorded-code links across cohorts are not biological identity.

## Information boundaries

**Conditional:** current post-video rating/quality can be covariates only when explicitly declared retrospective. Do not imply prospective inference.

**Pre-video:** only a priori video metadata, context available before start, and eligible earlier support. Forbid query rating, target-window physiology/quality, future duration, later session summary, and target-fitted normalization.

## Matched evaluation

Predeclare primary budget (historical alternatives 0/1/3/5/10 clips) and preserve exact eligibility. Use original scoring implementation for feature-standardized, equal-modality, recorded-ID-balanced physiological MAE; compute overall/levels/changes from the same raw matched grid. Forbid averaging published summary MAEs to produce a new score. Compute paired uncertainty at recorded-ID level; crossed ID/video where valid, and report influence of removing the strongest contributor.

Stop if leakage is found, a protected reserve is touched, missing arrays prevent replay, no independent holdout exists for a confirmation claim, or release deadline is endangered. With insufficient data, report the obstacle and request specific source artifacts rather than synthesizing trials.
