# FREEZE E20: temporal frontier (draft frozen 2026-12-03; not dispatched)

**Question:** does one higher-order temporal EEG family add information about **within-video individual arousal
responses** beyond context, static physiology and first-order temporal summaries?

- **How it differs:** this is a different estimand from the frozen no-go within-theme slope design.
- **Grounding:** it is motivated by the stimulus-confound and persistence literature (Gerster et al.; Guarino), not
  claimed as theirs.

## Stage 0 (on the mount, metadata only, before outcomes)

- **What it checks:** sampling rates, eye-free EEG channel set, units, trial alignment and the pre-rating window.
- **Further checks:** artifact flags and missingness.
- **Rule:** if valid extraction is not possible, **reject before outcomes**.

## Model ladder (regularized linear, training-fold-only transforms)

| Model | Features |
|---|---|
| T0 | context |
| T1 | + static EEG and peripheral features |
| T2 | + microstate occupancy, dwell and first-order transitions |
| **T3** | + **second-order transition surprisal** (conditional entropy of state t+1 given (t−1, t) minus given t) |

Microstate templates are fitted in training folds only.

## Primary endpoint

- **The statistic:** within-video pairwise ordering concordance between predicted and observed arousal among held-out
  viewers of the same video.
- **Rules:** ties excluded; each video weighted equally.
- **The split:** person-disjoint 5-fold, with the stimulus norm from training participants only.

## Primary contrast and advancement

- **The contrast:** T3 − T2.
- **Advancement:** the lower bound of a crossed participant × video bootstrap must exceed 0, and the mean ΔC must be
  ≥ 0.01.
- **Negative control:** a first-order Markov surrogate preserving the T2 transition matrix must **not** show the gain.
- **Minimum support:** at least 150 participants and 200 videos with valid T3 features.

## Exclusions and resources

- **Exclusions:** no rating-screen samples, no future-trial normalization, no pupil data, no cohort 1.
- **Resources:** one job, a 3,300 s budget. GPU only for batched state assignment, if profiled faster than CPU with
  parity.
