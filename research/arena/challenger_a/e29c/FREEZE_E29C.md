# E29C freeze: reference integrity under deterministic synthetic interventions

Frozen on 2026-12-05 by Worker B (Claude, CHALLENGER_A), before any E29C code was written or run.
Branch `research/arena-claude-20261205`, HEAD `4712c234a65b6152be7cb90adc968a35616e5772`.

## Evidence class

Everything in E29C is a **deterministic SYNTHETIC intervention** on a simulated generative model. No participant data,
no organizer mount, no C1 reserve, no masked targets and no eye streams are read. E29C results are **not real-data
evidence**. They describe how *our implemented reference estimators* respond to known corruptions of the reference
(support) set. They show nothing about how often these corruptions happen in HABS recordings.

## Question

When the reference used to personalise a physiological feature is corrupted, which of our reference estimators keeps
the normalised task value close to its latent value? Which become worse than not personalising at all?

## Implementation under test (imported, not copied)

| Role | Function | File:line | Git blob at HEAD |
|---|---|---|---|
| PERSONAL (as implemented) | `correction(rows, residuals, missingness)`: per-coordinate support-residual sum / (n + 5) | `physiotrust/method/calibration.py:98` (return at :110) | `23a62948498c54dc0accc276f8dce328b68d9cd2` |
| ROBUST | `laplace_eb_1d(values, prior, lam)`: exact shrunk median (Laplace MAP) | `physiotrust/method/robust_rest_eb.py:44` | `35cf7d46063e7ca96ff1e31d4abb9b0ffe6931bb` |
| GLOBAL (population reference) | the population prediction `common()` alone, i.e. personal offset 0 (`correction` with zero support returns 0) | `physiotrust/method/calibration.py:28` | `23a62948…` |

Context:

- `physiotrust/method/calibration.py` is vendored from `research/h100/calibration.py` (blob `cc3afeca…`; the same
  `summed / (counts + 5.)` is at line 110).
- Residuals there are `outcome/scale − common prediction` (lines 130–133). They are in units of the training-population
  standard deviation, which is why the simulation uses unit noise.

## Arms (fixed before outcomes)

All arms are **location-only**, matching the pipeline: no implemented personal reference rescales.

| Arm | Offset estimate θ̂ per participant × coordinate |
|---|---|
| GLOBAL | 0 (population reference only) |
| PERSONAL | `calibration.correction` output, via its real DataFrame interface. `missingness=True` (available-case) is primary; `missingness=False` (strict complete-case) is used in W4b. |
| ROBUST | `laplace_eb_1d(r, prior=0.0, lam=4.0)` on that coordinate's finite reference values. λ = 4.0 is frozen as the curvature-matched analogue of κ = 5: the Laplace loss curvature per unit-normal sample is 2φ(0) ≈ 0.798, and 5 × 0.798 ≈ 4.0. |
| GATED | PERSONAL when two conditions hold, else GLOBAL (0). Decided per participant × coordinate from the reference alone. |

GATED conditions:

1. Finite reference support n ≥ N_MIN = 3.
2. Dispersion sanity: s_MAD = 1.4826·MAD ∈ [0.5, 2.0] × σ_pop (σ_pop = 1, the known training-population residual
   scale), **and** the tail check SD / s_MAD ≤ 1.5.

The median/MAD statistic is used as the robust location (ROBUST) and as GATED's dispersion sanity check. It is **not**
used as a rescaling, because the pipeline does not rescale.

## Generative model (simulated)

- P = 400 participants, J = 10 coordinates (as `calibration.OUTCOMES`), n_ref = 10 reference rows (the K10 budget),
  m = 20 task rows.
- True personal offset b_ij ~ N(0, τ²), τ = 0.6.
- Reference r_ijt = b_ij + ε, task x_ijk = b_ij + ε, ε ~ N(0, 1), independent.
- Normalised task value x − θ̂; its latent value x − b. The task noise is common to all arms, so the excess error is
  exactly θ̂ − b.

## Metrics

- **Primary:** RMSE over all participants × coordinates of (θ̂ − b) = RMSE of the normalised task mean minus its latent
  value.
- **Secondary (descriptive):** rank preservation, the Spearman ρ across participants between the normalised task mean
  x̄ − θ̂ and the latent x̄ − b, averaged over coordinates.
- **Monte Carlo uncertainty (descriptive):** participant bootstrap, 200 draws, seed 20261205, of RMSE(arm) − RMSE(GLOBAL)
  under each witness.

## Witnesses (interventions on the reference only; the task stays clean)

| ID | Intervention | Frozen expected failure signature |
|---|---|---|
| W0 CLEAN | none | PERSONAL, ROBUST and GATED all beat GLOBAL (expected RMSE ≈ 0.29 vs 0.60) |
| W1 LOCATION | every reference value + δ, δ = 1.0 (reference/task location mismatch, e.g. reference drift) | PERSONAL, ROBUST and GATED **fail** (worse than GLOBAL). Not detectable from the reference alone. |
| W2 SCALE | reference noise SD × 3 (noisy reference) | PERSONAL and ROBUST fail. GATED falls back and stays near GLOBAL. |
| W3 SPARSE | each reference value, with probability 0.10, + A, A = 8 (one-sided high-amplitude artefact) | PERSONAL fails. ROBUST robust or degraded. GATED protected by the tail check. |
| W4 CHANNEL-LOCAL | coordinate 0 only, for 30% of participants: reference + 3 | Per-coordinate estimators stay local: coordinates 1–9 are **bit-identical** to W0. PERSONAL and GATED fail on coordinate 0. |
| W4b CHANNEL-LOCAL MISSING | coordinate 0 set to NaN in 50% of reference rows (a channel flagged bad) | Available-case PERSONAL: coordinates 1–9 bit-identical to W0. Strict complete-case PERSONAL (`missingness=False`): rows lost on all coordinates, so coordinates 1–9 lose support (cross-channel coupling). |
| W5 DISTRIBUTION | reference noise = Exp(1) − 1 (mean 0, skewed; median −0.307); the task stays Gaussian | PERSONAL robust (mean unbiased). ROBUST degraded (median bias). |
| W6 SUPPORT | n_ref ∈ {0, 1, 2} | PERSONAL never worse than GLOBAL (shrinkage). n = 0 gives exactly GLOBAL. GATED = GLOBAL for n < 3. |

## Labels (per witness × arm; pass/fail rule fixed now)

Let E = RMSE(arm, witness), E0 = RMSE(arm, W0) and G = RMSE(GLOBAL, witness).

| Label | Rule |
|---|---|
| `harmful` | E > 1.05·G: the corrupted reference is worse than not personalising |
| `degraded` | not harmful, and E > 1.25·E0 |
| `robust` | otherwise |
| `reference_unused` | GLOBAL: the reference never enters, so it is invariant by construction |

- W4: labels are reported separately for coordinate 0 and for coordinates 1–9. The locality property passes when
  coordinates 1–9 are bit-identical to W0.
- W4b: locality is reported for both `missingness` settings.
- W6: E0 is the arm's W0 error. "degraded" there means less information, not harm; the key check is "not harmful".

A prediction that does not match its frozen signature is reported as a mismatch. It is never re-labelled.

## Seeds and determinism

- `numpy.random.default_rng(20261205 + 100·w)`, with w the witness index in the order above (W0 = 0 … W6 = 7; the W6
  sub-cases use seeds +1, +2 and +3).
- Every witness reuses W0's b, reference noise and task noise (common random numbers). The intervention draws use a
  separate stream: `default_rng(20261205 + 100·w + 50)`.

## Stopping rule

One run. No arm, constant or threshold is changed after results are seen. Any change would be a new, separately frozen
campaign.

## Out of scope

- Real-data endpoints. No bounded non-C1 local dataset role is used.
- Organizer-mount runs.
- Rescaling normalisation, which is not implemented in the pipeline.
