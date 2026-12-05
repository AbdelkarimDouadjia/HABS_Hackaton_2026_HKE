# FREEZE E25C: what individual-ordering information survives a fully rank-native pipeline? (labels part)

**Identifier:** E25C was reserved 2026-12-05; it is not used on the branch or on main.

**Code:** `research/arena/challenger_a/e25c/e25c_rank.py`, plus fixtures (`e25c_synth.py`) and tests
(`test_e25c.py`).

**Data:** the organizer-provided labels frame, exactly as in E23C and E24C Part L (`E23L.frame`).

**Exposure:** this population is **exposed**. E23C and E24C outcomes on it are known, so the result is
**explanatory, not confirmatory**. No C1, no masked targets and no physiology are used.

## 1. Question and estimand

**Principal question:** using only within-session rating *orders*, does a participant's own earlier ordinal theme
history change their predicted ordering of two later clips beyond a confidence-only (consistency) model?

**Principal estimand:** the participant-equal mean, over all eligible held pairs, of ordering accuracy (ties = 0.5)
for RT minus RC.

**Primary proper score:** the tie-split log loss (soft target 0.5 for ties).

## 2. Mathematical properties (proved here, tested in `test_e25c.py`)

**(M1) Full-pipeline invariance.**

- **What the pipeline reads:** session dense ranks, video and theme identities, positions and fold labels. Ratings
  enter only through `rankdata(r, "dense")` per session.
- **Invariance:** a strictly increasing map f_s applied to any session's ratings leaves its dense ranks unchanged. So
  every quantity is bit-identical: the BT fit, α̂, residuals, features, logistic fits and probabilities.
- **Scope:** this holds for training sessions, held support, held targets, and changes of target magnitude that keep
  order.
- **Weakly increasing maps:** these can merge ranks, so invariance holds only when no tie is created.
- **Tolerance:** none is needed, because ranks are integers.

**(M2) Consistency cannot reorder.**

- **The RC model:** logit = β_c·α̂_i·Δθ + β_p·Δpos, with α̂_i > 0.
- **Ordering:** for pairs where the position term does not compete, the predicted ordering equals sign(β_c·Δθ), for
  every α̂_i. RC differs from R0 in accuracy only through the relative weight of the shared position term.
- **Consequence:** a consistency (confidence) gain shows up in log loss, not in accuracy. That is why the primary
  estimand is the RT − RC ordering accuracy.

**(M3) Log-loss gain and information.**

- **Identity:** for the true conditional laws, E[−log p(Y|X)] − E[−log p(Y|X,Z)] = E[log p(Y|X,Z)/p(Y|X)] =
  I(Y;Z|X) ≥ 0.
- **For fitted models q:** the observed difference is
  I(Y;Z|X) − {E KL(p_{Y|X,Z} ‖ q_{X,Z}) − E KL(p_{Y|X} ‖ q_X)}.
- **Consequence:** the observed difference is **not** an unbiased CMI estimate. It is a lower bound only if the larger
  model is no more misspecified than the smaller one, which is unverifiable here.
- **How it is reported:** as an operational proper-score improvement, never as "information".

**(M4) Identifiability.**

- **Problem:** α_i (multiplicative confidence) and an unrestricted additive personal term g_i(a, b) are not separately
  identified.
- **Operational resolution in E25C:**
  - α̂ is fitted on **all** history pairs against the population worths;
  - g is restricted to a **theme-level** pooled per-clip residual, computed after α̂;
  - only 3 videos per theme exist, and repeated person × video cells are too few, so person × video interaction is
    not identifiable.

## 3. Representation and models (all fixed now)

**Outcome:** Y_ab = 1 if rank_a > rank_b, 0.5 for a tie, 0 otherwise, from within-session dense ranks.

**Population worths θ (R0):** Bradley–Terry with a shared position term.

- **Training input:** all within-session pairs of training participants, with tie-split targets.
- **Weights:** participant-equal (each participant's pairs sum to 1).
- **Parameterization:** θ_v = η_theme + δ_v, with ridge λ_video = λ_theme = 1. A video unseen in training gets its
  theme worth; an unseen theme gets 0.
- **Missing comparisons:** these are absent from the likelihood, never negative.
- **Disconnected graphs:** made estimable by the ridge.
- **Fitting:** L-BFGS. Training pairs use inner participant-cross-fitted θ (5 inner folds, seed 20261211 + fold),
  so a participant never informs their own worths.

**Personal consistency α̂ (Kaplan-Damary, Oz & Stern 2026 parameterization):**

- **Model:** logit P(j > k) = e^a·(θ_j − θ_k) + β_pos·Δpos over all history pairs (pos < c).
- **Weights:** 2/c per pair, so the total weight is about c − 1 clips, not c(c − 1)/2 pairs.
- **Prior:** a ~ N(0, 0.5²). Estimation is Fisher scoring (MAP), 15 iterations, warm-started.

**Personal ordinal theme history:**

- **Per-clip residual:** e_j = mean over history k ≠ j of [Y_jk − σ(α̂·Δθ_jk + β_pos·Δpos_jk)]. This is one value per
  clip, so the effective count is the number of clips.
- **Theme pooling:** τ_t = Σ_{j∈t} e_j / (n_t + 1).
- **Feature:** z_taste = τ_{theme(a)} − τ_{theme(b)}.

**Lag control:** the same pooling, using the residual of each history clip's nearest earlier different-theme clip.

**Arms** (antisymmetric logistic, no intercept, participant-equal weights, ties as y = 0.5):

| Arm | Features | Role |
|---|---|---|
| R0 | Δθ, Δpos | rank-native population reference |
| RC | α̂·Δθ, Δpos | consistency only (comparator) |
| RL | RC + z_lag | time-matched drift and carry-over control |
| **RT** | RC + z_taste | **candidate (the only new primary arm)** |

**Historical numerical references (matched keys, secondary):** E24C B0, REF and T from the frozen
`physiotrust.e24c_ordinal.build` on the same frame. They are re-fitted only because their held predictions were not
stored. Their pair set is identical.

## 4. Information-time contract

Every arm uses the following, and nothing else:

- training participants' orders;
- the held session's dense ranks among rows with pos < pos_a, plus video and theme identities and positions.

**Forbidden:** both target ratings and all intervening ratings.

**Instant:** the prediction could be issued before clip a is viewed. No physiology is used.

## 5. Population, pairs, weights and missingness

**Pairs:** within-session pairs with pos ≥ 10 (query), different themes, oriented a earlier.

**Ties:** ties (1.44%) are **included** in the primary loss and accuracy, with value 0.5.

**Weights:** participant-equal weights over all eligible held pairs.

**Missing history:** if a theme has no earlier clip, its τ is 0 through shrinkage. Nothing is imputed from outcomes.

**Folds:** person-disjoint outer folds from the E23C/E24C labels frame (sha256(pid) mod 5).

## 6. Uncertainty, margin and multiplicity

**Bootstrap:** crossed participant × video, 1,000 draws, seed 20261212. It is conditional on fitted predictions.

**Margin:** 0.01 ordering accuracy, the same as E24C.

**Multiplicity:** there is one primary contrast, RT − RC. Everything else is descriptive, with CIs and no
multiplicity claims.

## 7. Negative controls

**History-theme shuffle:**

- **Construction:** history residuals are pooled under a fixed per-session random permutation of the rows' theme
  labels. Target themes stay true, consistency is untouched, and all models are fully refit.
- **Draws:** 20, seeds 20261213 + i.
- **Pass rule:** mean(acc_RTshuffle − acc_RC) ≤ 0.005.

**Time-matched control:** the RT − RL lower bound must be > 0.

## 8. Decision rules (frozen)

| Label | Condition |
|---|---|
| `practical_personal_ordering_increment_excluded` | RT − RC accuracy CI upper bound < 0.01 |
| `personal_ordering_increment_supported` | RT − RC log-loss lower bound > 0 **and** accuracy mean ≥ 0.01 **and** RT − RL accuracy lower bound > 0 **and** the shuffle control passes |
| `inconclusive` | otherwise |

## 9. Secondary, descriptive analyses (prespecified)

**Decomposition:** each with a CI.

- RC − R0 (consistency: log loss and accuracy);
- RT − RC (ordering);
- R0 − numeric B0 (rank-native versus mean-based population ordering);
- RC − numeric REF;
- RT − numeric T (rank-native versus numeric personal history).

**Decision changes (RT versus RC, unconditional over all eligible pairs):**

- share of pairs whose ordering changed;
- correct and incorrect change shares;
- log-loss gain split between changed and unchanged pairs.

**Decision utility:**

- **Policy:** choose iff max(p, 1 − p) ≥ 0.65, else abstain.
- **Costs:** abstaining costs 0.35, a wrong choice 1, a right choice 0, and a tied outcome 0.5.
- **Reported:** unconditional mean loss, coverage, and RT − RC loss reduction with a CI. The cost was fixed now,
  before any outcome.

**Design diagnostics:** α̂ quantiles and the share of pairs with theme history.

## 10. Stopping and budget

**Budget:** one real-data run (local CPU, under 1 hour), with no re-runs for tuning.

**Hyperparameters:** λ, prior SD, κ, inner folds and cost are fixed above. They were chosen a priori, not on these
labels.

**After the result:** if RT fails, the result is preserved and interpreted. No alternative personal-history features
are tried on these labels.

**Physiology:** a mounted rank-native physiology part is **not** frozen here. E24C Part M has already excluded a
meaningful clip-physiology ordering gain on the mounted population. A new mounted part would need its own freeze and
justification.

## 11. Software-validation status before the real-data run

**Invariance:** 5 exact tests pass. Predictions are bit-identical for all-session transforms, training-only
transforms, held-only transforms and target magnitude changes, and ties are counted.

**Fixtures:**

| Fixture | Expected outcome |
|---|---|
| A (affine scale) | not supported |
| B (nonlinear) | not supported |
| C (planted taste) | RT − RC lower bound > 0, and above the shuffle control |
| D (consistency only) | RC − R0 log-loss lower bound > 0, accuracy ≈ 0, not supported |
| E (drift) | not supported |
| F (sparse exposure) | runs |
| G (quantization ties) | ties included |

All passed in the run before the freeze, except one test bug (a non-unique maximum under quantization), which was
fixed in the test itself.
