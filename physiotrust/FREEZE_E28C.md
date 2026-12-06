# FREEZE E28C: nested evidence-use policy on the E27C predictions

Frozen 2026-12-05, before any E28C outcome exists. Module `physiotrust/e28c_evidence_use.py`, campaign
`physiotrust/campaign_e28c.py`, strict scorer `physiotrust/verify/score_e28c.py` (`score_e28c/1`).

## 1. Question

E27C (strict-scored, organizer mount) found no average ordering gain from same-horizon physiology P beyond the
personal-history reference T: P − T accuracy −0.04 pt [−0.37, +0.23]. P still reverses the predicted ordering direction (the sign of p − 0.5) on
2.22% of pairs: 1.09% helpful and 1.13% harmful. These are sign reversals, not act/abstain decision differences. Decision loss: T 0.26472, P 0.26571.

E28C asks a decision-level question that E27C did not: **can a policy learned without the evaluated participants
decide, query by query, when to use P instead of T, and so lower the frozen decision loss?** This is selective
*use* of already-recorded evidence (USE). A secondary policy decides whether to *acquire* physiology before seeing
it (ACQUIRE).

## 2. Why E28C is not a repeat of A1 (failed guided acquisition)

| | A1 (failed, H100 and local C2) | E28C |
|---|---|---|
| Decision | extend calibration from 5 to 10 clips for a share ρ of sessions | use P or T for each query pair |
| Ranking signal | model uncertainty (highest-uncertainty sessions) | learned expected realised gain E[L(T) − L(P) given features] |
| Endpoint | MAE of predicted physiological response coordinates (EEG, ECG, EDA, respiration) | E27C pairwise decision loss with abstention (cost 0.35) |
| Information | before acquisition only | USE: after recording (P's prediction and signal quality); ACQUIRE: before |
| Comparator | random allocation at matched ρ, plus an `oracle_gain` arm | T_ONLY, P_ALWAYS, matched RANDOM, matched UNCERTAINTY, MAXCONF, labelled ORACLE bound |

Matched-random and oracle comparators are therefore *not* new in E28C (A1 had both: `research/h100/reliability_intervals.py:184-188, 290-303`).
What is new: a learned value ranking instead of an uncertainty ranking, a per-query choice between two existing
predictions instead of buying calibration clips, and the decision-loss endpoint. VOI_MATH.md:193 already notes that
uncertainty bounds the value of information from above but does not rank it; E28C tests a value ranking directly,
against an uncertainty ranking at the same use rate.

This section was corrected after independent audit finding M1, before the run revision was frozen.

## 3. Estimand and loss

- Decision rule (E27C, unchanged): act iff max(p, 1 − p) ≥ 1 − c with c = 0.35; otherwise abstain at cost c. An
  acted decision costs 0 if correct and 1 if wrong. `loss` = `E27C._decision_loss`, exactly.
- Per query pair i: G_i = L(p_T,i, y_i) − L(p_P,i, y_i). G_i is non-zero only when the two decisions differ. The
  three differing cases are FLIP, T acts / P abstains, and T abstains / P acts.
- **The policy never observes G_i for an evaluated pair.** It models E[G_i | features] from inner rows only.
- Population: the E27C full population of untied held pairs, with participant-equal weights (`O.Design`).
- Primary quantity: participant-balanced decision-loss **reduction** of VALUE_USE relative to T_ONLY (positive =
  better).

## 4. Information-time contract (every policy input)

| Input | Available | Setting |
|---|---|---|
| p_T | history-only prediction; models fitted without the held participant | USE and ACQUIRE |
| conf_T = abs(p_T − 0.5), act_T | functions of p_T | USE and ACQUIRE |
| history = (c − 10)/10 | number of earlier rated clips in the session | available in both; used only by ACQUIRE |
| p_P, conf_P, decision case | need both clips' physiology inside the ≤10-s crop | USE only |
| u_pair | both clips carry valid EDA and ECG blocks (observed after recording) | USE only |
| y = 1[dr > 0] | outcome | **never a policy input**; inner value-model target and outer realised loss only |

The E27C pair prediction is a retrospective conditional prediction after clip b, not streaming causality. E28C
inherits that limit.

## 5. Policies (frozen)

| Policy | Rule |
|---|---|
| T_ONLY | p_T always |
| P_ALWAYS | p_P always |
| VALUE_USE (primary) | among differing pairs, use p_P iff the case-specific value model predicts gain > 0. Features per case: [1, conf_T, conf_P, u_pair] (12 columns) |
| RANDOM_USE | exact expectation of using p_P with probability ρ_k on differing pairs; ρ_k = VALUE_USE's use rate among differing pairs in outer fold k (outcome-free); no random draw |
| UNCERTAINTY_USE | in fold k, the ρ_k share of differing pairs with the smallest conf_T use p_P (stable order) |
| MAXCONF_USE | on differing pairs, use the more confident of p_T and p_P (no fitting) |
| VALUE_ACQ (secondary) | acquire (then use p_P) iff the ACQUIRE value model predicts gain > 0. Features: [1, act_T, conf_T, act_T·conf_T, history], fitted on all inner rows |
| RANDOM_ACQ / UNCERTAINTY_ACQ | matched to VALUE_ACQ's acquire rate α_k: exact expectation, or smallest conf_T |
| ORACLE_USE | use p_P iff G_i > 0. **Unattainable bound; reads outcomes; never a comparator for a label** |

Value model: weighted ridge regression of G on the features. Weights are participant-equal (`O.participant_weights`),
ridge = 1e-4 (weights sum to 1). The threshold is fixed at 0. Nothing is tuned.

## 6. Nested evaluation (per outer participant fold k of the E27C 5-fold split)

1. Outer predictions p_T and p_P for fold k come from `E27C.build(f)`, unchanged. T_ONLY and P_ALWAYS must reproduce
   E27C's decision losses; the receipt records this check.
2. Inner out-of-fold predictions come from `E27C.build(f[f.fold != k])`. Each inner fold j is predicted by models
   fitted on folds other than k and j, with stimulus norms from those folds only.
3. Both value models are fitted on the inner untied rows.
4. The policy is frozen.
5. The policy is applied to fold k after its `dr` column has been replaced by NaN (`apply_policy` never reads
   outcomes; a test enforces this).
6. Realised losses are computed.

Fold k's outcomes cannot affect any coefficient, rate or choice for fold k. A caveat to disclose: inner models are
fitted on 3/5 of the data and outer models on 4/5, which is the usual stacking mismatch.

## 7. Inference

- Crossed participant × video bootstrap (`O.crossed`): 1,000 draws, seed 20261228. It is conditional on the fitted
  predictions and policies; nothing is refitted inside the bootstrap.
- Descriptive sensitivity: participant × theme bootstrap of the primary contrast, seed 20261235.
- **No distribution-free guarantee is implemented.** LTT (arXiv:2110.01052) and RCPS (arXiv:2101.02703) give
  finite-sample risk control under exchangeability. E28C reports empirical risk and bootstrap intervals only, and
  claims no guarantee.

## 8. Frozen labels (margin 0.005 loss units)

Primary, on the reduction R = L(T_ONLY) − L(VALUE_USE):

| Label | Condition |
|---|---|
| `value_use_not_testable_at_margin` | the ORACLE_USE reduction (unattainable bound) has mean < 0.005, so no policy could reach the margin; checked first |
| `value_use_gain_excluded` | upper 95% bound of R < 0.005 |
| `value_use_gain_supported` | mean R ≥ 0.005, lower bound > 0, AND lower bounds > 0 against both RANDOM_USE and UNCERTAINTY_USE |
| `value_use_gain_not_value_specific` | R supported against T, but not beyond both matched comparators |
| `value_use_inconclusive` | otherwise |

The margin of 0.005 is half of E27C's 1-pt accuracy margin. This is deliberately generous to the policy, because
only a small share of pairs have differing T and P decisions (about 4% in the synthetic fixtures; the mount share
is unknown before the run and is reported).

The reachability rule (first row) was added after audit finding M2. The ORACLE contrast is always reported next
to the primary label; it never decides a gain.

Secondary labels:

- Safety: `value_use_noninferior_to_T` iff the lower bound of R > −0.005; otherwise
  `value_use_noninferiority_not_shown`.
- Acquire: `value_acquire_gain_excluded`, `value_acquire_gain_supported` or `value_acquire_inconclusive`, using the
  same rule on L(T_ONLY) − L(VALUE_ACQ), without matched-comparator conditions.

Failure categories (structural, never scientific negatives):

- `rejected_stage0_gate`;
- `insufficient_temporal_support` (the E27C outcome-blind gate, unchanged);
- `insufficient_inner_support`: any outer fold has fewer than 200 inner differing rows or fewer than 20 contributing
  participants, or its inner build fails.

## 9. Reported (aggregates only; no per-query output leaves the mount)

For every policy:

- decision loss, participant-weighted and participant-balanced;
- log loss (proper score), coverage (act share), selective risk (error among acted), and calibration error
  (`O.calibration`).

For VALUE_USE:

- use rate among differing pairs, differing share, and helpful / harmful / neutral changes;
- acquire rates;
- a descriptive acquisition-cost curve for κ ∈ {0, 0.001, 0.002, 0.005, 0.01} loss units per acquired query;
- per-fold inner support and value-model coefficients;
- the E27C reproduction check.

RANDOM_USE and RANDOM_ACQ are exact expectations, so they report decision loss only (no log loss, coverage or
calibration). With participant-equal weights the participant-balanced loss equals the participant-weighted loss;
both are reported. The weighted use rates of UNCERTAINTY_USE and RANDOM_USE among differing pairs are reported next
to VALUE_USE's (rate matching uses fold-wise counts including ties, so they can differ slightly).

Every result is reported as computed, including worse or inconclusive results.

## 10. Data roles and limits

- **Population:** the organizer mount population used by E27C. It is exposed, so this is explanatory, not
  independent confirmation.
- **Excluded:** C1 cohort and eye streams (E27C guarded extraction, unchanged).
- **Device:** CPU only; no CUDA claim.
- **Subgroups:** no subgroup is mined from outcomes. The policy features are frozen above.
