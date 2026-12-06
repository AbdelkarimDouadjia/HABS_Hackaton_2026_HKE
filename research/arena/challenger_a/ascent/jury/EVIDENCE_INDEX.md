# PhysioTrust: claim-to-evidence index (jury draft for owner review)

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

**Status:** draft for team review. Nothing in this file has been submitted.

**Sources:** every number below is copied from a committed file. The source is cited as `path:key` or
`path:line`, with paths relative to the repository root.

**Exposure:** all non-C1 populations used here were exposed before these analyses. Every result is therefore
**explanatory, not confirmatory**. No C1 reserve, masked organizer target or eye stream was used in any new
analysis. No result here is an independent external confirmation.

**Uncertainty:** unless stated otherwise, intervals are 95% crossed participant × video bootstrap intervals (1,000
draws), **conditional on fitted predictions**. They do not include full training-pipeline variability.

**Folds (exact implementation):** there are two fold rules, depending on the population.

| Population | Code | Rule |
|---|---|---|
| Mounted (E22, E23C Part M, E24C Part M) | `physiotrust/e22_calibration.py:frame`, default seed 20261204 | Distinct participant codes are sorted by the hex digest sha256(f"{seed}:{pid}"), then assigned round-robin: fold = rank mod 5. Fold sizes therefore differ by at most one participant |
| Labels (E23C/E24C/E25C Part L) | `research/arena/challenger_a/calibration_boundary.py:54` | fold = int(sha256(pid)) mod 5. Fold sizes are not balanced by construction |
| Part S fold-seed sensitivity | — | int(sha256(f"{s}:{pid}")) mod 5 for seeds s = 1…10 (E24C) or 1…20 (E23C) |

**Information time:**

- History arms use only ratings given before clip a.
- A pair prediction that uses physiology recorded during both clips is a **retrospective conditional prediction**
  made after clip b. It is not pre-viewing forecasting.
- Our information-time checks are **trial-window tests**: crop-first extraction and the E17 prefix test. They are
  not proofs of sample-by-sample streaming causality. ECG and respiration processing is zero-phase within each clip
  crop.

## Modality eligibility (results are not interchangeable across these populations)

| Population and processing | Results |
|---|---|
| **Pupil-conditioned historical population** (strict complete-case that required eye/pupil availability; scored without eye coordinates) | `PRED-STRICT-B5`, `REST-CROSSVISIT` (in `physiotrust/evidence.json`). Eye availability decided who was scored |
| **Historical "available coordinates", no-eye scoring** (H100) | `REL-H100-B5`, `REL-H100-DECISION` |
| **Eye-free raw pipeline** (eye streams never opened; guarded reader) | E13–E18 historical entries; mounted E19, E20, E22, E23C Part M and E24C Part M (`eye_access_violations` = 0 in each receipt); the E26C duration audit |
| **Labels only** (ratings; no physiology) | E23C, E24C and E25C Part L |

## Evidence classes

| Class | Meaning |
|---|---|
| **MOUNTED-SCORED** | organizer-mounted job; receipt checksums verified; strict frozen scorer status `scored`; trusted provenance envelope; receipt and score files in this tree |
| **MOUNTED-SCORED-LEDGER** | as above, but the scored status, SHA256SUMS check and provenance check are recorded in the committed acceptance ledger `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions`. The receipt file itself is not in this tree, and the record carries its sha256 |
| **LABELS-EXPOSED** | local CPU on organizer-provided labels (an exposed population) |
| **H100-HISTORICAL** | historical organizer-job aggregates extracted into `physiotrust/evidence.json` |
| **OUTCOME-BLIND AUDIT** | local, aggregate-only audit that reads no rating values |
| **SYNTHETIC** | synthetic fixture or mathematical witness |
| **LITERATURE** | external source |

## The research question

When does additional individual physiological evidence justify changing a Neuro-AI prediction, and how much evidence
is necessary before the prediction becomes trustworthy?

The four parts below are scientifically connected, but they do **not** share one estimand. Each row states its own
endpoint.

## Part I: measurement validity

**Takeaway:** measurement gain is a silent confounder for 6 of 10 targets. Extraction is trial-window local.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| Amplifier gain silently changes targets | Gain invariance of 10 targets under gains 0.5–2 | 20 real recordings re-extracted (eye-free raw) | derived invariance | 3 invariant, 1 exact log law, 6 gain-sensitive; a declared gain range keeps respiration-amplitude coverage ≥ 0.938 (0.397 without it) | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E13-IDENTIFIABILITY.wording` | Construction check, not a new method gain |
| EEG gain sensitivity is a quality-mask effect | EEG target change under synthetic gain | 322 recordings, 4,959 trial windows | fixed mask | With the mask fixed, targets move by ≤ 5.0e-15. A √2 gain alters ≥ 1 EEG target by > 0.05 in 20–30% of trials | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E14-EEG-GAIN-MECHANISM.wording` | Synthetic gains on real recordings |
| Extraction is trial-window local (information time) | Calibration rows after zeroing all samples from the first query on | 20 recordings per tier, 190 calibration rows | unperturbed | 0 of 190 rows differ (bit-identical) | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E17-INFORMATION-TIME.prefix` | Sampled recordings. This is a trial-window prefix test, not sample-by-sample streaming causality |
| Personal intervals beat one-size intervals at budget 5 | 90% interval score (lower is better) | 109 IDs, 4,195 queries (exposed; available coordinates, no-eye) | global (one-size) intervals | personal 7.4374 vs global 7.8467 (−5.2%); ID-bootstrap CI of the absolute gain [0.107, 0.703]; personal coverage 0.9125 [0.9029, 0.9217] | H100-HISTORICAL | `physiotrust/evidence.json:REL-H100-B5.intervals.90` | Seventh exposed look; 81% cohort 2; marginal per-coordinate coverage |

## Part II: individuality

**Takeaway:** persistent personal levels exist, but single-session reactivity is not a trait. An apparent person ×
stimulus "taste" effect is largely personal rating scale. Personal models improve confidence much more than they
change ordering.

**Scope of this takeaway:** individual information is **not only** ordering. Cardinal magnitudes (personal level and
scale) and predictive confidence also carry personal information. These are different scientific questions, and each
row below states which one it answers.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| Individuality is partly session-specific | Cross-day ρ after removing the video effect | 59–94 people (eye-free raw) | within-cohort wrong-donor null | 8 of 10 targets person-stable (ρ 0.27–0.76); within-session reliability exceeds cross-day for 7 of 8 | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E15-INDIVIDUAL-PERSISTENCE.wording` | People not matched on reported experience |
| Single-session slopes are not traits | Cross-day slope reproducibility | eye-free raw | cross-day test | 8 of 10 targets fail the cross-day slope test | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E18-INDIVIDUAL-REACTIVITY` | — |
| Theme history predicts relative response (double difference, DD) | DD concordance gain (a cardinal-difference estimand) | 211 IDs, 700,517 untied quadruples (exposed, labels) | context T0 | TASTE − T0 **+0.0767 [+0.0449, +0.1068]**; TASTE − DRIFT +0.0267 [+0.0040, +0.0493] | LABELS-EXPOSED | `research/arena/challenger_a/e23c/PART_L_DECISION.md` (Results table) | DD does not remove scale heterogeneity |
| A personal slope reproduces much of it | DD gain of slope-only predictors | same 700,517 quadruples | T0 | SCALE_ROLL − T0 +0.0471 [+0.0155, +0.0814]; SCALE_SUP − T0 +0.0345 [+0.0023, +0.0651]. These are **45–61%** of TASTE's gain (point ratios, no CI on the ratio) | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` ("What this changes about E23C") | Predictors overlap, so this is not an attribution |
| A scale-invariant ordering residue remains | Pairwise ordering accuracy (untied pairs) | 211 IDs (exposed, labels) | REF (population + context) | T − REF **+0.0071 [+0.0036, +0.0114]**; T − LAG +0.0074 [+0.0039, +0.0119]; frozen label `inconclusive` | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` (Result) | Below the 0.01 margin, which is not excluded |
| The residue reappears on the mounted population | same | 203 IDs, 200,423 untied pairs (exposed; overlaps the labels population) | REF | T − REF **+0.00813 [+0.00406, +0.01290]** | MOUNTED-SCORED | `research/arena/challenger_a/e24c/mounted/SCORE_E24C.json:primary.T_vs_REF:acc` | Not an independent replication |
| Personal slope improves confidence, not ordering (numeric) | Log-loss reduction; accuracy | 211 IDs (exposed, labels) | B1 | B2 − B1 log loss **+0.0128 [+0.0045, +0.0222]**; accuracy −0.0002 [−0.0030, +0.0021] | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` (Result) | Accuracy ≈ 0 is expected by construction |
| Consistency-only scaling (Kaplan-Damary parameterization), rank-native | Log-loss reduction; accuracy (ties = 0.5) | 211 IDs, 382,248 pairs incl. 5,507 ties (exposed, labels) | R0 | RC − R0 log loss **+0.00807 [+0.00316, +0.01380]**; accuracy **−0.00002 [−0.00028, +0.00024]** | LABELS-EXPOSED | `research/arena/challenger_a/e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RC_vs_R0` | RC rescales only the stimulus term, not the position term, so it **can reorder in principle** (fold-0 witness in `ascent/math/MATH_ASCENT.md`). Empirically it reorders rarely |
| Ordinal theme history reorders a little | Accuracy (ties = 0.5) | same | RC | RT − RC **+0.00639 [+0.00288, +0.01047]**; log loss +0.00862 [+0.00549, +0.01174]; frozen label `inconclusive` | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_RC:acc` | Below the margin, which is not excluded |
| Decision-change decomposition | Shares of pairs; log-loss split | same | RC | 6.11% of pairs change ordering: 3.31% correct changes, 2.67% incorrect changes (difference = 0.00639 = the accuracy gain), 0.12% on tied outcomes. Log-loss gain 0.00193 from changed pairs and 0.00669 (77.6%) from unchanged pairs | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.decision_changes` | Elementary identity, not a new theorem |
| Decision utility (abstain cost 0.35, fixed before the run) | Decision-loss reduction | same | RC | +0.00559 [+0.00298, +0.00830] | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_RC:decision_loss_reduction` | One prespecified cost |

## Part III: incremental value of physiology beyond the strongest history reference

**Scope:** the first row covers the frozen static per-clip EDA, ECG, respiration and EEG summary pipeline
(`X.FEATURES`) and this evaluation design only. It is **not** a claim that physiology carries no arousal information
in general.

The PH arms use physiology from both clips, so they are retrospective conditional predictions made after clip b.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| **Static clip physiology adds no meaningful ordering beyond history** | Ordering accuracy, PH1 − T | 203 IDs, 322 sessions, 252 videos, 84 themes; 202,996 eligible pairs, 200,423 untied (exposed; eye-free raw) | T (strongest personal history) | **−0.0000348 [−0.00207, +0.00179]**; log loss −0.0000532 [−0.000878, +0.000628]; label `physiology_ordering_meaningful_gain_excluded` | MOUNTED-SCORED (run 47539671324) | `research/arena/challenger_a/e24c/mounted/SCORE_E24C.json:primary` | Inner stacking had a disclosed role-boundary limitation (`e24c/p0_audit/P0_DISPOSITION.md` 5.1). The placeholder-physiology witnesses are not a worst-case bound |
| Without taste history it is also ≈ 0 | PH0 − REF | same | REF | +0.00048 [−0.00206, +0.00273] | MOUNTED-SCORED | `research/arena/challenger_a/e24c/mounted/PART_M_DECISION.md` (Results) | — |
| Earlier mounted physiology tests (calibrated context) | Within-video concordance T1C − T0C | 203 IDs, 61,256 untied pairs (exposed) | T0C | −0.0086 [−0.0330, +0.0178]; `inconclusive` | MOUNTED-SCORED | `research/arena/challenger_a/E22_DECISION.md` | Wider CI; the shift-4 control anomaly is disclosed |
| Physiology on the DD estimand | T1DC − T0DC | 203 IDs, 189,378 quadruples | T0DC | −0.0026 [−0.0293, +0.0244]; `inconclusive` | MOUNTED-SCORED | `research/arena/challenger_a/e23c/PART_M_DECISION.md` | — |
| Higher-order temporal EEG (microstate surprisal) | T3 − T2 within-video concordance | 203 IDs, 100,838 untied pairs | T2 | +0.00015 [−0.00469, +0.00650]; `practical_gain_excluded` | MOUNTED-SCORED-LEDGER (run 47460183328) | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E20` | A different estimand from E24C. The receipt reports device `cuda`, while `DISPATCH_AUTHORIZATION_AUDIT.md` §5 states that no GPU execution is claimed. No CUDA benefit is claimed |
| **E26C (full-clip temporal physiology, ≥ 12 s windows) is infeasible on this protocol** | Duration feasibility (no outcomes) | 100 local non-C1 day-1 recordings; 4,941 aligned trials (eye access violations 0) | frozen E26C requirement D ≥ 12 s | Declared duration 10.0 s for all 4,941 aligned trials; physical onset-to-end median 10.25 s, maximum 11.60 s; **0 trials eligible**. Six cardiac bins leave 95.7% of valid ECG windows with a bin of fewer than 2 beats; median 2 breath peaks per window | OUTCOME-BLIND AUDIT | `research/arena/challenger_a/final/feasibility/DURATION_AUDIT_E26.json` | Local release covers day 1 and cohorts 2 and 4 only. The mounted population is expected to share the 10 s protocol, but that was not measured there. E26C is preserved as a historical unexecuted candidate |
| E27C: does temporal order within the same ≤ 10 s horizon add ordering beyond matched static and order-insensitive summaries? | Pairwise ordering accuracy | P − O (u) +0.11 pt [−0.31, +0.57]; P − T (full) −0.04 pt [−0.37, +0.23]; donor P − P_DONOR +0.02 pt [−0.33, +0.33] | T, S, O; controls P_DONOR | **Gain excluded** (whole CI below +1 pt). Mounted and strict-scored (`e27c/SCORE_E27C.json`: scored, scientific). Labels `same_horizon_physiology_gain_excluded` and `temporal_order_gain_excluded` | 203 participants; 126,064 usable temporal pairs; gate passed | `e27c/PART_M_DECISION_E27C.md`, `e27c/E27C_RESULTS_FOR_JURY.json` | Exposed population (explanatory); retrospective conditional; organizer permission owner-asserted, judging eligibility of December runs unverified |

## Part IV: evidence sufficiency

The problem comes first, then the positive result.

**Takeaway:** marginal per-coordinate calibration is not enough, because a whole query is covered jointly only about
half the time. A session-level joint guarantee **does** hold on the mounted population, at a stated width cost.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| **The problem: marginal validity is not joint validity (E16)** | Joint coverage of all coordinates of a query at nominal 90% | 109 Day-2 sessions, 4,195 queries (eye-free raw) | cross-fitted (CF) per-coordinate intervals | CF marginal 0.9119 [0.9028, 0.9206], **joint 0.5232 [0.4904, 0.5577]**; max-score joint 0.8868 [0.8667, 0.9051] at 1.62× the split width | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.levels.90` | Joint target (0.90) not met under the frozen rule |
| A finite-sample guarantee is costly (E16) | Interval-score change, proper participant split vs CF | same | CF | +22.8% [+13.1%, +36.3%] | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.isc_rel_change_split_vs_cf_90` | About 27 calibration IDs per fold |
| **The positive result: session-fraction assurance holds (E19, primary)** | Share of sessions in which ≥ 80% of declared queries are jointly covered (frozen rule: participant-bootstrap lower bound ≥ 0.85; usability ≥ 70% finite) | 109 sessions, 4,195 queries (query key `85c7cded…`; eye-free raw; organizer mount, CPU) | per-query max-score intervals with a Bonferroni-type session bound | **0.9083 [0.8532, 0.9541]**; finite availability 1.0; useful-and-covered 0.9080 (participant-balanced 0.9102); width 2.32× Stage A CF | MOUNTED-SCORED-LEDGER (run 47458157945; receipt sha256 `92d25af7…`) | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19`; `physiotrust/FREEZE_E19.md` | 18th look at an exposed population. The lower bound clears 0.85 by 0.003. The guarantee concerns **physiological coordinates** and does **not** transfer to ordinal arousal decisions |
| Exploratory acquisition frontier (E19 stage C, secondary) | Usable calibration slots per session | same | fixed budgets K5 and K10 | adaptive causal stopping 7.440 vs fixed K10 9.523 usable slots (21.9% fewer, point estimate); late interval score adaptive 7.103 vs fixed K5 8.393 | MOUNTED-SCORED-LEDGER | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19.stage_c_*` | Exploratory; no interval recorded; no K10 interval score recorded, so "fewer slots at equal quality" is **not** established |
| Guided acquisition by uncertainty fails (A1) | MAE gain when the most uncertain half get 10 instead of 5 calibration clips | C2 and H100 | random allocation | A1 failed on both | H100-HISTORICAL | `physiotrust/evidence.json:REL-H100-DECISION`, `NEG-GUIDED-ACQUISITION` | Uncertainty bounds the value of evidence but does not rank it (`final/jury/voi/VOI_MATH.md`, Corollary 2) |
| Value-of-information rule | V = r(p) − E[r(p′)], acquire iff V > k | — | — | Mathematical demonstration only (16 tests pass) | SYNTHETIC | `research/arena/challenger_a/final/jury/voi/` | Untested operational hypothesis on HABS data |

## Backup evidence

| Claim | Result | Class | Source | Limitations |
|---|---|---|---|---|
| Rank-native pipeline weaker than numeric T | RT − numeric T: accuracy −0.00532 [−0.01081, +0.00002], log loss −0.00695 [−0.01235, −0.00140] | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_NT` | The model families differ (Bradley–Terry on dense ranks vs ridge on numeric deviations). This is **not** a causal cost of invariance and not an ablation |
| Calibration beats context on the within-video statistic | CAL-5 − context +0.0422 [+0.0084, +0.0750]; label `calibration_gain_unestablished` | LABELS-EXPOSED | `research/arena/challenger_a/SCIENTIFIC_DECISION.md` | Lower bound below the margin |
| E24C tie-inclusive exact accuracies (P0 5.3) | B0 0.69648, REF 0.69709, T 0.70417 | LABELS-EXPOSED | `research/arena/challenger_a/e24c/p0_audit/P0_WITNESSES.json` | The receipt's tie field uses a historical wrong formula |

## Not established (must not be claimed)

- **Temporal physiology:** no claim about temporally resolved representations. E26C is infeasible and was never
  executed. E27C has no result.
- **Physiology in general:** the negative covers the frozen static pipeline only.
- **No validation of proprietary HABS indicators:** attention, engagement, purchase intention and similar.
- **No transfer of E19 to arousal ordering:** the assurance concerns physiological coordinates.
- **No confirmatory status:** every population is exposed, and no result is an independent external confirmation.
- **No claim of CUDA or H100 benefit:** E24C Part M declared `cpu`.
- **No ranking claim against other teams.**

## CHANGELOG (OMEGA Final Ascension, 2026-12-05)

- **Restructured** into Parts I–IV around one question. The E19 positive assurance result moved from "Backup" to
  Part IV as a principal result, after the E16 problem it solves.
- **Folds:** added the exact implementations (seeded sha256 ordering with round-robin assignment for mounted frames;
  sha256(pid) mod 5 for the labels frames).
- **Modality eligibility:** added a table separating pupil-conditioned historical populations, no-eye historical
  scoring, eye-free raw campaigns and labels-only analyses.
- **Information time:** clarified that our checks are trial-window tests, not streaming causality. PH and
  physiology-pair predictions are labelled retrospective conditional predictions.
- **Rank-native contrast:** relabelled from "the cost of invariance" to a model-family difference, not a causal cost.
- **Individuality:** stated that cardinal magnitude and confidence are also individual information, answering
  different questions.
- **E26C:** added the outcome-blind duration-infeasibility audit. Added E27C as pending, with no result. Updated 2026-12-05 after the mounted run: E27C gain excluded (strict-scored).
- **E19 and E20:** reclassified from MOUNTED-REPORTED to MOUNTED-SCORED-LEDGER, because the acceptance ledger
  records scorer `scored`, SHA256SUMS verified and provenance verified. The receipt files remain outside this tree.
- **Independent confirmation:** stated explicitly that no result here is one.
