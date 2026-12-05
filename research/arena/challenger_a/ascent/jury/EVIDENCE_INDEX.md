# PhysioTrust: claim-to-evidence index (jury draft for owner review)

**Status:** draft for team review. Nothing in this file has been submitted.

**Sources:** every number below is copied from a committed file. The source is cited as `path:key` or
`path:line`, with paths relative to the repository root.

**Exposure:** all non-C1 populations used here were exposed before these analyses. Every result is therefore
**explanatory, not confirmatory**. No C1 reserve, masked organizer target or eye stream was used.

**Uncertainty:** unless stated otherwise, intervals are 95% crossed participant × video bootstrap intervals (1,000
draws), **conditional on fitted predictions**. They do not include full training-pipeline variability.

## Evidence classes

| Class | Meaning |
|---|---|
| **MOUNTED-SCORED** | organizer-mounted job; receipt checksums verified; strict frozen scorer status `scored`; trusted provenance envelope |
| **MOUNTED-REPORTED** | organizer-mounted job reported in a committed document. The receipt is not in this tree and was not re-scored for this index |
| **LABELS-EXPOSED** | local CPU on organizer-provided labels (an exposed population) |
| **H100-HISTORICAL** | historical organizer-job aggregates extracted into `physiotrust/evidence.json` |
| **SYNTHETIC** | synthetic fixture or mathematical witness |
| **LITERATURE** | external source |

## The research question

When does individual-level evidence (personal history or physiology) justify changing an individualized prediction,
and what can the HABS data actually identify about individual response?

## Principal contribution 1: the measurement and personalization boundary

**Takeaway:** a personal model can be well calibrated per coordinate yet invalid jointly. Measurement gain is a
silent confounder for 6 of 10 targets. Individuality is partly session-specific.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| Personal intervals beat one-size intervals at budget 5 | 90% interval score (lower is better) | 109 IDs, 4,195 queries (exposed) | global (one-size) intervals | personal 7.4374 vs global 7.8467 (−5.2%); ID-bootstrap CI of the absolute gain [0.107, 0.703]; personal coverage 0.9125 [0.9029, 0.9217] | H100-HISTORICAL | `physiotrust/evidence.json:REL-H100-B5.intervals.90` | Seventh exposed look; 81% cohort 2; marginal per-coordinate coverage |
| Marginal validity is not joint validity | Joint coverage of all coordinates of a query at nominal 90% | 109 Day-2 sessions, 4,195 queries | cross-fitted (CF) per-coordinate intervals | CF marginal 0.9119 [0.9028, 0.9206], **joint 0.5232 [0.4904, 0.5577]**; max-score joint 0.8868 [0.8667, 0.9051] at 1.62× the split width | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.levels.90` | Joint target (0.90) not met under the frozen rule |
| A finite-sample guarantee is costly | Interval-score change, proper participant split vs CF | same | CF | +22.8% [+13.1%, +36.3%] | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL.isc_rel_change_split_vs_cf_90` | About 27 calibration IDs per fold |
| Amplifier gain silently changes targets | Gain invariance of 10 targets under gains 0.5–2 | 20 real recordings re-extracted | derived invariance | 3 invariant, 1 exact log law, 6 gain-sensitive; a declared gain range keeps respiration-amplitude coverage ≥ 0.938 (0.397 without it) | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E13-IDENTIFIABILITY.wording` | Construction check, not a new method gain |
| EEG gain sensitivity is a quality-mask effect | EEG target change under synthetic gain | 322 recordings, 4,959 trial windows | fixed mask | With the mask fixed, targets move by ≤ 5.0e-15. A √2 gain alters ≥ 1 EEG target by > 0.05 in 20–30% of trials | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E14-EEG-GAIN-MECHANISM.wording` | Synthetic gains on real recordings |
| Individuality is partly session-specific | Cross-day ρ after removing the video effect | 59–94 people | within-cohort wrong-donor null | 8 of 10 targets person-stable (ρ 0.27–0.76); within-session reliability exceeds cross-day for 7 of 8 | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E15-INDIVIDUAL-PERSISTENCE.wording` | People not matched on reported experience |
| Extraction is information-time safe | Calibration rows after zeroing all samples from the first query on | 20 recordings per tier, 190 calibration rows | unperturbed | 0 of 190 rows differ (bit-identical) | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E17-INFORMATION-TIME.prefix` | Sampled recordings |

## Principal contribution 2: rating-scale confounding of individual-response gains

**Takeaway:** an apparent person × stimulus "interaction" is largely reproduced by a personal rating slope. On a
target invariant to every strictly increasing rating map, a small individual-ordering residue remains, below the
predeclared margin.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| Theme history predicts relative response (double difference, DD) | DD concordance gain | 211 IDs, 700,517 untied quadruples (exposed) | context T0 | TASTE − T0 **+0.0767 [+0.0449, +0.1068]**; TASTE − DRIFT +0.0267 [+0.0040, +0.0493] | LABELS-EXPOSED | `research/arena/challenger_a/e23c/PART_L_DECISION.md` (Results table) | DD does not remove scale heterogeneity |
| A personal slope reproduces much of it | DD gain of slope-only predictors | same 700,517 quadruples | T0 | SCALE_ROLL − T0 +0.0471 [+0.0155, +0.0814]; SCALE_SUP − T0 +0.0345 [+0.0023, +0.0651]. These are **45–61%** of TASTE's gain (point ratios, no CI on the ratio) | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` ("What this changes about E23C") | Predictors overlap, so this is not an attribution |
| A scale-invariant ordering residue remains | Pairwise ordering accuracy (untied pairs) | 211 IDs (exposed) | REF (population + context) | T − REF **+0.0071 [+0.0036, +0.0114]**; T − LAG +0.0074 [+0.0039, +0.0119]; frozen label `inconclusive` | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` (Result) | Below the 0.01 margin, which is not excluded |
| The residue reappears on the mounted population | same | 203 IDs, 200,423 untied pairs (exposed, overlaps labels) | REF | T − REF **+0.00813 [+0.00406, +0.01290]** | MOUNTED-SCORED | `research/arena/challenger_a/e24c/mounted/SCORE_E24C.json:primary.T_vs_REF:acc` | Not an independent replication |

## Principal contribution 3: confidence versus ordering

**Takeaway:** personal models can improve the proper score without changing which clip is predicted higher. 77.6% of
the E25C history log-loss gain comes from pairs whose predicted ordering does not change.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| Personal slope improves confidence, not ordering (numeric) | Log-loss reduction; accuracy | 211 IDs (exposed) | B1 | B2 − B1 log loss **+0.0128 [+0.0045, +0.0222]**; accuracy −0.0002 [−0.0030, +0.0021] | LABELS-EXPOSED | `research/arena/challenger_a/e24c/PART_L_DECISION.md` (Result) | Accuracy ≈ 0 is expected by construction |
| Consistency-only scaling (Kaplan-Damary parameterization), rank-native | Log-loss reduction; accuracy (ties = 0.5) | 211 IDs, 382,248 pairs incl. 5,507 ties (exposed) | R0 | RC − R0 log loss **+0.00807 [+0.00316, +0.01380]**; accuracy **−0.00002 [−0.00028, +0.00024]** | LABELS-EXPOSED | `research/arena/challenger_a/e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RC_vs_R0` | RC rescales only the stimulus term, not the position term, so it **can reorder in principle**. Empirically it reorders rarely |
| Ordinal theme history reorders a little | Accuracy (ties = 0.5) | same | RC | RT − RC **+0.00639 [+0.00288, +0.01047]**; log loss +0.00862 [+0.00549, +0.01174]; frozen label `inconclusive` | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_RC:acc` | Below the margin, which is not excluded |
| Decision-change decomposition | Shares of pairs; log-loss split | same | RC | 6.11% of pairs change ordering: 3.31% correct changes, 2.67% incorrect changes (difference = 0.00639 = the accuracy gain), 0.12% on tied outcomes. Log-loss gain 0.00193 from changed pairs and 0.00669 (77.6%) from unchanged pairs | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.decision_changes` | Elementary identity, not a new theorem |
| Decision utility (abstain cost 0.35, fixed before the run) | Decision-loss reduction | same | RC | +0.00559 [+0.00298, +0.00830] | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_RC:decision_loss_reduction` | One prespecified cost |

## Principal contribution 4: the static physiological increment (a precise negative)

**Scope:** this covers the frozen static per-clip EDA, ECG, respiration and EEG summary pipeline (`X.FEATURES`) and
this evaluation design only. It is **not** a claim that physiology carries no arousal information in general.

| Claim | Estimand | Population | Comparator | Result [95% CI] | Class | Source | Limitations |
|---|---|---|---|---|---|---|---|
| **Static clip physiology adds no meaningful ordering beyond history** | Ordering accuracy, PH1 − T | 203 IDs, 322 sessions, 252 videos, 84 themes; 202,996 eligible pairs, 200,423 untied (exposed) | T (strongest personal history) | **−0.0000348 [−0.00207, +0.00179]**; log loss −0.0000532 [−0.000878, +0.000628]; label `physiology_ordering_meaningful_gain_excluded` | MOUNTED-SCORED (run 47539671324) | `research/arena/challenger_a/e24c/mounted/SCORE_E24C.json:primary` | Inner stacking had a disclosed role-boundary limitation (`e24c/p0_audit/P0_DISPOSITION.md` 5.1). The placeholder-physiology witnesses are not a worst-case bound |
| Without taste history it is also ≈ 0 | PH0 − REF | same | REF | +0.00048 [−0.00206, +0.00273] | MOUNTED-SCORED | `research/arena/challenger_a/e24c/mounted/PART_M_DECISION.md` (Results) | — |
| Earlier mounted physiology tests (calibrated context) | Within-video concordance T1C − T0C | 203 IDs, 61,256 untied pairs (exposed) | T0C | −0.0086 [−0.0330, +0.0178]; `inconclusive` | MOUNTED-SCORED | `research/arena/challenger_a/E22_DECISION.md` | Wider CI; the shift-4 control anomaly is disclosed |
| Physiology on the DD estimand | T1DC − T0DC | 203 IDs, 189,378 quadruples | T0DC | −0.0026 [−0.0293, +0.0244]; `inconclusive` | MOUNTED-SCORED | `research/arena/challenger_a/e23c/PART_M_DECISION.md` | — |
| Higher-order temporal EEG (microstate surprisal) | T3 − T2 within-video concordance | 203 IDs, 100,838 untied pairs | T2 | +0.00015 [−0.00469, +0.00650]; `practical_gain_excluded` | MOUNTED-REPORTED (run 47460183328) | `EMPIRICAL_SUPREMACY_REPORT.md:15` | Receipt not in this tree; a different estimand from E24C/E26C. The device is reported inconsistently: `cuda` in `EMPIRICAL_SUPREMACY_REPORT.md:5`, while `DISPATCH_AUTHORIZATION_AUDIT.md` §5 states that no GPU execution is claimed. No CUDA claim is made |

## Backup evidence

| Claim | Result | Class | Source | Limitations |
|---|---|---|---|---|
| Session-fraction assurance (E19, its own domain: measured physiological coordinates) | Share of sessions with ≥ 80% of queries jointly covered: 0.9083 [0.8532, 0.9541]; finite availability 1.0 | MOUNTED-REPORTED (run 47458157945, CPU) | `EMPIRICAL_SUPREMACY_REPORT.md:15`; `physiotrust/FREEZE_E19.md` | Receipt not in this tree. **Does not transfer** to ordinal arousal decisions without separate calibration and evaluation |
| Guided acquisition fails | Uncertainty does not identify who gains from more calibration clips (A1 failed on C2 and H100) | H100-HISTORICAL | `physiotrust/evidence.json:NEG-GUIDED-ACQUISITION` | — |
| Rank-native pipeline weaker than numeric (the cost of invariance) | RT − numeric T: accuracy −0.00532 [−0.01081, +0.00002], log loss −0.00695 [−0.01235, −0.00140] | LABELS-EXPOSED | `.../e25c/E25C_PART_L_RESULTS.json:analysis.contrasts.RT_vs_NT` | Confounded with model family; not an ablation |
| Calibration beats context on the within-video statistic | CAL-5 − context +0.0422 [+0.0084, +0.0750]; label `calibration_gain_unestablished` | LABELS-EXPOSED | `research/arena/challenger_a/SCIENTIFIC_DECISION.md` | Lower bound below the margin |
| Single-session slopes are not traits | 8 of 10 targets fail the cross-day slope test | H100-HISTORICAL | `physiotrust/evidence.json:HABS-E18-INDIVIDUAL-REACTIVITY` | — |
| E24C tie-inclusive exact accuracies (P0 5.3) | B0 0.69648, REF 0.69709, T 0.70417 | LABELS-EXPOSED | `research/arena/challenger_a/e24c/p0_audit/P0_WITNESSES.json` | The receipt's tie field uses a historical wrong formula |

## Not established (must not be claimed)

- **Physiology in general:** no claim about temporally resolved or neural representations. E26C is pending, with no
  result.
- **No validation of proprietary HABS indicators:** attention, engagement, purchase intention and similar.
- **No confirmatory status:** every population is exposed.
- **No claim of CUDA or H100 benefit:** E24C Part M declared `cpu`.
- **No ranking claim against other teams.**
