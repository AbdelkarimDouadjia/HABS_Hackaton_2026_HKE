# Project Nexus: final empirical closure (E25-B Revision 3)

Date: 6 Dec 2026. Branch `research/claude-nexus-closure-20261206` (local, not pushed), based on `fe88c83`. Revision 2 (`983baa2`) is unchanged in history.
Every number here is **synthetic** (fixture `tmp/arena_e22_60bdf`, 60 Day-2 sessions, 300 queries) unless marked otherwise. No organizer-mount E25-B run exists.

## 1. Why the selected Lagrangian arm is about 400 times wider than the equal arms
Recorded R2 values (`RESULTS.json › local_e25b_60bdf`), with identical query keys (`6e337fdc…`), the same reporting unit (`report_units = pop_s.scale / pop.scale`, shared by every arm within a fold) and the same mask:

| Arm | Width | Session adequacy (95% CI) | Worst modality | Participant-balanced useful coverage | CAL state by fold |
|---|---|---|---|---|---|
| E19_INCUMBENT | 150,238 | 93.3% (86.7–98.3) | 96.0% | 92.3% | finite, q = 26k–460k |
| B_SIMPLE_UNCAPPED | 9,813 | 93.3% (86.7–98.3) | 96.0% | 92.3% | finite, q = 3k–54k |
| **EQUAL_COORD_CAPPED** | **9.03** | 95.0% (88.3–100) | 96.7% | 92.0% | finite, q ≈ 0.0014–0.0032 |
| **EQUAL_MOD_CAPPED** | **10.65** | 98.3% (95.0–100) | 99.5% | 97.7% | finite, q ≈ 0.0018–0.0050 |
| E25B_SIMPLE_QUANTILE_CAPPED | 3,622 | 91.7% (85.0–98.3) | 95.7% | 91.7% | 3 of 4 folds saturated at caps |
| LAGRANGIAN_CAPPED (R2 selected) | 3,602 | 91.7% (85.0–98.3) | 95.0% | 91.7% | 3 of 4 folds saturated at caps |
| E25B_MILP_CAPPED_NESTED | 2,554 | 86.7% (76.7–93.3) | 97.3% | 86.3% | 4 of 4 folds saturated |
| NC_INVERTED_CAPPED | 3,760 | 58.3% (45.0–70.0) | 85.7% | 74.0% | — |

Mechanism (source: `campaign_e25b.py` lines 381–523 and 1123–1310):
1. **Degenerate score normalizer.** `c_j = median over people of median(err_j / sigma_j)`. On this fixture both ECG coordinates (`heart_rate_change`, `rr_mad`) have c ≈ 0.8×10⁻⁴ to 2.5×10⁻⁴, while the other eight have c ≈ 0.5–1.1. So the median standardized ECG residual is near zero, but its tail is not.
2. **The joint-max threshold inherits it.** Scores are `max_j err_j / (sigma_j · c_j · w_j)`. Dividing ECG by c ≈ 10⁻⁴ inflates ECG scores about 10⁴-fold, so the ECG tail sets the threshold: E19 q = 26k–460k. Every other coordinate then receives half-width q·sigma·c ≈ 10⁴–10⁵ (E19 widths by modality: EEG 263,564, ECG 24.9).
3. **The budget inherits it too.** `W_fit = 2·Σ ω·1.15·q_fit_ref·bar_sig·c·w*`. Replayed q_fit_ref by fold is 5,496 / 3,691 / 8,286 / 9,943. That gives W_fit = 3,226.6 / 1,677.0 / 5,246.8 / 4,609.8. Per-coordinate reference caps b_ref are about 1,100–4,500 on EEG but 0.06–4.1 on ECG.
4. **The Lagrangian and simple-quantile arms use scale c·w*.** w* (6–8.6 on ECG) undoes only a small part of the 10⁴ distortion. Their CAL scores exceed the caps in 3 of 4 folds (F = 14 < k = 15), so they **saturate at the caps**, and their width is essentially the declared budget W_fit (mean ≈ 3,690). The reported 3,602 is that budget, not a fitted interval.
5. **The equal arms ignore c.** Their scale is `alloc_j / bar_sig_j`: an equal-shape interval with no c. Their per-coordinate caps are W_fit/2 = 1,613 / 838 / 2,623 / 2,305, and their CAL thresholds (≈0.002 of the cap) never come near them, so they are effectively c-free joint-max intervals at about 9–11 units, comparable to the historical mounted E19 mean width of 10.08.

**Conclusion.** The 399× and 338× ratios, and the R2 "97.6% narrower than E19" ratio, are artifacts of a synthetic ECG normalizer collapse. They say nothing about acquisition or assurance efficiency on organizer data. The mounted E19 run (width 10.08) shows c is not degenerate on the real data, so the synthetic ranking among c-dependent and c-free arms does not transfer. The Lagrangian arm "won" only inside a two-arm primary family whose members both inherit the collapse.

### Independent replay (this session)
Re-extracted `tmp/arena_e22_60bdf` (66 recordings, 1,056 rows, 0 eye-access violations). Running R2 `analyse()` (`arena-neon` worktree at `fe88c83`, read-only) reproduced every arm width with |difference| = 0.0 and query-key SHA-256 `6e337fdc…fe608` identical.
Running R3 `analyse()` on the same frame gives identical widths, coverage and numerators for all 9 arms; W1 changes nothing here because finite availability is 100%. Decision: **NEGATIVE_RESULT**. Both primary arms now fail only `not_wider_than_valid_simple_comparator`:

| Primary vs simple (equal keys) | Width ratio | 95% CI |
|---|---|---|
| LAGRANGIAN / EQUAL_COORD | 398.8 | 348.6–448.2 |
| LAGRANGIAN / EQUAL_MOD | 338.1 | 294.5–380.4 |
| SIMPLE_QUANTILE / EQUAL_COORD | 401.0 | 350.6–450.6 |
| SIMPLE_QUANTILE / EQUAL_MOD | 339.9 | 296.3–382.3 |

On this fixture, the strongest simple comparator for width is EQUAL_COORD_CAPPED (9.03; adequacy 95.0%, CI lower bound 88.3%). For assurance it is EQUAL_MOD_CAPPED (10.65; adequacy 98.3%, CI lower bound 95.0%; worst modality 99.5%). Both are synthetic. Their ratios against E19 (≈6×10⁻⁵) are artifacts of the same collapse and are not an efficiency claim.

## 2. Pre-mounted amendment (Revision 3)
See `physiotrust/FREEZE_E25B.md` §7. The Holm family is unchanged. New gate `not_wider_than_valid_simple_comparator`: a primary arm cannot advance while EQUAL_COORD_CAPPED or EQUAL_MOD_CAPPED passes the same validity gates and is narrower on exactly equal query keys. The scorer recomputes the gate. R2 receipts are refused by the R3 scorer (manifest and protocol changed), so the R2 decision is not retroactively altered.

## 3. Reproduced defect witnesses (on unmodified R2 code)
- **W1 useful certificate:** 10 requested coordinates; 9 observed, valid and covered; 1 missing with an invalid scale. Result: `useful_joint = True`, `useful_cert = False`, `wid_q = NaN`, 9 useful cells and 0 abstention cells. Reproduced.
- **W2 paired efficiency:** num = [0, 2, 2], den = 1, identity resamples. The point estimate is 2.0 but the bootstrap CI is [1.33, 1.33]. Reproduced.
- **W3 key intersection:** keys {a,b} vs {a,c} are silently compared on {a}, with no flag. Reproduced.
- **W4 mounted scorer (found during this audit):** `score_e25b.score` raises `TypeError` (unexpected keyword `expected_receipt_sha256`) for every organizer-mount receipt, and the receipt also lacks a top-level `code_sha256`. The same call defect is in `score_e23b.py` and `score_e24b.py`. Reproduced.

Witness script: `witness_p1.py`; output: `witness_p1_r2.json`.

## 3b. Tests actually executed (final R3 tree, clean-env Python 3.12.1)
`python -m unittest physiotrust.tests.test_campaign_e25b physiotrust.tests.test_e25b_r3_closure`: 35 tests, OK, 544 s. That is 10 existing tests (one expectation updated for R3-W1: row q3 is now `MEASUREMENT_INVALID_INF` in CAL and HELD) plus 25 new.
Independent read-only acceptance (habs-evidence-auditor): ACCEPT_WITH_CONDITIONS. Conditions addressed: the R3 protocol text; scorer type checks for the simple gate; key-equality recomputation; duplicate-key guard; mount-mode receipt-file identity and mandatory SHA256SUMS; designer `min_m_eff` closed form; single receipt hash. The auditor did not re-review the post-condition diff.

## 4. Product API
`nexus_designer/1`; see `NEXUS_DESIGNER_API_CONTRACT.md`.

## 5. Competitor note (NEUROQUEST, commit 2ab2951; read, not run)
A retrospective five-strategy simulation (random, coverage, polarisation, disagreement, D-optimal): K = 15 videos per arrival, 20 arrival orders, 4 folds × 4 theme groups, outcome per-subject AUC summarised as AULC, Holm correction over 8 tests. No NEUROQUEST results are committed. Crowd traces and per-person normalization use all physiological trials, including held-out and future participants. `recommended_order` fits on all 304 participants. Its Holm code lacks the cumulative-max step. Its acquisition benefit is not established.
