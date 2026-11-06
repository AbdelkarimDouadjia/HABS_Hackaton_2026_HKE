# Team 30: multimodal arousal prediction beyond rating priors

**Working research question:** Can quality-aware EEG, skin conductance, ECG and pupil features improve self-reported arousal prediction for held-out participant IDs and videos beyond population, intended-stimulus-context and personal-rating priors?

This README records the local research protocols, source audits and held-out evaluations.

**Current conclusion:** category-covering calibration and shared-response models are **not promoted**. The earlier 14.2% result is an initial finding in its eight-ID setting, not a general improvement headline: its reserved-ID/session transfer did not succeed consistently in either cohort. Existing matched zero-rating controls also leave the calibration benefit uncertain in the latest transfer sets. Keep the simplest permitted reference, label zero-rating and personal-rating modes separately, and do not choose policies by cohort from the closed test results. Computational replay establishes reproducibility, not predictive superiority. [Matched context/adaptation/selection evidence](../HABS_evidence_review/CONCLUSIONS.md).

**Fixed visual-content follow-up (12 November):** On the same 29 cohort-1 day-two IDs and 1,307 first-ten queries, the best fixed visual summary candidate scores **1.37017 MAE** versus **1.37159** for the strongest of all 30 controls: gain **0.00142 (0.10%)**, descriptive paired 95% interval **[-0.01267, 0.01598]**, 15/29 IDs better. Every gate fails. Seven focused tests, all outer/inner complete means with independent weighted QR, mean-matched reference/joint priors, 10,456 new predictions, 1,307 official targets and all 986 participant scores/34 bootstrap contrasts pass. This tiny uncertain stimulus-prior effect is not promoted. Future matched studies retain all 34 heads, including this strongest point estimate. [Full report](F:/HABS_C1_Day2_Stimulus_20261112/RESULTS.md).

**Physiological input follow-up (12 November):** a metadata-only audit verifies all 81 existing C1 training/development session maps. The fixed first-session P001 day-two pilot retains all 54 windows with usable ECG/pupil under the unchanged quality checks, maximum annotation offset 1 ms and an independently checked pupil clock. Eleven pipeline checks pass, including exact pilot reconstruction and missing-modality/window retention. Full ECG/pupil input preparation for 52 day-one plus 29 day-two sessions is running on F:; these are 81 sessions, not 81 different people. [Current extraction progress](F:/HABS_C1_Physiology_Features_20261112/STATUS.json). No new physiological predictive gain is established and all 36 reserved ratings remain opaque.

**Response-style mixture (12 November):** A fixed two-component latent response mixture also fails on the same 29 development IDs, 1,307 queries and ten initial ratings: **1.39604 MAE** versus **1.37159** for the strongest of all 25 controls. Gain is **-0.02444 (-1.78%)**, descriptive paired interval **[-0.04755, -0.00370]**, 10/29 IDs better. A matched re-estimated single-Gaussian control scores 1.37639. Six focused tests and independent reconstruction of all 58 mixture EM fits, every nested raw mean, 2,614 new predictions, 1,307 official targets, all 754 participant scores and all 26 bootstrap comparisons pass. The candidate is not promoted; all 36 protected outcomes remain opaque. [Full report](F:/HABS_C1_Day2_Mixture_20261112/RESULTS.md).

**First-ten personalization (12 November):** The new 29-ID cohort-1 day-two study uses 1,307 identical query trials and exactly ten initial ratings per calibrating head. The best joint response prior scores **1.37435 MAE** versus **1.37159** for the strongest of all 22 controls, the pooled intended-only prior: gain **-0.00276 (-0.20%)**, descriptive paired 95% interval **[-0.02033, 0.01397]**, 15/29 IDs better. All gates fail. Six tests, every outer/inner raw fit and prior/posterior, 16,991 new prediction values, 1,307 official targets and all 696 participant scores pass independent verification. A report-only V2 join correction preserves chronological row order; frozen predictions and the protocol are unchanged. The 36 protected day-two IDs remain numerically opaque. [Results](F:/HABS_C1_Day2_Personalization_20261112/RESULTS.md).

**Frozen calibration-transfer follow-up (11 November):** all 14 previously input-only eligible candidate sessions were tested under frozen protocol `5113377b14626bf083978d8a16514141d1a70a8be1bdd5487cf15f88a19941c6`. The original matched-theme coverage-versus-first-ten comparison was fixed before outcome exposure, with separate cohort fits and unchanged four-policy common queries. Cohort 3 scores **1.84909 versus 2.15764** (14.30% lower MAE; gain interval [-0.12258, 0.63771], 3/4 IDs improved, 39 queries). Cohort 2 scores **1.64348 versus 1.58905** (3.43% higher MAE; gain interval [-0.11685, 0.01872], 3/10 improved, 290 queries). Both gates fail. Most sessions are day two, and one cohort-3 ID is below the original recruitment threshold: this is a transfer test, not an exact day-one replication. Seven focused tests and full replay of **1,645 predictions / 70 scores** pass. A documented public-day parser correction was frozen before any predictions or scores, preserving original sources, sessions and query sets. All 14 IDs are now closed in **`out/research_holdouts_v6.json`**; the two input-ineligible candidates remain unscored. [Full report and limitations](../HABS_calibration_confirmation/RESULTS.md).

**Current status (12 November):** the conditional-cue experiment completed the 68-ID cohort-2 evaluation, full refit and independent numerical/result checks under plan **7925bf3afad8c02d8ca4ee4fe6de04909c39397d79fa5eb0eb280d8a7bb61f52**. All **965,248 new predictions / 26,112 scores**, with **40,256** earlier control scores, passed their audits. Conditional visual slopes did not improve on the strongest group-offset controls: first-ten **1.42730 versus 1.42140**, gain -0.00590, descriptive interval [-0.01281, 0.00144], 25/68 IDs better; offline **1.35195 versus 1.34772**, gain -0.00422, interval [-0.01266, 0.00437], 27/68 better. Both gates fail. No reliable new large gain is established. The fixed-affect predecessor also had only uncertain 0.31% / 0.46% point gains. The checked report and comparison figure are in `F:/HABS_Context_Affect_Report_20261112/RESULTS_v2.md` and `comparison_v2.png`.

**MAE-focused development screen (12 November):** the separate matched LAD-L1 and anchored-stack study on eight reused cohort-4 IDs / 357 day-one trials is complete. The reference scores **2.23058**, category-only **2.24176**, LAD-L1 theme correction **2.24156**, and the stack **2.23058**. All eight inner fits selected zero auxiliary weights. Eighteen tests and full replay of 256 component fit sets passed; no upgrade is promoted. Its report is `F:/HABS_MAE_Math/RESULTS.md`. This is a zero-personal-rating development benchmark.

**Fixed relative-regularization follow-up (12 November):** plan **f4d0c3de4e227acdb1169ad07d948ae27ad08396cf2b0115431ac8fccc07d561** fixes one expansion confound using `alpha = 20 * current_weight / original_weight`. All original training pools, features, category prior, participant weights, eight evaluation IDs and 357 query keys remain unchanged. Scaled-alpha MAE is **2.24326 / 2.29084 / 2.29916** at **63 / 127 / 183** training-ID budgets, versus **2.23058** for the original 31-ID reference. The prespecified largest-budget gain is **-0.06858 (-3.07%)**, descriptive interval **[-0.13106, -0.00812]**, improving 2/8 IDs; both gates fail. Preserving the penalty ratio does not rescue this expansion policy. Six focused tests, all 32 full refits and independent closed-form checks pass (maximum difference 8.88e-16). All 1,428 scaled predictions and 1,428 fixed controls were frozen before scoring; every original fixed prediction matches. No closed/protected outcomes were opened. Checked report and figure: `F:/HABS_Expansion_RidgeScale_20261112/RESULTS.md` and `comparison.png`. Cohort composition and unverified cross-cohort human aliases remain limitations.

**Training-expansion drift diagnosis (12 November):** the frozen 32-fit predictions were decomposed into category-prior and theme-correction changes without scoring a new candidate or using held-fold query ratings. At 183 training IDs, the equal-ID average within-ID RMS prior drift is **0.6917**, versus **0.3588** for the fixed-alpha theme term and **0.2220** for the scaled-alpha theme term. Prior mean drift is +0.4111; the theme term partly cancels it, and clipping contributes negligibly. These are algebraic changes in predictions, not causal shares of error. Three checks and reconstruction of every frozen fit pass within 8.88e-16. The evidence supports an unscored hypothesis that retains the target-cohort category prior and centers donor training residuals within cohort; a query-prior-only anchor must remain a control. Report: `F:/HABS_Expansion_Drift_Diagnosis_20261112/RESULTS.md`. No new candidate performance or independent improvement is claimed.

**Validated, protected day-two pool (12 November):** all **36 previously unregistered cohort-1 IDs** pass the frozen public-input checks, yielding **1,911 complete trial keys**. All 72 metadata blobs match published hashes, and independent Decimal timing/video replay recovers every key. Seven of 1,920 rating-present rows lie before the released segment and two after it. All 36 have 35–63 ten-second complete trials. Their numerical ratings remain hidden from fitting/selection. The IDs-only saved-artifact audit found no matching IDs in 265 scoped outcome-bearing tables; its scope and cross-cohort-identity limits still apply. Separately, **29 already-registered development IDs** supply **1,598 same-cohort/day trials** after the same public-input rules. Only those development ratings were interpreted under an explicit guarded preparation plan; all rows and original continuous1..9 values are retained. Six metadata/data-guard tests pass. No predictive gain or official score is claimed. Registry v8 protections remain unchanged. Input report: `F:/HABS_Pending_C1_Day2_20261112/POOL_STATUS.md`; development data/provenance: `F:/HABS_C1_Day2_Development_20261112/`.

**Matched physiological contrast study (other chat, 12 November):** the completed fixed EEG/GSR/ECG crossed-comparison experiment keeps the unchanged reference. Selected contrast MAE is **2.24477** versus reference **2.23058**, gain -0.01419 with descriptive interval [-0.05048, 0.00790]. Selected ordinary correction scores **2.25960**. Auxiliary held-pair contrast metrics cannot replace original-scale arousal MAE. Full replay and independent fitted-objective/manifests checks passed; no upgrade is promoted. Report: `F:/HABS_Matched_Contrasts/RESULTS.md`. The separate response-geometry study also failed its primary comparison. Its predeclared fixed cross-modal ridge1 head has only an uncertain 0.00149 point gain on the same eight-ID benchmark and remains an experimental control, not a promoted improvement.

**Cohort-1 day-two transfer test (12 November):** the one day-normalized residual candidate was frozen under plan **2918bd114829e94bf95d2cc1b643191b64e3684867fbc26878efaaf27c6891d5**, then evaluated on **29 development IDs / 1,598 identical zero-rating queries** against ten prespecified controls. Every held ID across both days and all its video identities are excluded before every fit. Day-one donors are only the same cohort's 52 registered development IDs. The candidate scores **1.53690 MAE** versus **1.46412** for the strongest naïvely pooled combined-context control: gain **-0.07278 (-4.97%)**, descriptive interval **[-0.15391, 0.00604]**, 14/29 IDs improved. Both gates fail; the candidate is not promoted. Five focused tests, all 29 full refits, an independent category/weight/vocabulary/general-LU oracle, official-target checks and independent 319-score/paired-CI/gate calculations pass. All **17,578 prediction values** were frozen before scoring; maximum oracle difference is 1.78e-15, replay difference zero. The separate control contrast has only an uncertain 3.93% point advantage from pooling over the best target-only control (interval [-0.00990, 0.12744]); it is not a verified large gain. All 36 reserved IDs remain protected, with no numerical-rating exposure. This context-only benchmark does not establish physiological decoding. Report/figure: `F:/HABS_C1_Day_Transfer_20261112/RESULTS.md` and `comparison.png`.

**Completed personal sound-response experiment (11 November):** the personal sound-response model is fully refitted and independently verified under plan `d7ea87d4ea22c10c1c8d010ffee5351ef47d95164105005e61bf5dff21b1da5d`. All **50,184 new predictions / 1,728 scores**, inherited controls, training-only covariance/evidence calculations, own-ten budgets and participant/video exclusions pass. Every sound and constant-offset kernel selects zero variance in all 32 development folds. Its best first-ten result is **1.93514 versus 1.92028**; offline it is **1.45597 versus 1.45337**. Both gates fail. This establishes no additional sound contribution and opens no reserved outcomes.

**Fixed affect-content experiment:** fixed CLIP text directions may isolate useful affective visual content. The input plan `stimulus_affect_protocol.json` is frozen at **157ede526db2f1abd5d559c7e76b93db818cc4c0526acbb459b8cb763c5cd709**. Nine fixed contrast pairs, three templates per polarity and the existing five image vectors per clip yield **18 summary / 45 phase features**. All 54 text vectors replay exactly; all 244 projections, all 49,408 tokenizer vocabulary entries and the 54 prompt token sequences pass independent checks. No HABS outcomes or aggregate video-rating index are used to make these features. Feature SHA-256: **efcb4bec685080da10291447c6217b2bcb8aa314abdd76ef71b2441c19359138**. Input reproducibility is not prediction improvement. The separate predictive plan is frozen at **f432c538d5f417f5907c0eb840d79c51a10655993f5aeee445e857c8c17d4960** after a real-fold blinded preflight. The 32-ID evaluation, full refit and independent prediction/selection checks are complete: **144,976 new predictions / 4,992 scores**, compared with all **66,400 verified previous scores**. First-ten error is **1.93391 versus 1.92028**, gain -0.01363 with descriptive paired interval [-0.04118, 0.01327]. Offline error is **1.45021 versus 1.45337**, only **0.22%** lower, gain 0.00316 with interval [-0.00956, 0.01705]. Each setting improves 14/32 IDs and fails both gates. The small offline point estimate does not establish an improvement or justify fresh-test exposure. [Verified comparison figure](out/cohort4/stimulus_affect/readout/development_comparison.png).

**Personal affect-covariance experiment:** `personal_affect_metric.py` learns a 9-by-9 covariance of individual responses to the fixed affect directions. Twenty mixture-EM iterations use only outer-training residual cases, with equal-person per-trial weighting, half-diagonal shrinkage and fixed amplitude selection. It retains the exact semantic mean and nested priors. Isotropic, constant-offset and matching-joint controls distinguish learned directions from generic calibration. Four checks pass: direct observation-space Gaussian posterior/evidence and one-step EM agreement; recovery of a known response direction in unseen synthetic people; training-only bounded geometry; semantic inheritance, own-ten sensitivity, query blinding and exact zero/missing/unsupported fallbacks. Synthetic capacity is not a HABS result. The prototype is frozen at **00fa56fb6c40bdf94ab2aa8545668be5bd26c7534a5aa83f5ce9d69e503ecd28**. The real P323 preflight passes all four semantic-parent signatures, parent joint predictions and both allocation/query blinding checks. It computes no predictive error statistics. The full predictive plan is now frozen at **924a4b912101819acf594a471211b08029d12e4da0d8696769a9d13a39c89684**, binding 611 source/input digests. The full 32-ID refit and independent covariance/evidence/target/selection checks passed for **11,152 predictions / 384 scores**, against all **71,392** earlier scores. Independent metric, kernel and per-trial evidence differences stay below 5e-15. First-ten error is **1.94894 versus 1.92028**, gain -0.02866 with descriptive interval [-0.11687, 0.05498]. Offline error is **1.45438 versus 1.45021**, gain -0.00417 with interval [-0.01674, 0.00767]. Both improve 16/32 IDs and fail the gates. Learned response strength is positive in 12 training folds, but this does not translate into a reliable prediction gain. All old sources and held-out protections remain unchanged.

**Development input extension:** `stimulus_development_extension_protocol.json` is frozen at **0c7c5ae07ec7c49f37cd76a3bf04cc9c6154ecc6239150a1ed54e131c4df2c87**. All eight additional published containers (98,963,538 bytes total) pass full-file hashes; all 40 new frames pass fresh accurate-seek/single-frame replays. All 252 frame vectors, timings, 18-summary/45-phase features and manual affect projections pass verification; the original 244 rows remain bit-exact. No raw footage or decoded frames remain. Combined feature SHA-256: **ce3d73ee507e63650713b07d21563d6d62e1c4369a87bb0d0e8e1b3651481f1f**. This reads no participant outcome tables. A new exploratory larger-sample study may test the unchanged methods on the already-allowed 68-ID cohort-2 development pool; it must use all original 3,507 trial rows, 2,827 first-ten query keys, 2,451 common offline keys, all five old allocations, and the strongest 19,040 verified existing scores. Cohorts remain separate and globally distinct humans remain unverified. The separate exploratory 68-ID study is now running under plan **b810717463e04b97a9c8d4fcfa5be677854ecbaef3ac3ddf770daf08a33e05e4**, frozen after a real P159 outcome-blinded preflight and a read-only replay of all 724,632 parent predictions / 19,040 scores. All 52 fixed combinations are tested under all five frozen allocations: 784,264 new predictions / 21,216 scores, with 40,256 combined scores. All four baseline hashes and intended/joint parent predictions match. The full 68-ID evaluation, refit and independent prediction checks passed. A redundant parent-plan metadata field was omitted in final reporting; `finish_cohort2_affect_v2.py` resolves it from the already-frozen parent digest and writes versioned reports without changing the predictive plan, source, predictions or scores. The V2 paired comparisons are byte-identical to the original calculation. Independent selection across all **40,256 scores** passes. First-ten MAE is **1.42584 versus 1.43024**, a **0.31%** point gain, paired interval [-0.01545, 0.02442], 38/68 IDs better. Offline MAE is **1.35046 versus 1.35664**, a **0.46%** point gain, interval [-0.00202, 0.01472], 37/68 IDs better. Both gates fail; these are not reliable large gains. The authoritative report is `independent_verification_v2.json` under `out/cohort2_stimulus_affect/`; the original reporting failure is preserved. [Cohort-2 comparison](out/cohort2_stimulus_affect/development_comparison_v3.png). This remains separate from any later gated independent confirmation.

**Completed conditional-cue study:** `context_affect_readout.py` tests nine fixed visual affect directions with pre-task intended/default emotion-specific slopes, compared with global additive and matched group-offset controls. Four prototype tests, five additional full-study validation tests and real outcome-blinded preflight passed. Every outer/inner training-only transform, group vocabulary/count and weighted regression was checked with a separate linear solver; maximum raw-mean disagreement was 6.22e-15. All four inherited semantic signatures and 60,328 parent semantic predictions matched. The original 3,507 trials, five allocation policies, query subsets and own-ten budgets are unchanged. The full study under `out/cohort2_context_affect/study` completed all stages at 23:28 UTC on 11 November. Its conditional candidate is not promoted; full reproducibility is not predictive superiority. This study exposed no additional participant outcomes. Separately, all 14 additional eligible sessions are already closed under registry v7 after the transfer study documented above. The MAE-focused study running in the other chat is not duplicated here.

**Earlier independent test, before these IDs became development data:** ECG and pupil features were added and tested in cohort 2 with **24 training IDs / 1,152 trials and 16 held-out IDs / 762 trials**. The frozen 18-candidate selection procedure scored **1.666 MAE versus 1.662 for the training median**. EEG/EDA trees had the best point estimate, 1.656, but their gain over the median was uncertain; adding ECG/pupil did not establish an improvement. Five-rating calibration also failed to improve on the zero-rating procedure on the same 682 queries. Its 41 unit tests and independent replay of 19,454 predictions passed. Cross-cohort human overlap remains unresolved: this is a within-cohort-2 ID-disjoint evaluation, not verified globally new-person confirmation. See “Cohort 2: ECG and pupil extension” below.

**Current status:** Cohort-2 development remains 68 IDs and its 32-ID confirmation is closed. Cohort-4 development remains 32 IDs and its 15-ID confirmation is closed. Cohort-3 development remains 18 IDs; its eight-ID offline-allocation confirmation is now also closed. The current governance registry is `out/research_holdouts_v8.json`; all predecessors and scored-study sources remain immutable. Registry v7 additionally registers fourteen cohort-5 IDs as training-only for the separately documented expansion diagnostic; it creates no new independent evaluation pool. The 14 input-eligible sessions from the sixteen-ID candidate pool are now closed after the frozen transfer test documented above; the two input-ineligible IDs remain unscored. An initial frozen eight-ID cohort-3 comparison found **14.2% lower MAE versus first-ten calibration** in that setting. The subsequent reserved-ID/session transfer failed both cohort gates, so the initial estimate is not a validated general improvement or the project headline. It is not a new model gain on the unchanged first-ten task. The latest core suite reports **192 cases: 187 passed and five Torch skips**, with three subsequent content-readout, four personal-visual, four acoustic/cache and two CSV-verifier checks passing separately. The separate, unscored CBraMod input-protocol version correction is documented below.

**Earlier cohort-4 allocation confirmation:** Offline category-coverage calibration improved development MAE from 1.90615 to 1.54304 on 841 matched queries (19.05%). One subsequently frozen confirmation on **15 held IDs / 405 matched queries** scores **1.52659 versus 1.66092**, an **8.09% gain**. Its paired interval **[-0.07823, 0.35250]** includes zero, so the confirmation and large-gain gates fail. All 75 test scores / 2,025 predictions replay exactly, and independent official-target/budget/query/error checks pass. This changes which ten ratings are available; it is a separate offline allocation regime, not an improvement on the unchanged first-ten task or evidence of a physiological contribution.

## Model-matched calibration acquisition

`matched_calibration_policy.py` selects ten distinct calibration videos using the exact matched-theme residual covariance and heterogeneous category-noise profile used by the predictor. It averages greedy query-variance or Gaussian-standard-deviation reduction over the same 21 training-only noise temperatures. The SD criterion is an absolute-error proxy; it is not an exact noise-mixture MAE optimum. Selection receives metadata only. Restricting candidates to video identities already used by the original four policies preserves **all 206 shared development query identities**.

On **18 cohort-3 development IDs**, the SD/MAE-proxy policy scores **1.51742 MAE** against **1.57686** for the strongest of all **414 previous heads**. The reduction is **0.05944 / 3.77%**, descriptive paired interval **[-0.03563, 0.14857]**, improving **13/18 IDs**. The variance policy scores **1.53508**. The interval includes zero, so the development gate fails and **no new confirmation outcomes are opened**. The method is transferred unchanged to the other development cohorts, with each cohort fitted and evaluated separately.

`cohort3_matched_acquisition_study.py` refits and replays all **412 new predictions**, retains **85,284 hash-bound controls**, and verifies **85,696 total predictions / 7,488 scores**. Every outer fold also directly reproduces the old coverage predictor. Three real folds pass raw/calibrated query-label blinding. `verify_matched_acquisition.py` independently checks official targets, all outer/nested training-key exclusions, unchanged query sets, own-ten/video budgets, scores and selected paired intervals. The one-ULP effect of an additional CSV round trip is bounded by the explicit 1e-12 absolute control-comparison tolerance. Three focused allocation tests verify Gaussian risk updates, ten-video selection, label blinding and noise weights.

The completed **32-ID cohort-4 transfer** tests the same predictor and acquisition criteria on the original **841 common queries**, retaining all **403 earlier heads** and adding the transferred predictor under the three original allocations as stronger controls. The variance criterion scores **1.52913 versus 1.54304**, a **0.01391 / 0.90%** reduction, descriptive interval **[-0.03867, 0.06869]**, improving **16/32 IDs**. Its gate fails. Full replay verifies **4,205 new / 343,128 total predictions and 13,056 scores**. The separate verifier passes official targets, every query/budget exclusion, all outer/inner training-key hashes, matched control predictions, selected means and interval.

The **68-ID cohort-2 transfer**, on its unchanged **2,451 common queries**, retains all **123 earlier heads** and the transferred predictor under the original three allocations. The variance criterion scores **1.39131 versus 1.38135**, gain **-0.00996**, descriptive interval **[-0.03312, 0.01266]**, improving **32/68 IDs**. Its gate fails. Full replay verifies **12,255 new / 313,728 total predictions and 8,704 scores**. The separate saved-output verifier passes official targets, every query/budget exclusion, all outer/inner training-key hashes, retained controls, selected means, interval and gates. No cohort weights or targets are pooled, and no new acquisition confirmation is opened.

## Personal theme covariance follow-up

An input-only check finds that **61/206 cohort-3 common queries** share a pre-task theme with one of the matched-MAE policy's calibration videos, while the 18 development IDs contain 153 repeated-theme trial pairs. `personal_theme_covariance.py` therefore tests residual response correlation between different videos sharing a theme, beyond the existing personal intended-category prior.

The model splits the existing noise covariance into theme-shared and independent parts while preserving its diagonal. Each outer fold chooses a share from **0/.25/.5/.75** using only training-person-macro Gaussian marginal likelihood on the exact nested-OOF training residuals. The matched category covariance, semantic mean, noise grid, calibration allocations and query identities remain fixed. Missing themes have independent noise. Three focused checks cover recovery of known synthetic theme correlation, missing-theme independence/positive covariance, exact zero-share reference parity, and hidden-outcome invariance.

Training selects **zero share in 15/18 folds** and **.25 in three**. On the **433 first-ten queries**, the model scores **1.86344 versus 1.84929**, gain **-0.01415**, interval **[-0.07635, 0.05477]**, improving **8/18 IDs**. On the **206 shared offline queries**, its best head scores **1.51949 versus 1.51742**, gain **-0.00207**, interval **[-0.00615, 0.00054]**, improving **1/18**. Both gates fail. No theme-covariance benefit is established and no fresh outcomes are opened.

`cohort3_personal_theme_study.py` fully refits and replays **1,669 new / 136,727 total predictions and 9,666 scores**, with exact prior/nuisance signatures from the previous study, zero-share parity for all six allocations, and three real raw/calibrated query-label blinds. `verify_personal_theme_results.py` separately passes official targets, unchanged query sets and own-ten budgets, training-only share selection, retained controls, both selected means, intervals and gates.

## Joint personal intended/default response priors

This development experiment uses **only the existing 32 cohort-4 IDs / 1,427 trials**. The stimulus's predefined default category is available on every trial and differs from the intended category on **389 trials**. The dataset distinguishes this predefined stimulus label from the participant-specific expected category. Earlier models replaced the category grouping or blended separate predictions; `crossed_response_prior.py` instead learns a joint personal covariance across intended-category and default-category response effects.

Assignment and combined semantic Ridge20 nuisance bases use strict nested held-ID/every-video-disjoint residuals. Each joint prior extends the matched intended-only design with default-category coefficients and learns their full covariance, including cross-group terms, using regularized training-person posterior second moments. Shrinkage .1/.5 is fixed in advance. The matching intended-only mean and heterogeneous noise grid are preserved, isolating covariance structure. The matching intended-only model, under each semantic base and shrinkage, is a control; theme-only nuisance heads are additional controls. Missing/unseen query defaults receive the exact matching calibrated intended-only prediction.

Four focused tests pass: joint effects transfer between different intended categories in a controlled example, zero default covariance reproduces the old posterior, missing/unknown associations preserve exact fallback, and fitting is deterministic with positive covariance. The P323 real-fold preflight reproduces the old assignment/combined raw semantic predictions and the previous theme nuisance/prior fingerprints. Raw predictions and all 50 allocated heads are invariant to masking unallocated outcomes.

`cohort4_crossed_response_study.py` keeps the **1,106 first-ten queries** and separate **841 common offline queries**, including all five frozen allocations from the preceding transfer study. It retains **788,846 previous predictions** and adds **53,110 predictions**, comparing joint candidates against all **403 previous first-ten / 408 previous offline heads** and the new matching intended-only controls. Full refit replay verifies **841,956 total predictions / 27,872 scores**. `verify_crossed_response_results.py` independently passes official targets, query/budget exclusions, all outer and three nested-nuisance training-key sets, training-only default vocabularies, retained controls, selected means, intervals and gates.

On the unchanged first-ten task, the best joint head scores **1.95013 versus 1.92028**, gain **-0.02986**, descriptive paired interval **[-0.11776, 0.05406]**, improving **16/32 IDs**. On the offline common queries, the combined-mean joint .1 prior under the frozen MSE allocation scores **1.45597 versus 1.49105** for the strongest matching intended-only control, a **0.03508 / 2.35%** reduction, interval **[-0.00961, 0.08553]**, improving **17/32**. Both gates fail. These development-selected intervals do not establish a new model improvement or justify opening confirmation outcomes. The joint coefficients are predictive parameters; overlapping category groupings do not identify independent psychological mechanisms.

`cohort3_crossed_response_transfer.py` transfers the **same frozen family** to the existing 18 cohort-3 development IDs, with all 433 first-ten and 206 common queries unchanged. Cohort weights and targets remain separate. It retains every prior cohort-3 head and uses the six original/frozen allocations. Full replay verifies **16,690 new / 153,417 total predictions and 10,926 scores**, and `verify_cohort3_crossed_transfer.py` independently passes official targets, all outer/inner training keys, query/budget exclusions, training-only default vocabulary, retained controls, selected means, intervals and gates.

On cohort 3's first-ten task the best joint head scores **1.87614 versus 1.84929**, gain **-0.02685**, interval **[-0.12890, 0.05852]**, improving **10/18 IDs**. On the common offline queries it scores **1.60070 versus 1.51742**, gain **-0.08328**, interval **[-0.16970, -0.00223]**, improving **8/18**. Both gates fail. The cohort-4 point reduction therefore does not transfer to cohort 3. No new confirmation outcomes are opened.

`cohort2_crossed_response_transfer.py` tests the same frozen family on the **68 existing cohort-2 development IDs / 3,507 complete trials**. Predefined and intended categories differ on **1,066 trials**. It preserves all **2,827 first-ten queries** and **2,451 offline common queries**, fitting all nuisance means and personal priors within cohort 2. First-ten controls include all 41 earlier calibrated, 14 zero-calibration, 25 hierarchical and 12 multiday heads on exactly the same query keys; the offline comparison retains all 128 preceding heads. Matching new intended-only priors remain controls under all five frozen allocations. The P159 preflight passes raw assignment/combined parity, previous theme-prior/nuisance fingerprints, raw/calibrated query-label blinding and matched complete-trial control joins. Full refit replay verifies **150,820 new / 724,632 total predictions and 19,040 scores**. `verify_cohort2_crossed_transfer.py` independently passes official targets, all outer/three-nuisance inner training-key sets, query/budget exclusions, training-only vocabulary, retained controls, selected means, intervals and gates.

On cohort 2's first-ten queries the selected joint head scores **1.43171 versus 1.43024**, gain **-0.00146**, interval **[-0.01605, 0.01375]**, improving **34/68 IDs**. On the offline common queries it scores **1.35664 versus 1.36687** for the strongest matching intended-only control, gain **0.01023 / 0.75%**, interval **[-0.00319, 0.02311]**, improving **42/68**. Both credibility gates fail; no large joint-prior benefit or fresh confirmation is established.

## Joint-model calibration selection

The next targeted experiment aligns calibration selection with the joint response model. Its preceding MSE/MAE selector still used the older intended-only theme covariance. `crossed_calibration_policy.py` instead uses the full intended/default design and covariance, with the same 21 training-noise prior weights and heterogeneous observation variance. Four focused checks pass: zero default covariance reduces to the old selector, informative default covariance changes the selected trial, outcome fields do not affect selection, and distinct-video/covariance guards hold.

`cohort4_joint_acquisition_study.py` fixes the allocation prior to **combined mean / joint shrink .1**, selected from the preceding cohort-4 development study. This is further development on the same IDs, not an independent confirmation. Two greedy criteria target variance or Gaussian SD; both remain proxies. Restricting calibration candidates to the original three-policy calibration-video union preserves **all 841 common query identities**. The first-ten task is not changed or rescored by this experiment.

The real P323 preflight passes all **20 new heads**: two new allocations with four joint and six matching intended-only predictors each. All three nuisance/prior banks match the audited predecessor, and raw predictions, selectors and calibration predictions pass outcome blinding. The completed full run/replay retains **458 previous heads / 385,178 predictions**, adds **16,820 predictions**, and verifies **401,998 total predictions / 15,296 scores**. Its primary comparison includes the strongest previous method and every new matching intended-only control. `verify_joint_acquisition_results.py` independently passes official targets, query keys, the permitted calibration pool, own-ten/video budgets, exact nuisance/prior fingerprints, retained controls, selected means, interval and gates.

The best new head scores **1.47155 versus 1.45597**, gain **-0.01558**, descriptive paired interval **[-0.07163, 0.02874]**, improving **17/32 IDs**. Both the credibility and large-gain gates fail. Joint-model uncertainty selection does not improve on the preceding method; no confirmation outcomes are opened.

## Sequential response-adaptive calibration

`adaptive_calibration_policy.py` tests a different allocation mechanism: after each selected rating, it updates the latent response posterior and the 21-component noise-temperature weights before selecting again. A single-index callback is its only route to a held participant's arousal value. It greedily integrates the expected squared-error reduction in the query posterior mean using 64-point Gauss-Hermite quadrature per noise component. This is a model-based MSE criterion for an unbounded Gaussian mixture, a proxy for the production model's clipped mixture-median MAE, and does not claim a globally optimal ten-step plan.

Five focused checks pass: single-Gaussian utility agrees with its closed form; mixture utility agrees with independent scalar numerical integration; sequential means, covariances and noise evidence agree with batch conditioning; acquired responses change future risk; and only the selected ten ratings are read, with unread-outcome poisoning unable to change the choices.

The P323 real-fold preflight passes all 20 production heads, raw/selector/calibration outcome blinding and exact previous nuisance/prior-bank fingerprints. Along all ten actual adaptive states, increasing quadrature from **64 to 128 points** changes utility by at most **3.33e-16** and gives **zero higher-resolution selection regret**, within the predeclared 1e-4 tolerance.

`cohort4_adaptive_acquisition_study.py` keeps the same **32 development IDs / 841 common queries**, old calibration-video candidate pool and ten-rating budget. The fixed combined/joint .1 prior supplies acquisition uncertainty. A control precommits a schedule using clipped training-predicted responses, then calibrates production predictions with only its own ten actual ratings. This virtual-mean path is not presented as an optimal static design. The primary comparison tests the four adaptive joint heads against **all 478 previous heads, all ten virtual-path heads and six adaptive intended-only heads**. Full refit replay verifies **16,820 new / 418,818 total predictions and 15,936 scores**. `verify_adaptive_acquisition_results.py` independently passes official targets, fixed query/video budgets, actual ten-read versus virtual zero-read selection logs, sequential trace positions, exact preceding nuisance/prior fingerprints, retained controls, selected means, interval and gates.

The selected adaptive head scores **1.47069 versus 1.45597**, gain **-0.01472**, interval **[-0.07053, 0.02951]**, improving **18/32 IDs**. The gate fails. Relative to the virtual-path control, only **3/32 selected trial sets** change (8 ordered schedules change), averaging **9.906 shared selections out of ten**. Changed choices do not produce a gain. No fresh outcomes are opened.

## Alternative frozen EEG encoder: CBraMod

The next physical-feature experiment uses the authors' [CBraMod code and checkpoint](https://github.com/wjq-learning/CBraMod), whose architecture models spatial and temporal dependencies separately. Its published emotion-classification experiments do not establish transfer to this arousal-regression task. See the [primary paper](https://arxiv.org/html/2412.07236v6).

The code is pinned to **b9e961003214326972c567eff390e75b0287e32a**, and official Hugging Face weights to **500543c7e30bda1b22bfd51a49301b238dee21fd**, SHA-256 **0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178**. The original MIT code license and Apache-2.0 model-card metadata are retained. All **211 checkpoint tensors** load strictly and match, before removing the reconstruction head. Synthetic CPU inference is repeatable, batch/single outputs agree, and input changes affect the output. This checks feasibility only.

The first five chronological P323 development windows all pass real-input quality, independent MNE/pyEDFlib physical-scaling parity, single/batch feature parity and deterministic repeats, with all remaining encoder tensors unchanged. The encoder environment uses the existing core environment for the independent native EDF read; no environment packages are changed. No outcome columns are read or scored.

`cbramod_features.py` reuses the exact frozen HABS LaBraM preprocessing and 62-channel order, producing **600 global features** (token mean, temporal standard deviation and late-minus-early response). `cbramod_regional_features.py` adds the same summaries for the three original EEG regions, for **2,400 features including the global prefix**. Six focused checks cover known temporal/spatial values, exact global-prefix parity, unchanged legacy region definitions, missing-channel/boundary failures and invariance to signal outside the measured window.

The active target-blind extraction protocol is **`cbramod_protocol_v2.json`**, executed with `extract_cbramod_v2.py`; it preserves all **32 development IDs / 1,427 trial rows** and missing-feature fallbacks. Raw/map/manifest/model/source/cache hashes are bound. A v1 input snapshot was created before an exact-zero regional assertion was inspected; it failed on **2.78e-17 floating-point roundoff**. Before any full extraction or performance scoring, that assertion was corrected to **1e-12 absolute tolerance**. The original test bytes, v1 protocol and extractor remain archived/preserved; the v2 wrapper binds the corrected test and records identical raw files, manifest, model and pooling rules in `protocol_v2_supersession.json`. No previously scored study or held-out protocol changes.

Extraction and the independent `verify_cbramod_features.py` audit are complete: **1,419 / 1,427 rows have usable EEG**, and all 1,427 remain in the benchmark. Every raw/cache hash, marker/video/onset key, all 1,427 BDF marker timings, all 32 physical-scaling comparisons and first/last-window feature replays pass. A separate fixed readout study must precede any predictive-performance claim.

`cohort4_cbramod_readout_study.py` tests the two fixed encoder summaries with raw or fold-local participant normalization. Before any scoring, a boundary check found that some ten-second metadata-onset windows extended beyond short videos. The readout therefore applies the existing measured-BDF `fixed10_safe` rule, including its 50 ms guard, **before normalization or fitting**: **1,265 encoder windows are eligible**. The extraction caches remain unchanged and all 1,427 trials remain in the benchmark. The initial unscored preflight is preserved separately.

Matching semantic, sensor-quality and legacy scalar controls share all availability information. Each full predictor gets its own nested, ID/video-disjoint residual prior; unavailable EEG queries return the exactly matching quality-only prediction after calibration. Six focused checks pass for outcome blinding, fold-local normalization, strict inner exclusions, training-only imputation, exact calibrated fallback and measured-window masking. The unchanged 1,106 first-ten and 841 offline common queries are compared against all previous controls; no protected outcomes are opened.

The measured-interval-guarded real P323 preflight passes all heads and outcome-blinding checks. The readout plan is frozen at SHA-256 **8d9a7af9163191e8ec046c912fcc244480c8f654e1dcaa3a2e8dc811466a467a**. The full 32-ID development run, full model-refit replay and independent result audit are complete. The plan specifies **89,216 new / 964,812 total predictions and 32,224 participant scores**, including all previous controls. No competition workflow or remote repository is changed.

The strongest EEG candidate fails in both regimes: first-ten **1.97687 vs 1.92028 MAE**, gain **-0.05659**, descriptive interval **[-0.10481, -0.00988]**, improving 9/32 IDs; offline **1.51614 vs 1.45597**, gain **-0.06017**, interval **[-0.09593, -0.02666]**, improving 6/32. Both gates fail. The independent audit verifies all **964,812 targets / 32,224 scores**, exact missing-window calibrated fallbacks, nested ID/video exclusions and unchanged prior controls. No new confirmation outcomes are opened.

### Personal signal-response prototype

`personal_signal_kernel.py` implements a separate response model: a person's ten ratings update a signal-dependent covariance, allowing their physiological response to differ from the population average. It adds a sensor-quality covariance shared with the matched control, then a scalar or EEG covariance. Both contributions select a strength from **0 / 0.25 / 1 / 4** using training-person evidence only; zero signal strength returns the exact quality control. Linear and RBF kernels use training-only PCA with at most eight components, after fold-filtered participant normalization. This is an empirical-Bayes training criterion, not held-out evidence.

Six focused checks pass for positive-semidefinite kernels, training-only projections, direct Gaussian conditioning and likelihood calculations, zero-signal shrinkage, query-rating blinding and exact missing-signal fallback. The real P323 preflight passes **16 heads across the two allocations**, without computing predictive-error statistics. `cohort4_personal_signal_study.py` retains the same measured-window masks, nested semantic mean/prior, own-ten budgets and query keys. The preceding population-readout study and independent audit have finished, allowing all those predictions to become matched controls; the controlled v2 plan is described below. No protected outcomes are opened.

Before any personal-kernel performance scoring, two controls were added in **`cohort4_personal_signal_study_v2.py`**: a constant-offset covariance and a nonlinear sensor-quality covariance. A constant kernel can improve ratings without EEG information, as an analytic check demonstrates. A second check proves the original eight heads per allocation stay identical while the two controls are added. The original v1 sources and unscored plan are preserved unchanged (plan SHA-256 **c1437c0c3600c50c61b740874f6bc458416763fa92d3829aab5f354886f3bcd5**). V2 compares EEG against these stronger controls as well as every previous model. Its real P323 preflight passes all 20 heads with query ratings hidden. The predictive plan is now frozen at SHA-256 **bacd8110ffb2c800eb913276e156961cc011f0b8d7307ee23c18602c6c4d69df**. The full development run and refit replay are complete: **27,880 new / 992,692 total predictions and 33,184 participant scores** are verified. The original independent checker stopped because an exactly tied candidate had a different name from `idxmin`. Its frozen source remains unchanged; `verify_personal_signal_results_v3.py` independently checks every target, score, exclusion and fallback, allowing any **exact** minimum-error tie and rejecting worse or wrong-family selections. Predictions and selected models are unchanged. This corrected audit passes.

Every physical kernel selects **zero signal strength in all 32 folds**. First-ten MAE is **1.95013 vs 1.92028**, gain **-0.02986**, interval **[-0.11776, 0.05406]**, improving 16/32 IDs. Offline MAE is **1.45597 vs 1.45597**, with no gain. Both gates fail; no fresh outcomes are opened.

### Full channel and time detail

The authors' [example](https://github.com/wjq-learning/CBraMod#-quick-start) flattens all channel/time tokens for its classifier. Our pooled representation averages much of that detail, so a new experiment retains **62 channels x 10 time patches x 200 values = 124,000 features**. This is a frozen-feature/kernel experiment, not their end-to-end fine-tuning procedure.

`token_kernel.py` passes three checks for lossless coordinates, fold-local feature centering and weighted kernel/primal Ridge parity. `preflight_token_details.py` passes four real, measured-safe P323 windows: all original 2,400 pooled features reconstruct, full token coordinates are preserved, repeats and encoder weights stay unchanged, single/batch inference agrees, and raw feature dot products match direct float64 calculations. No outcome columns or predictive errors are read.

The input-only **`cbramod_tokens_protocol.json`** is frozen at SHA-256 **d80236be6242ba8d5e370d16ca8aef2b0b4da4b9515a5ec902d4fbe9a679784d**. It retains all **1,427 rows / 32 development IDs**, including **1,265 eligible EEG windows**, with exactly the existing masks and preprocessing. Extraction, raw-Gram construction and independent feature verification are complete. The audit verifies every raw/map/vector hash, all 1,427 identities and masks, reconstruction of all 1,265 old pooled features, first/last full-vector replays for all 32 IDs, all raw-Gram entries, diagonals and independent pair checks. The encoder weights remain unchanged.

`token_mean_readout.py` adds raw or within-participant token kernels with fixed Ridge penalties **0.1 / 1 / 10**, and separate matched personal priors for each full predictor. Three focused checks pass for exact inherited semantic/quality means, query-outcome blinding, response to a real synthetic signal, zero contribution from constant tokens, nested exclusions and exact calibrated missing-window fallback. The core suite at this freeze reports 189 cases / 184 passed / five Torch skips. The real P323 preflight passes all heads and outcome-blinding checks, with exact inherited semantic/quality raw, nested residual and prior signatures. The predictive plan in `cohort4_token_mean_study.py` is frozen at SHA-256 **0339b9621aa6db5265432963995073e09741f58b74cd7922b4abcc46007ad09a**. The completed 32-ID comparison, full refit replay and independent audit verify **1,081,908 predictions / 36,256 participant scores**, retaining all 992,692 previous controls and the same **1,106 first-ten / 841 offline query keys**.

The best full-token first-ten candidate scores **1.95428 versus 1.92028 MAE** (gain -0.03400, descriptive paired interval [-0.05640, -0.01017], 7/32 IDs improved). The offline candidate scores **1.46828 versus 1.45597** (gain -0.01231, interval [-0.02531, 0.00233], 9/32 improved). Both gates fail. Preserving all channel/time tokens does not improve this frozen-feature family on the development benchmark; it does not establish that EEG contains no useful information.

`diagnose_token_model_range.py` also reports an explicitly impossible development-label oracle, solely to assess the range of the existing model family. Perfectly choosing one model per person gives only about 2.5% over the best offline reference. Even the broader convex prediction-envelope bound only barely allows 20% offline. These are diagnostic bounds using query answers, never deployable predictors or measured improvements.

### Newly released stimulus clips

The organizer's [November 10 dataset revision](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion/blob/3fea05994e17494a4da6b1d50ad7b7e8d4cdb096/DATASET.md) adds 256 stimulus videos. All **6,829 legacy recording/map/metadata/table files**, including the three root label/marker/participant tables, have unchanged Git identities relative to the pinned research release. Existing scored protocols and inputs retain their original revision. The clip release does not supply cross-cohort human identity mapping.

**The raw clip index contains aggregate arousal/valence ratings and modal reported emotions.** Only its header was inspected; those values are excluded. `stimulus_metadata_only.csv` and `cohort4_development_stimuli.csv` retain an explicit metadata allowlist. `stimulus_visual_features.metadata()` rejects an index with any unexpected column before processing rows. No aggregate outcomes, trial/participant counts, filename, duration or category is a pixel-model covariate. The sanitized development manifest covers **244 clips / all 1,427 existing cohort-4 development trials**. Its published content checksums have no exact-byte duplicates; perceptual duplicates and external pretraining overlap remain unresolved.

The frozen visual-only [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) encoder uses official code revision `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`, official weights SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`, and a checksum-verified portable decoder. No existing Python environment was changed. The real yoga-clip engineering probe verifies all **152 visual checkpoint tensors / 87,849,216 parameters**, changing-image response, repeatability, batch/single-frame parity and unchanged weights. No participant outcome file is read by the input pipeline. Source footage and frames are processed locally and removed from the pipeline's own verified temporary directory; only feature vectors are retained.

`stimulus_visual_protocol.json` is frozen at SHA-256 **aa7679233bfd8982e751d62c64a38a52cf43d5b6adc59817b6d13f3900e27c37**. It fixes five frame centers within the first min(asset duration, 10 seconds), retaining all **5 x 512** embedding coordinates. Asset and actual decoder durations must agree. The exact playback offset is not established, so this represents the assigned stimulus rather than a claim of frame-perfect watched-video alignment. Extraction and independent verification are complete under `out/cohort4/stimulus_visual/`: all 244 cache hashes, identities, shapes, norms and sample times match, the combined array reproduces every cache exactly, and **115 frames from 23 fixed clips** replay using accurate seek and single-frame inference. All encoder parameters remain unchanged. Feature-array SHA-256 is **0e4ef5b61d05e808043f036d646b3184490a66c3a4c51982ae276eddb166c1a7**. No footage or frames are retained. A target-free screen finds no identical full visual representations among the 244 clips; this does not prove perceptual uniqueness or resolve external pretraining overlap.

A transport read error stopped the first downloader after 154 complete clip caches; the dependent sequence stopped before any predictive work. `network_resume_01.json` records verification of all 154 cache identities/checksums, unchanged frozen input sources and preservation of both failed logs. The stopped wait state was archived, and the same extractor resumed from those caches under the same protocol. The resumed coordinator permits up to three attempts per input stage only for explicit HTTP transport exceptions; data/model assertions stop it immediately. Each attempt has its own log. This changes transport orchestration rather than features, sampling, model weights or evaluation settings.

`stimulus_mean_readout.py` and `cohort4_stimulus_mean_study.py` compare mean-frame or ordered-frame embeddings, fixed Ridge 0.1/1/10, pixel-only or inherited context-plus-pixel population means, and a separate matching nested personal prior for each mean. Three focused tests passed for exact duplicate-compression equivalence to ordinary weighted Ridge, unused-row poisoning, hidden-query-label blinding, constant-image controls, strict nested exclusions and the own-ten-label budget. The predictive plan is frozen at SHA-256 **84abc6058f8e9f2574cae966e2d9856191ca7d33a6add649394ca00b7ba85e02**.

`run_stimulus_mean_sequence.py` completed the real preflight, predictive freeze, 32-ID comparison, full refit audit and independent verifier after the input recovery. The audits verify **1,238,036 predictions / 41,632 scores**, all official targets, outer and inner held-ID/every-video exclusions, query identities, own-ten budgets and unchanged **1,081,908 previous control predictions**. Neither image-model gate passes. Positive gain below means lower candidate MAE.

| Regime | Image candidate MAE | Strongest control MAE | Gain and descriptive paired interval | IDs improved |
|---|---:|---:|---|---:|
| First ten, 1,106 queries | 1.93769 | 1.92028 | -0.01742 [-0.10588, 0.06731] | 15/32 |
| Offline MSE ten, 841 queries | 1.47248 | 1.45597 | -0.01651 [-0.03816, 0.00733] | 10/32 |

The first-ten image winner uses pixel-only ordered-frame Ridge10 with joint calibration; the offline image winner uses context-plus-ordered-frame Ridge10 with joint calibration. These completed results do not establish a visual-content benefit over the existing controls. This is a new content-input regime, and any later content benefit would still be distinct from a physiological contribution. No reserved outcomes are opened.

`personal_visual_kernel.py` implements a **separately frozen follow-up**: individual response functions over similar visual content, conditioned on exactly ten own ratings. Three base means are fixed before any parent image-model results: semantic, quality and context-plus-mean-image Ridge1. Each receives its exact matching nested full-mean residuals, joint-category/noise prior and training-only empirical-Bayes covariance strength. Mean/ordered-frame cosine and RBF kernels are compared with constant-offset and nonlinear quality controls. The model uses training-fold centering of pixel features; filenames remain join keys. Four checks pass for a learnable synthetic visual response, an independent geometry/width calculation, identical parent priors, hidden-query-label blinding and exact zero-strength/unknown-default fallbacks. This establishes engineering behavior, not a measured arousal-prediction improvement.

The nomination in `out/cohort4/stimulus_visual/personal_kernel/prototype_nomination.json` is SHA-256 **10dbb0fd4c05879fd420462d07e8bc028138f79eb552e3b85278f11734467f7b**, records that the parent predictive plan did not yet exist, and binds the prototype sources and four-test log. These sources remain immutable. `cohort4_personal_visual_study.py` passed the real P323 preflight, exactly matching parent full-mean priors and predictions and verifying hidden-query-label blinding. A separate check passes all **32 real fold orders / 64 train-only visual geometry and width calculations**. Its predictive protocol is frozen at SHA-256 **5ab8bcaf434256e1204e2b206e993f11ba07e4232ad7759df1e3ab5f008a89b1**. The full comparison and refit audit are complete; corrected independent checker version 2 also passes. It retains all 1,238,036 verified parent predictions and adds **24 personal-visual/control heads per allocation**, giving **1,304,948 predictions / 43,936 scores**. Its visual candidates must beat the strongest existing content and nonvisual controls on identical queries. It is visual-content personalization rather than a physiological contribution. All closed and protected participant outcomes remain untouched.

The personal-visual comparison does not improve the benchmark. Its first-ten winner scores **1.95013 versus 1.92028 MAE** (gain -0.02986, descriptive interval [-0.11776, 0.05406], 16/32 IDs improved). Its offline winner scores **1.45597 versus 1.45597**, exactly zero gain, zero interval and zero IDs improved. All four visual covariance variants choose **zero strength in all 32 folds for each of the three base means**. Both gates fail; no confirmation participant is opened.

The full refit verifies **1,304,948 predictions / 43,936 scores**. The original independent checker stopped on a saved-parent CSV difference of 4.44e-16 because it used bitwise equality at that one comparison, while the frozen protocol specifies 1e-12 absolute tolerance. The original checker and failed log remain unchanged. `verify_personal_visual_results_v2.py` applies the declared tolerance only to the saved-parent comparison; within-study zero-strength, missing and unknown-default fallbacks retain exact equality. Its two checks reject excessive differences, invalid shapes and nonfinite values. It independently verifies every target, budget, exclusion, visual geometry/width, EB choice, fallback, retained control and score. Maximum parent CSV difference is **8.88e-16**. V2 SHA-256 is **2358ce7c067d48d16e957d31412f224472cd653c608c9fc4b812bc361be9b18a**. Recorded hashes confirm predictions, selection, refit proof and the scored protocol are unchanged.

An input-only transfer-coverage check reads exactly participant, day, cohort, marker and video columns. The existing **68-ID / 3,507-complete-trial cohort-2 frame** uses 251 videos; **18 cohort-3 IDs / 616 nominal day-one rows** use 219 videos. The latter remains a metadata screen, not a replacement for the 613-trial recorded eligibility rule. Their union needs **eight clips / 98,963,538 bytes** beyond the current cohort-4 cache; every asset maps to an official published checksum. `out/dataset_release_20261110/development_cohort_stimulus_coverage.json` and `additional_development_stimuli.csv` record the mapping. No additional footage, rating columns, closed-test outcomes or protected-participant outcomes are loaded. Any eventual transfer must use its own verified complete-trial frame and frozen protocol, fit cohorts separately, and preserve every held-ID/video exclusion. Shared videos do not establish whether people overlap across cohorts.

### Assigned-stimulus acoustics

Three preselected engineering clips have usable sound and exactly repeatable decoding. `stimulus_audio_features.py` produces **136 global / 680 five-phase acoustic features** from 48 kHz mono audio: 64 log-mel means/standard deviations and eight RMS, zero-crossing, spectral-shape, entropy and flux descriptors. Three focused checks pass for silence, frequency/level/temporal response and preserved synthetic delayed-stream timing. One cache integration check retains a valid silent stream, represents absent audio explicitly, preserves row order and rejects a corrupt resume cache. Three real aligned-audio probes reproduce both waveforms and features exactly. These are input checks, not prediction gains.

The input-only **`stimulus_audio_protocol.json`** is frozen at SHA-256 **8d73cb7d82c3a8ccd44b9a22abff1f80d595c95c1f6464d744787209f7f790aa**. It covers the same **244 clips / 1,427 cohort-4 development trials**, samples the first min(asset duration, 10 seconds), preserves leading/trailing silence on the assigned-video timeline and reads no participant outcomes or aggregate rating index. Extraction and independent input verification are complete under `out/cohort4/stimulus_audio/`. All **244 clips have audio**; every cache, waveform length, availability flag and combined feature row matches. Every feature is recomputed from its private waveform, every global RMS descriptor passes an independent framed-dot-product oracle, and **24 source clips** are freshly downloaded/checksummed and waveform-replayed. Combined feature SHA-256 is **daaf67d5f165e46290ab4c01067aabd581f1bb532bec276667865d8885be1cdf**. Original containers and frames are removed; processed first-ten-second mono waveforms are retained privately in ignored output for reproducibility and future audio models. No sound is played or published. Missing streams remain explicit unavailable rows, and future models must return the matching calibrated baseline for unavailable audio without removing trials. Exact participant playback offset and listening volume remain unknown. A separate frozen predictive protocol is required before acoustic-model scoring.

`acoustic_mean_readout.py` preserves continuous sound level with training-fold column standardization and fixed Ridge penalties **20 / 100 / 1000**, rather than row normalization. It compares global/temporal acoustics with population-median or combined-semantic raw means and a separate matching nested personal prior for each full mean. Three focused checks pass for exact duplicate-compression/full-trial weighted Ridge agreement, preserved level information, unused-row poisoning, hidden-query-label blinding, nested ID/video exclusions, the own-ten budget and exact calibrated missing-audio fallback. There are **13 means / 52 calibration combinations** per allocation.

The real P323 preflight passes all 52 combinations in both regimes, matches the parent semantic mean/residual/prior signatures and verifies raw/calibration query-label blinding. The predictive plan is frozen at SHA-256 **62146b92f0f38d3d393364103190d99a2ac64a501a5f6f08d3dd1c6dd533f514**. All **1,449,924 predictions / 48,928 scores** now pass full refit and independent verification, retaining the **1,304,948 previous predictions** unchanged. The best linear-acoustic model scores **1.94362 versus 1.92028** on the unchanged **1,106 first-ten queries**, and **1.47199 versus 1.45597** on the **841 offline common queries**. Both are worse than the strongest controls, and both gates fail. No reserved outcomes are opened. The parent control provenance binds the corrected personal-visual verifier V2 and its unchanged-artifact ledger.

The follow-up, `cohort4_nonlinear_acoustic_study.py`, tests **RBF kernel regression and shallow gradient-boosted trees** on the verified sound features. The kernel preserves absolute level with training-only column scaling and a training-only distance width. The trees use 48 global/phase physical descriptors and either squared or absolute loss, with the pinned zero-tie loss correction already checked in earlier studies. Fixed quarter/full residual blends give **15 means / 60 calibration combinations** per allocation, including semantic and weighted constant mean/median controls. Each full mean gets its own nested held-ID/every-held-video residual prior. Three focused checks pass, and the real P323 preflight reproduces the inherited semantic priors. The frozen plan is **59ad47df173778e297ac04e8527f7a8a65ac259757d260d342d4bf0dff159722**. All **167,280 new predictions / 5,760 scores** now pass full refit and independent verification, with all **48,928 historic scores** retained by unchanged reference. The best nonlinear model scores **1.94121 versus 1.92028** on first-ten queries, and **1.45541 versus 1.45337** on offline common queries. Both gates fail. The stronger offline control is a weighted constant residual median with matched personal priors; this small offset benefit does not establish a sound-feature contribution. [Estimator reference](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html).

The next input branch uses **PANNs CNN14**, trained on AudioSet sound events, to represent patterns beyond the hand-built acoustic summaries. The [publisher's weights](https://zenodo.org/records/3987831), licensed CC BY 4.0, match published MD5 `541141fa2ee191a88f24a3219fff024e` and SHA-256 **0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31**. The four required MIT source definitions match revision `d2f4b8c18eab44737fcc0de1248ae21eb43f6aa4` exactly at the syntax-tree level. All **84 checkpoint tensors / 81,837,071 parameters**, including the three original frontend banks, load strictly and remain frozen. The inference interface preserves the original torchlibrosa 0.0.4 reflect padding and log-power calculations without installing packages. Three DSP checks and one cache check pass. The same three engineering clips give exactly repeatable features and agree with a separate NumPy FFT calculation; global pooling also replays exactly.

The input-only plan `stimulus_panns_protocol.json` is frozen at **b37fdddd72d83ae9e38df74ce72b25c13e392fea1066353313e2fa226ba40fa5**. Extraction and independent verification are complete for **all 244 clips**, using the existing private 48 kHz waveforms with no further source-video downloads or participant outcome reads. Every input waveform/cache and output cache hash, key, shape, dtype, availability flag, finite value, probability bound and combined row passes verification. **24 independently replayed clips reproduce every vector exactly**; weights, source and environment remain unchanged. Combined feature SHA-256 is **cf4a4bc3a30799c7b8f80c7f4d176576b52258e0d7271232058d50552aef4201**. Global features have 2,048 embedding dimensions and 527 event probabilities; five relative latent-time phases are also retained. These phases inherit full-clip context. Silence stays valid and absent audio stays explicit. AudioSet pretraining could include the underlying public footage; content novelty against pretraining is unverified. Playback offset and listening volume remain unknown. These input checks establish reproducibility, not prediction improvement.

Before the current nonlinear comparison produces results, the first learned-audio readout is nominated in `out/cohort4/stimulus_panns/readout/prototype_nomination.json`, SHA-256 **96f8088fecfb69f28bcc2968057183859e309efdb5585ebb9e46b14d8c476713**. `panns_mean_readout.py` reuses the exact verified weighted Ridge and matched-prior procedure for global embeddings and event probabilities, with fixed penalties 20/100/1000 and both population/semantic raw means. One integration check verifies exact agreement with that procedure, correct view bindings and calibrated missing-input fallback. This is a prototype nomination; a full input audit, real-fold preflight and separate predictive plan are required before evaluation. No new prediction gain or reserved-participant result is claimed.

The subsequent real P323 preflight passes all **52 combinations in both allocations**, reproduces the parent's semantic mean/residual/prior signatures and verifies raw/calibrated query-label blinding. The full predictive plan for `cohort4_panns_mean_study.py` is frozen at **4a260227319a6861f0d6449712fa82a3d0de4f6d0bf2765a63e9d00da02555d0**. All **144,976 new predictions / 4,992 scores** now pass the full 32-ID refit and independent checks on the unchanged query identities. Three additional checks reject a failed independent control audit, a different control plan and candidate scores changed after verification. The prediction proof retains a digest of every scored artifact across the wait for control verification.

Final selection includes all **54,688 historic scores**, including all **5,760 nonlinear-acoustic scores** after that prospectively bound study passed both audits. The new run held a durable process handle to that specific control coordinator and waited for its verified results before comparing models. Its output ledger binds the control artifacts; the separate selection pass verifies the strongest baseline, paired interval and unrounded gates across **59,680 combined scores**. The best pretrained-audio candidate scores **2.12234 versus 1.92028** on first-ten queries, and **1.82446 versus 1.45337** offline. Both differences favor the baseline, with paired intervals entirely below zero for gain. Both gates fail, and no reserved outcomes are opened.

`diagnose_panns_geometry.py` subsequently reproduces **all 416 original raw-mean signatures** without query outcomes or new error calculations. It finds severe held-clip extrapolation after per-coordinate scaling: maximum absolute training z-scores reach **1,699 for embeddings / 1,297 for tags**. Raw context predictions at penalty 1000 span **−29.17 to 48.14** for embeddings and **−19.75 to 25.52** for tags. The supplemental column audit confirms that dropping `rating_arousal` leaves no outcome columns in the predictor frame. These diagnostics motivate a different normalization; they do not prove its predictive benefit.

The unscored replacement, `panns_cosine_readout.py`, reuses the previously verified centered/unit-row Ridge solver on only the currently selected finite clip rows. Training-trial centering occurs after each ID/video exclusion, followed by row L2 normalization, without per-coordinate whitening. Fixed penalties **0.1 / 1 / 10**, both raw means and separate matching nested priors again give 13 means / 52 combinations. Three focused checks pass for full-trial/compressed Ridge agreement, bounded rare-coordinate extrapolation, unused-row poisoning, semantic-prior inheritance, query blinding, own-ten sensitivity, constant-input controls and exact missing-input fallback. Its prototype is frozen at **e453dc755c4f7a706b21c30d02dd2a4fc4a5bb873d07e23f8ce66aea066b4092** under `out/cohort4/stimulus_panns/cosine_readout/`. It still needs a real-fold preflight, a full predictive plan and a complete evaluation against all 59,680 existing scores. No replacement-model gain is claimed.

That prototype's subsequent predictive plan is **bba94f6491a0f160ec4e8d427b1b295729f2f30d7581d1ecad4b9c36761151f8**. `cohort4_panns_cosine_study.py` passes the real 52-head/two-allocation preflight, full 32-ID refit, official-target/ID/video/budget/fallback/score checks, immutable prediction/control ledgers and final independent selection. It verifies **144,976 new predictions / 4,992 scores**, retaining all **59,680 previous scores** by unchanged reference for **64,672 combined scores**. First-ten MAE is **1.93514 versus 1.92028**, with gain interval **[-0.11249, 0.07991]**. Offline MAE is **1.47353 versus 1.45337**, interval **[-0.04002, -0.00074]**. Normalization removes most of the earlier degradation, but both strongest-baseline gates fail. No reserved outcomes are opened.

The completed-menu diagnostic, `diagnose_audio_model_range.py`, uses development query errors to construct an explicitly **unattainable per-person oracle**, rather than an evaluated predictor. Even selecting the best of 1,238 completed offline procedures separately for each person would leave error 1.21239 versus the best fixed procedure's 1.45337: 16.58% hypothetical headroom within that finite menu. The corresponding first-ten bound over 783 procedures is 1.51545 versus 1.92028, or 21.08%. These are **not achieved gains**, open no test gate and do not bound new functions or mixtures. They motivate testing new personal response functions instead of relying solely on selection among completed procedures.

`personal_audio_kernel.py` is the next, unscored prototype. It conditions a sound-response covariance on exactly ten own ratings, with fixed semantic and bounded-audio raw means. Four centered embedding/tag cosine/RBF kernels use training-only widths and a fixed variance grid **0 / 0.25 / 1 / 4**, selected by equal-person training evidence. Each base retains its matching nested full-mean priors; joint-reference and constant-offset controls separate rating calibration from sound-pattern effects. Zero strength, unsupported defaults and missing audio return the matching calibrated reference exactly. Four synthetic checks pass for geometry/widths, recovery of a known individual response, inherited priors/parent predictions, query blinding and calibration/fallback rules. The prototype is frozen at **bed77b2aaf5b40dedc5a13136de8f90bad97742a310f3d64c245a639a9752e4d** under `out/cohort4/stimulus_panns/personal_kernel/`. Its 18 heads would add 50,184 predictions / 1,728 scores to 64,672 controls. A new real-fold preflight, predictive plan and complete participant evaluation remain necessary. Synthetic capacity is not a competition-data gain.

## Additional protected session pool

A presence-only screen of the pinned dataset inventory identified 16 unused candidate IDs. Exact official-label start-marker/video joins and original complete-video rules admit **14 sessions: ten in cohort 2 and four in cohort 3**, mostly on day 2. The two cohort-4 candidates have no matching official marker keys in either CURATED or PREPROCESSED metadata and are excluded without inventing labels. This establishes input eligibility, not a new-person result; cross-cohort human overlap remains unknown.

The input-only manifest is frozen at `out/additional_participant_pool/input_protocol.json`. The canonical v5 registry protects **all 16 IDs** from development and reserves the 14 eligible sessions. Candidate arousal values are removed before numeric parsing; the saved input tables contain missing arousal throughout. The legacy four-policy feasibility allocation leaves 290 cohort-2 and 39 cohort-3 queries, which are not final test specifications. No method has yet been selected or authorized for numeric exposure under this input-only protocol. A separate frozen confirmation protocol is required first.

`candidate_nested_feasibility.py` and a separate recomputation verify that **all 14 sessions** also retain enough development rows and IDs for nested held-ID/every-video-disjoint semantic nuisance fitting. All outer and inner training-key hashes are checked; candidate arousal remains missing and no candidate model is fitted. This is structural availability, not a method-specific successful-fit or outcome result. The additional proof files are `out/additional_participant_pool/nested_input_feasibility.json` and `nested_input_independent_verification.json`; the original input-only protocol and v5 registry remain unchanged.

## Expanded development experiments, 9 November

The 28 added development IDs were selected by cohort and file availability before inspecting their outcomes. All 84 new files (7.43 GiB) passed expected-size checks. The feature audit reconciles 1,330 additional official ratings with raw-bound timing manifests and metadata video identities, without substituting metadata ratings. It verifies all four feature-cache families and confirms that none of the 32 reserved IDs was extracted. Cross-cohort human overlap remains unknown.

Coverage matters: the complete-trial context benchmark contains 3,507 day-1 trials, whereas the physiological-window benchmark contains 3,244. Their MAEs must not be compared as matched results.

| Development comparison | Candidate MAE | Matched control MAE | Interpretation |
| --- | ---: | ---: | --- |
| 68-ID complete context: hierarchical category/noise inference | 1.46085 | 1.46253 robust category calibration | Gain 0.00168; paired interval spans zero |
| Same 3,507 day-1 queries, adding 3,100 day-2 training ratings from 60 development IDs | 1.45910 | 1.46085 day-1 hierarchical calibration | Gain 0.00175; paired interval spans zero |
| Original 40-ID physiological benchmark: supervised auxiliary-valence EEG readout | 1.41698 | 1.41250 category calibration | Auxiliary targets did not help |
| Original 40-ID physiological benchmark: respiratory/eye-motion extension, zero ratings | 1.50794 | 1.51005 intended-category prior | Small selected development gain; no independent confirmation |
| 68-ID physiological benchmark: personal weighting of global/regional EEG readouts | 1.45398 | 1.45519 hierarchical category calibration | Gain 0.00120; paired interval spans zero |

The expanded context replay verifies 4,212 fold scores, 175,227 predictions and all 39 matched learning-curve contrasts. The hierarchical and multiday replays verify another 2,516 scores and 104,599 predictions. A direct same-40-ID comparison of 40 versus 68 training pools improves category calibration from 1.41032 to 1.40469, with a paired interval spanning zero. Treating a participant's second session as a separate training group does not make it another human: all original-source IDs and held-video identities are excluded before session renaming.

The regional LaBraM representation retains spatial and temporal information from an intermediate layer and the final layer (4,000 features), alongside a matched original 800-feature global representation. The encoder is frozen and all 221 checkpoint tensors are verified. The original global representation agrees with its previous cache for all 1,994 original eligible windows. The original-40 regional replay verifies 61,304 predictions; the expanded regional and scalar-feature replays verify 103,864 and 111,400 predictions. On the matched 68-ID physiological benchmark, the best expanded scalar and regional candidates score 1.46088 and 1.46130 against the stronger hierarchical control at 1.45519.

`personalized_readout_study.py` tests whether ten ratings can learn individual weights on four fixed, properly ID/video-excluded EEG and body readouts. Its covariance adds a low-rank personal sensor term to the hierarchical category prior, with three fixed weight variances and EEG/body/fusion groups. Other IDs' out-of-fold readouts never train this outer fold: those base models may have included the held ID, so using them to learn a weight prior would leak its labels. Zero sensor evidence exactly recovers the hierarchical control; later query ratings and corrupted other-ID readout columns leave predictions unchanged. The separate replay verifies all 25,640 predictions and checks real query-target blinding on three IDs. The best EEG weighting scores 1.45398 versus 1.45519, a 0.08% development gain with descriptive paired interval [-0.00060, 0.00306], improving 39/68 IDs. It fails the development gate.

A further diagnostic (`diagnose_readout_signal.py`) measures held-query association after subtracting the ten-rating hierarchical prediction from official arousal. Mean within-ID Spearman correlation with the fixed regional EEG residual readout is only 0.0538; global EEG, linear body and body-tree readouts score 0.0204, 0.0317 and 0.0183. All 68 IDs contribute. These weak development associations help explain the limited MAE gains; they do not prove that the recordings contain no emotional information. Query labels are used only to score this diagnostic. The matched audited comparison plot and table are in `out/research_snapshot/`.

The new neural experiment (`neural_readout_study.py`) uses the verified CPU embeddings and a small 64/16-unit network on the local MX130 GPU. Its six fixed readouts compare global EEG, regional EEG, and regional EEG plus 139 scalar features, with single-target or training-only auxiliary-valence supervision. Architecture, seed, 20 epochs, losses and exclusions are frozen before the run; outer query labels never control stopping. Intended-category, Gaussian personal-category and hierarchical rating-style controls use identical queries. The synthetic learning/determinism, query-target blinding, and missing-signal fallback checks pass in the CUDA environment. The completed 68-ID run saves 2,720 fold scores. Its best neural candidate, globally pooled single-target EEG with quarter-strength residuals and hierarchical calibration, scores **1.46717 versus 1.45519** for the hierarchical control. Zero-rating neural candidates also lose to the intended-category prior. Training loss falls substantially (for example, median regional single-target loss 0.548 to 0.086), while held-ID error worsens; adding capacity did not solve generalization. The independent replay verifies **111,400 predictions**, unchanged source hashes, and query-target blinding on three real IDs. Its development gate fails. Results are under `out/neural_readout/expanded68/`.

`response_distribution_study.py` tests a different explanation: rating styles may differ in their entire response distributions rather than just their means or scales. The training-only MAP-EM model learns two or four latent response-style classes, with intended-category-specific bounded densities, explicit endpoint masses at 1/9, and quarter-point interior intervals. Only the first ten ratings update a held ID's class probabilities; raw continuous official ratings remain the scoring targets. Median prediction minimizes absolute error under the fitted density. Its 68-ID replay checks all 28,204 predictions and real query-target blinding. The best quarter-strength mixture scores **1.45307 versus 1.45398** for personal EEG weighting, a gain of 0.00092 with descriptive paired interval [-0.01192, 0.01354], improving 36/68 IDs. Full-strength mixtures are worse. This also fails the development gate.

`erp_features.py` and `erp_study.py` test onset-locked voltage features missing from the earlier power/covariance summaries. They use only the -2 to +10 second epoch, a 30 Hz low-pass, average reference over usable channels and a -200 to 0 ms baseline. The 49 features summarize early/sustained regional voltages, 400–1000 ms channel means, global field power and posterior/frontal differences. Their timing is motivated by [picture-viewing ERP research](https://pubmed.ncbi.nlm.nih.gov/17433095/); transfer to these ten-second videos is a hypothesis. The synthetic check recovers an injected response and verifies channel-offset invariance. Missing EEG retains the rating-prior fallback. All 68 caches are extracted, raw-bound timing and units are checked, and query-target blinding passes. The readouts compare raw/aligned Ridge and absolute-error trees with linear/tree quality controls on the same 3,244 rated windows. The replay checks 111,400 predictions. The best ERP candidate scores **1.45292 versus 1.45307** for the distribution control: a gain of 0.00015, descriptive interval [-0.01357, 0.01432], improving 28/68 IDs. This fails the development gate. Results are under `out/erp/study/`.

## Separate cohort-4 development pool

The release also contains other acquisition cohorts. Availability and timing audits identify 49 cohort-4 IDs with day-1 recordings and at least one released arousal rating. Requiring at least 30 complete metadata-timed official rating keys leaves 47 eligible IDs. The fixed seed selects **32 development IDs and 15 reserved IDs** in `cohort4_protocol.json`. Numeric rating values and predictive performance did not determine this split. All 96 development files (8.63 GiB) have completed downloading with size verification. No reserved recording was downloaded. Preprocessing reuses the verified EEG/EDA, ECG/pupil and respiration/eye helpers; all 32 development bundles are extracted and audited.

Cohort 4 uses randomized emotion blocks, whereas cohort 2 uses fully randomized video order, according to the local dataset manuscript. Every fitted cohort-4 prior/model uses cohort-4 training data only. The release does not resolve people returning under different cohort IDs, so this does not establish globally new-person confirmation. The original 32 cohort-2 reserved IDs are now used only in the frozen context confirmation described below; the 15 cohort-4 reserved IDs remain outside predictive fitting/scoring.

The cohort-4 primary benchmark retains **all complete recorded events with matching official participant/day/marker/video keys**, rather than silently adding CSV entries for videos absent from the released event manifest. The development pool has **1,427 matched trials**. Future physiological comparisons must preserve these same queries and use a rating-prior fallback for unavailable signal features. This benchmark has different coverage and participants from the cohort-2 physiological-window benchmark, so their MAEs must not be compared as gains.

`cohort4_context_study.py` evaluates 17 fixed population, personal-median, context, offset, affine, Gaussian, hierarchical, robust and response-distribution methods with the same ten chronological calibration labels. Strict held-ID/video training exclusions and removal of repeated calibration videos are retained. The independent replay checks **544 fold scores and 18,802 predictions**, including target blinding on three real IDs. The best development control is a half-strength median-residual offset at **1.97602 MAE**; hierarchical calibration scores 1.98089, and the best distribution blend scores 1.98389. The population median scores 2.39846 on identical queries. These establish a stronger reference for the upcoming signal comparison, not an independently confirmed physiological improvement.

A recording-timing diagnostic matters here: P323 has all 48 expected start/end pairs, but six videos end before 9.9 seconds (one at 8.081 seconds), and the initial video lacks the preceding two-second baseline. The metadata's protocol duration is uniformly ten seconds. The older fixed-ten-second extractor consequently retains 41 windows. This is not evidence of missing onset markers. Do not replace measured offsets with nominal ten-second windows, because that can include post-video activity. The duration-aware extension below respects actual BDF offsets, keeps targets/queries fixed, and includes timing/availability controls. This diagnostic is saved under `out/cohort4/pilot_interval_diagnostic.json`.

The completed fixed-ten-second comparison uses only windows that finish before the measured video offset with a 50 ms guard. It retains all **1,427 primary targets and 1,106 calibrated query trials**, falling back to context when a signal window is unavailable. Its best ECG/pupil tree blend scores **1.97161 versus 1.97602** for the half-offset control: gain 0.00441, descriptive paired interval [-0.00462, 0.01275], improving 19/32 IDs. This fails the development gate. The independent replay checks **2,528 fold scores and 94,436 predictions**, including query-target blinding on three real IDs. Results are under `out/cohort4/signals_fixed10/`.

`duration_physiology.py` and `extract_cohort4_duration.py` then generalize the six existing modality definitions to actual video duration, capped at ten seconds and stopping 50 ms before its measured offset. Windows shorter than six seconds stay unavailable; missing pre-video EDA baselines remain missing. No data are padded or taken from the post-video rating period. The audited caches cover all **1,427 primary rows**, including 129 short-video rows; **1,317** also have usable six-second EEG tensors. On the **1,271 common safe ten-second windows**, all 139 scalar features exactly match the previous implementation. Synthetic tests check ten-second parity, shorter-window isolation and EEG tensor offset/future-sample invariance.

Using unchanged scalar models and the same queries, the best measured-duration EEG Ridge blend scores **1.97373 versus 1.97602**, gain 0.00229 with descriptive interval [-0.01052, 0.01477], improving 19/32 IDs. The separate replay again checks **2,528 scores and 94,436 predictions**. The fixed-window ECG/pupil candidate remains a stronger matched competitor. Correcting coverage did not establish a predictive gain. Results, raw-bound feature verification, exact parity and same-head preprocessing contrasts are under `out/cohort4/duration/` and `out/cohort4/signals_duration/`.

The `cohort4_eegnet_study.py` experiment learns directly from 32-channel, six-second EEG waveforms using the installed [EEGNet architecture](https://arxiv.org/abs/1611.08024). It compares state-centered, response-residual and training-only auxiliary-valence supervision. Training is fixed at 30 epochs with participant balancing; query labels never control stopping. Missing EEG returns the exact context fallback. A synthetic diagnostic exposed inaccurate BatchNorm running variances; the fixed procedure recalibrates them sequentially using training waveforms only, with final weights and dropout disabled. Synthetic frequency learning, exact repeatability, query-target blinding and missing-signal fallback pass.

The completed 32-ID EEGNet study scores **1.99053 versus 1.92566** for the strongest matched pre-stimulus reference. Its selected gain is **-0.06487**, descriptive interval **[-0.13749, 0.01188]**, improving **12/32 IDs**. Zero-rating neural heads also lose to the intended-category prior. `report_cohort4_eegnet.py` verifies **1,568 scores, 58,046 predictions and all 96 checkpoint replays**, including input/target/weight fingerprints, ID/video exclusions and real query-target blinding. It also retrains P323 in all three 30-epoch modes and exactly matches the saved losses, tensors and predictions. Its development gate fails; no reserved recording is processed. Results are under `out/cohort4/eegnet/`.

The separate SCR extension tests whether true pre-video-relative changes or phasic/tonic decomposition help where video-internal summaries did not. It uses a fixed nonnegative ridge fit of a Bateman response plus linear tonic drift, motivated by [Greco et al.](https://repository.essex.ac.uk/14731/1/Greco2015cvxEDA.pdf); this short-window approximation is not the published cvxEDA implementation. Synthetic checks recover an injected response, enforce measured boundaries, preserve the pre-only control under video changes, and keep missing first-video baselines missing. The raw-bound feature audit verifies 1,426 usable video rows and 1,396 prebaseline rows on the unchanged 1,427-trial benchmark. A separate header-rate reconstruction verifies all 1,531 usable recorded-event windows against the 50 ms offset guard.

The completed SCR replay verifies **2,528 scores and 94,436 predictions**, including real query-target blinding and exact target/query matching against prior studies. The best phasic Ridge model scores **1.97143 versus 1.97161** for the prior ECG/pupil model: gain **0.00019**, descriptive interval **[-0.01924, 0.02001]**, improving **16/32 IDs**. This fails the development gate. The best zero-rating SCR fusion model also loses to the stronger measured-duration EEG control. Results, the source-bound feature audit and an inspected decomposition diagnostic are under `out/cohort4/scr/`.

`cohort4_prestimulus_study.py` evaluates organizer-provided context available before the video: default emotion, expected personalized emotion, the assignment source and video theme. The manuscript defines the personalized assignment as arising from the pre-recording image questionnaire. These are distinct from post-video final/self-reported emotions and V/A/D ratings, which are excluded as query inputs. The 1,427 development rows contain 83 themes across 244 videos; most themes have three video variants. Every held video identity is still removed from training. This measures transfer between videos with related content, not generalization to unseen themes or physiological emotion decoding.

Three train-only one-hot feature groups use fixed participant-balanced Ridge20 on state-centered or category-only response residuals, followed by the same two blends and calibration controls. Unknown semantic categories encode as zero; entirely unknown groups return the exact context fallback. Query-rating/post-report poisoning and unknown-context fallback tests pass. The independent replay verifies **1,760 scores and 65,324 predictions**. The best combined response-residual model with half-offset calibration scores **1.92566 versus 1.97143** for the strongest previous SCR candidate: gain **0.04577 (2.3%)**, descriptive paired interval **[-0.01568, 0.10486]**, improving **21/32 IDs**. The interval includes zero, so the independent-test gate fails and reserved participants remain unscored. This is a stronger exploratory context reference; it does not establish a physiological or independently confirmed gain. Results and theme-coverage counts are under `out/cohort4/prestimulus/`.

## Cohort-2 transfer and frozen confirmation

`cohort2_prestimulus_study.py` transfers that exact categorical feature procedure and fixed regularization to the **68-ID / 3,507-complete-trial** cohort-2 development pool. All 3,507 rows have organizer theme information (84 themes). No cohort-4 observations or learned weights are pooled, and no cohort-2 outcome changes the transferred feature/model settings. Historical complete-trial hierarchical and multiday competitors are verified against identical query keys, targets and counts; the multiday competitor keeps its additional training ratings. The new report also compares all 17 fixed context controls. This uses different coverage and calibration from the earlier 40-ID / 1,914-physiological-window semantic-context experiment.

The replay verifies **3,740 scores and 165,005 predictions**. Combined pre-stimulus response residuals with hierarchical calibration score **1.43024 versus 1.45806** for the strongest matched context control, `distribution_k4_t1_b0.25`. The development-selected gain is **0.02781 (1.9%)**, descriptive paired interval **[0.00587, 0.05025]**, improving **41/68 IDs**. This passes the declared development gate of gain at least 0.01, improvement on at least 60% of IDs and a positive interval lower bound. It remains much smaller than the 20% large-gain target and does not itself establish independent improvement. Results are under `out/prestimulus_cohort2/`.

After that gate passed, `prestimulus_confirmation.py --stage freeze` wrote `out/prestimulus_confirmation/frozen_protocol.json` **before loading numeric test outcomes**. An exposure check found none of the 32 reserved IDs in existing prediction/CV CSVs. The protocol fixes the selected candidate, selected reference, five secondary controls, all train/test IDs, source/data/metadata hashes, ten-label calibration budget, query exclusions, participant-macro MAE, bootstrap seed and decision criteria. Every test person is predicted from the same 68 development IDs, excluding all of that person's video identities. No other test person supplies training labels. The program reports only the prespecified procedures and refuses a second test run; a separate audit replays predictions and blinds later query targets on three real IDs. Unit checks reject reserved-ID training contamination and verify query-target blindness.

The completed confirmation contains **32 held-out IDs and 1,321 identical query trials**. The frozen candidate scores **1.50735 MAE versus 1.53172** for the selected reference: gain **0.02437 (1.6%)**, paired interval **[-0.00492, 0.05595]**, improving **18/32 IDs**. Both the confirmation gate and the 20% large-gain target fail. The positive point estimate does not establish a reliable gain. The audit replays **224 fold scores and 9,247 predictions**, checks unchanged source/data/protocol fingerprints and hides query targets on P167/P242/P283. A separate calculation from saved trial errors verifies the participant-macro metrics, identical targets, prediction bounds and fixed query counts. The protocol SHA256 is `0d81a68f0a8485107e1dff7807117f5f6df9c18e434dd4c8090b68331fcbd75b`.

Results and the separate-evaluation comparison figure are under `out/prestimulus_confirmation/`. `out/research_holdouts.json` records the **closed confirmation IDs**: they remain excluded from later fitting/procedure selection and must not serve as another independent test for a modified method. The 15 cohort-4 reserved IDs remain unscored. Unresolved cross-cohort human overlap prevents a verified globally new-person claim; this is cohort-2 ID/video-disjoint confirmation of a pre-stimulus context procedure, not a physiological decoding result.

## Semantic interactions and weighted-L1 checks

The next development-only comparison tests the additive model's missing interactions: theme × expected emotion, default × expected emotion and theme × assignment source. Fixed Ridge20 adds those explicit pairs. A second readout uses [native categorical gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), with 150 iterations, seven leaves, minimum 40 samples per leaf, regularization 10 and 255 categorical bins. Both compare state-centered and response residuals with the same blends/calibration controls. Encoders fit training rows only; unknown/missing context retains the context fallback. All 55 earlier heads remain controls. Cohorts fit separately, and the registry forbids closed cohort-2 confirmation IDs and reserved cohort-4 IDs.

A synthetic preflight exposed an optimization issue before these runs: with a weighted-median initializer, the installed L1 backend's -1 subgradient at an exact fit can make all gradients equal in a simple separable two-level example. The weighted tree then stays at 2.0 MAE. `absolute_loss.py` uses the equally valid zero subgradient at exact fits while retaining the weighted-L1 objective, weighted-median line search and approximate Hessian. The example then scores about 0.001, including unequal weights. Tests verify weighted gradients, output buffers, learning with tied/unique medians, interaction recovery, hidden query reports and unavailable-context fallback. This is a demonstrated synthetic stalling case, not proof that it explains earlier physiological null results. The helper uses sklearn's private BaseLoss interface, tested against the pinned 1.9.1 environment.

The completed semantic-interaction audits report:

| Development pool | Best new calibrated MAE | Strongest matched additive MAE | Paired gain and descriptive interval |
| --- | ---: | ---: | --- |
| Cohort 2: 68 IDs / 3,507 trials | 1.42967 | 1.43024 | 0.00057 [-0.01041, 0.01203], improving 34/68 IDs |
| Cohort 4: 32 IDs / 1,427 trials | 1.93665 | 1.92566 | -0.01099 [-0.03737, 0.01344], improving 18/32 IDs |

Both development gates fail. Replays verify **5,372 scores / 238,293 predictions** in cohort 2 and **2,528 scores / 94,436 predictions** in cohort 4. The **3,740 and 1,760 earlier control scores** respectively reproduce unchanged. No closed/reserved test outcomes enter this search. Results are under `out/semantic_interactions/`; the synthetic optimization diagnostics and original failed preflight are preserved under `out/semantic_*diagnostic.log` and `out/semantic_interaction_tests_initial_failure.log`.

`cohort4_loss_study.py` separately isolates the zero-at-tie choice on the existing **139 timing-safe physiological features**, with all original centering, alignment, weights, tree settings and calibration retained. It compares every corrected EEG/EDA/ECG-pupil/fusion head with its original counterpart, counts exact gradient ties, and includes corrected timing/quality-only trees as controls. The strongest pre-stimulus models are also retained. Its 1,427 primary targets and 1,106 calibrated queries stay fixed. Query-blinding, missing-physiology fallback and training-tie diagnostic checks pass.

The completed loss-ablation replay verifies **4,640 scores and 174,494 predictions**, preserving the original controls. Its best physiological candidate scores **1.97542 versus 1.92566**, gain **-0.04976**, descriptive interval **[-0.11288, 0.01722]**, improving **9/32 IDs**. The median exact-tie fraction is only **0.0106% of training gradient rows**. The largest selected same-head EDA gain is 0.00662 with interval [-0.00208, 0.01582]. The synthetic stalling case therefore does not explain the overall weak physiological performance here. The gate fails. Results, tie counts and all same-head contrasts are under `out/cohort4/absolute_loss/`.

## Periodic and aperiodic EEG follow-up

The completed spectral experiment uses [spectral parameterization](https://www.nature.com/articles/s41593-020-00744-x) to separate modelled oscillatory peaks from the broadband background, alongside band powers from the **same regional spectra**. [Spectral-slope arousal work](https://pmc.ncbi.nlm.nih.gov/articles/PMC7394547/) includes wakefulness, sleep and anesthesia; relevance to awake emotional arousal ratings is a hypothesis, not an established transfer. The optional `requirements-spectral.txt` pins the stable FOOOF 1.1.1 implementation; its published model is tested on the existing NumPy/SciPy environment without changing those dependencies.

`extract_cohort4_spectra.py` reads development EEG only, with original channel/header-unit checks, a measured-video-end minus 50 ms guard, a ten-second cap and a six-second minimum. Two-second Welch windows with one-second hops produce 0.5 Hz bins from 2 to 40 Hz in the three original regions. FOOOF uses a fixed background, at most four peaks, widths 1–8 Hz, minimum peak height 0.1 and threshold 2. Synthetic checks recover a known exponent/alpha peak, verify amplitude-scale behavior, ignore samples beyond the window, preserve channel-offset invariance and handle missing EEG.

All **32 development bundles / 1,532 metadata events** are extracted and source/header/timing/cache-verified. The unchanged **1,427 primary targets** include **1,390 rows with any finite regional fit** and **1,383 with all three**. Finite parameters are model descriptors, not a guarantee of a good physical fit: the inspected first-recording plot shows poor fits in some frontal spectra. Fit quality and sensor/timing controls are retained, and no target row is removed for poor or missing spectra. The diagnostic figure and verification are under `out/cohort4/spectral/`.

The readouts compare matched band powers, background parameters, periodic peaks, fixed versus participant-aligned alpha bands, and fusion with the existing 139 features. Individual alpha frequency is estimated from only the current participant's retained PSD rows **inside each outer fold**, after video exclusions; validation alignment uses the unlabeled batch. No global participant-alpha estimate is cached. Fixed/individual alpha powers use the same four-Hz width. Training physiological targets are residuals from an **inner ID/video-disjoint** pre-stimulus nuisance model, computed separately inside each outer training fold and then participant-median-centered. This tests information beyond the stronger semantic prior, rather than relying on in-sample nuisance residuals. Tests poison excluded PSD rows and query outcomes, check actual inner-video exclusions and confirm exact context fallback for unavailable physiology. The completed replay verifies **4,448 scores / 167,216 predictions**, **3,072 fold-local alpha profiles** and all 32 nested nuisance fits. All **65,324** earlier context-control predictions remain unchanged. The best spectral candidate, participant-aligned alpha with a quarter-strength tree correction, scores **1.92602 versus 1.92566 MAE**, gain **-0.00036**, descriptive interval **[-0.00722, 0.00660]**, improving 18/32 IDs. The development gate fails and no reserved test is opened. This decomposition does not improve on the semantic prior in this benchmark; it does not establish that the underlying signals contain no information.

## QRS-locked EEG/ECG development experiment

A new experiment tests heartbeat timing jointly with EEG. The motivation includes [Couto et al. (2015)](https://pubmed.ncbi.nlm.nih.gov/26188392/), while [Gautier et al. (2025)](https://onlinelibrary.wiley.com/doi/10.1111/psyp.70206) reports reproducible components without the hypothesized task modulation. This is an uncertain transfer hypothesis. A ten-second video provides few beats, and the organizer ICA may have altered cardiac components; these are exploratory descriptors, not validated neural HEP amplitudes.

All 32 development files have matching EEG/ECG amplifier, effective clock, zero onset, header sample rate and sample count. This checks export consistency; no external synchronization pulse is available. Extraction clips to the same measured video windows before resampling/filtering. Dominant QRS extrema anchor -200 to +500 ms epochs, with -200 to -50 ms baseline and four 100 ms post-anchor averages in each original EEG region. Candidates include raw EEG, local ECG-regressed EEG, and real-minus-shifted EEG. Half-median-RR shifted anchors use the **same retained beats/channels**; ECG morphology plus earlier ECG scalars and timing/quality-only readouts are controls. Removing a local ECG projection cannot guarantee removal of the cardiac field artifact.

All **32 bundles / 1,532 events** pass timing, clock, source and cache checks; **1,282 of the unchanged 1,427 rated targets** have usable paired EEG descriptors. Missing signals retain context fallback. The first two fully available P323 events were plotted without using ratings; they look noisy and offer no mechanistic evidence. ECG amplitudes in the pilot are large relative to the header's mV label, so absolute physical scaling is unverified. Detection uses relative thresholds, ECG regression standardizes its design, and a synthetic 1,000-fold ECG scaling check verifies invariant anchors/EEG descriptors. No absolute ECG voltage interpretation is made.

The readouts use the same nested ID/video-disjoint semantic residuals, participant alignment and first-ten-rating calibration as the spectral experiment. The primary comparison is against the strongest matched context, shifted-anchor, ECG-only or quality control. Closed cohort-2 confirmation IDs and all 15 reserved cohort-4 IDs remain forbidden. All four focused cardiac checks pass, including hidden query outcomes and exact missing-signal fallback; the real P323 preflight checks all 139 settings without selecting by pilot error. The full 118-case core suite passes with five Torch skips. The completed development/replay verifies **4,448 scores / 167,216 predictions**, all 32 nested nuisance fits, three real query-blinding folds and all **65,324 unchanged context-control predictions**. The best candidate (ECG-regressed EEG, quarter-strength Ridge correction, half-offset calibration) scores **1.92028 versus 1.92131** for the strongest matched control (half-cycle shifted EEG): gain **0.00104**, descriptive interval **[-0.00340, 0.00538]**, improving **17/32 IDs**. It is 0.00538 below the earlier context reference, but shifted anchors capture almost all of that small gain. The development gate fails; no heartbeat-specific, independent or large improvement is established and no reserved test is opened. A separate direct calculation from saved errors verifies the reported macroMAE on the same 1,106 queries for both this and the spectral comparison. Code: `heartbeat_features.py`, `extract_cohort4_heartbeat.py`, `cohort4_heartbeat_data.py`, `heartbeat_readouts.py`, `cohort4_heartbeat_study.py`; outputs are under `out/cohort4/heartbeat/`.

A label-free calibration-coverage diagnostic suggests a different next hypothesis. In cohort 4, the first ten chronological trials cover a median of **3 of 12 intended stimulus categories** (range 3–4), and a median **96.9% of later trials** have categories not represented in those ten. Cohort 2 covers a median 7 of 12 categories, leaving 40.5% of later trials in unseen categories. This uses category/timing metadata only, with no rating values or errors. Outputs are under `out/calibration_coverage/`. A future category-coverage or uncertainty-guided calibration study must be a **separate offline ten-label-budget experiment**, compare policies on identical queries after removing the union of their calibration-video identities, include strong coverage controls, and retain the existing first-ten benchmark. A changed calibration policy must not be presented as an improvement on the unchanged chronological task.

## Offline ten-label allocation study

`calibration_policy_study.py` tests a separate deployment regime: ten ratings may be requested from anywhere in an otherwise unlabeled recorded session. It preserves the original first-ten benchmark. Three policies are fixed before scoring: chronological first ten, greedy category coverage, and greedy training-prior variance reduction. Coverage prioritizes the least represented intended category, then session category frequency and chronological ties. The variance rule uses the training-only latent-category covariance and population noise, a Gaussian rank-one posterior update, and whole-session category weights. Its [Bayesian data-selection motivation](https://authors.library.caltech.edu/records/efefp-2j353) and [A-optimality theory](https://arxiv.org/abs/1408.6323) concern model-based expected variance, not guaranteed emotional-arousal MAE improvements.

Each policy receives **only its own ten arousal ratings**. The selector receives category/video metadata, with video identity used solely for exclusions. Every held ID and all its videos are excluded from prior and semantic fitting. Models are the unchanged 41 calibrated context/pre-stimulus heads. Evaluation removes the union of all three policies' calibration-video identities and compares every policy/head on exactly the same targets: **841 queries / 32 cohort-4 IDs**, and separately **2,451 queries / 68 cohort-2 IDs**, retaining every participant. These common subsets differ from the original full chronological benchmark; cross-regime MAEs must not be compared directly.

Allocation manifests and code/environment hashes were saved before any new query scoring. Tests verify the rank-one covariance update against a precision-matrix solution, positive posterior variance, metadata-only selection under poisoned outcomes/identity, broad category coverage, canonical video exclusions, restoration of original trial keys, and predictions with every unallocated rating removed. Both cohort runs and full replays are complete: **3,936 scores / 103,443 predictions** in cohort 4, and **8,364 / 301,473** in cohort 2. They preserve **34,481 / 100,491** original chronological predictions on the common subsets, respectively. All 121 core cases pass with five Torch skips. The primary variance-policy comparison uses the strongest matched chronological **or coverage** head. Saved same-head contrasts also isolate allocation effects. Closed cohort-2 test IDs and all 15 cohort-4 reserved IDs remain unused. Sources: `calibration_policy.py`, `test_calibration_policy.py`, `calibration_policy_study.py`; outputs: `out/calibration_policy/`.

The best policy/head means on these **matched offline queries** are:

| Cohort | Strongest chronological context head | Coverage | Variance reduction |
|---|---:|---:|---:|
| 4: 32 IDs / 841 queries | 1.90615 | **1.54304** | 1.55596 |
| 2: 68 IDs / 2,451 queries | 1.41497 | 1.40393 | **1.38135** |

In cohort 4, coverage gains **0.36312 (19.05%)** over the strongest chronological head, descriptive interval **[0.20578, 0.53170]**, improving **22/32 IDs**. This is an exploratory finding: coverage was introduced as a control, while the prespecified variance-versus-best-coverage comparison fails (1.55596 versus 1.54304). In cohort 2, variance selection gains 0.02258 versus coverage, with a positive descriptive interval but only 38/68 IDs improving; its consistency gate fails. The cohort contrast is compatible with the metadata coverage gap, without proving that gap is the only cause. A direct saved-error audit independently verifies all official targets, equal ten-rating budgets, union-of-calibration-video exclusions, identical query keys and every macroMAE. The development figure is `out/calibration_policy/development_policy_comparison.png`.

Before any new confirmation, `balanced_physiology_study.py` checks whether the frozen spectral or cardiac descriptors add information once calibration is broad. Its real P323 preflight passes all **153 heads**, with identical context predictions from both physiological families. It keeps the same 32 development IDs, 841 common queries, exact coverage allocations and training row order; no feature extraction or target change is introduced. The completed replay under `out/calibration_policy/balanced_physiology/` verifies **4,896 scores / 128,673 predictions**, including **34,481 unchanged coverage-control predictions**. Its best physiological candidate scores **1.54421 versus 1.54304**, gain **-0.00117**, descriptive interval **[-0.02513, 0.02277]**, improving 15/32 IDs. The physiological gate fails. The subsequently frozen primary context candidate was coverage plus `pre_assignment_response_b1_hierarchical`, against chronological `pre_combined_response_b1_half_offset`; no reserved outcome has been used to choose these heads.

An additional check puts all **153 earlier chronological context/physiology heads** on the same 841 queries. The best (quarter-strength ECG-regressed EEG with half-offset calibration) scores **1.90335**, versus 1.54304 for coverage: an **18.93% selected development reduction**. The physiological and context chronological references differ by only 0.00280 on this subset. This is a development comparison, not a held-ID physiological confirmation.

`calibration_policy_confirmation.py` completed **one frozen confirmation** on the 15 formerly reserved cohort-4 IDs. Its development-only preflight verifies that the new CSV/metadata loader exactly reproduces P323 from the original loader and that five predetermined comparisons exactly match the saved development predictions, with all unallocated outcomes hidden. Primary: coverage with `pre_assignment_response_b1_hierarchical` versus chronological `pre_combined_response_b1_half_offset`; crossed-head/policy and variance comparisons are secondary and cannot select the primary result. The same three-policy query-union rule and ten-rating budgets apply. The chain waited for the completed physiology audit and failed physiological gate, then froze source/evidence hashes before opening the test. Frozen protocol SHA256: `5a153dd87354651103da3d96d6cbd326d02b85e495141dcbbb3c1953e1b88910`. The primary result is **1.52659 versus 1.66092 MAE**, gain **0.13433 (8.09%)**, paired interval **[-0.07823, 0.35250]**, improving **10/15 IDs** over **405 identical queries**. The confirmation gate and 20% large-gain target both fail. All **75 scores / 2,025 predictions** replay, including masked/unmasked parity on three real held IDs. A separate saved-error audit checks official targets, ten own labels per policy, union-of-calibration-video exclusions, frozen-before-exposure timestamps, source/evidence/registry hashes, and independently recomputes the primary means, gain and interval. The figure is `out/calibration_policy_confirmation/development_vs_confirmation.png`. These 15 IDs must never fit or select subsequent procedures.

The offline policy chooses ratings from an already recorded session. Intended category and recording time can covary, so these comparisons do not isolate category coverage from temporal coverage or establish the effect of prospectively reordering the stimuli. No real-time or stimulus-order intervention claim is made.

The legacy `out/research_holdouts.json` is immutable because the new studies hash it. On opening test outcomes, the confirmation created the immutable successor `out/research_holdouts_v2.json`, marking all 15 IDs closed. The later `out/research_holdouts_v3.json` preserves those closed sets and adds a new cohort-3 reserve. The original registry's forbidden list remains intact. Future fitting/selection must respect both closed sets. No raw reserved recordings are needed for this context-only confirmation.

## Cohort-3 development follow-up

Presence and metadata screening found **26 IDs** with at least 30 complete, exact video-key-matched rated events. Their first ten trials cover a median **4 of 12** intended categories; a median 92.3% of later trials have categories unseen in those ten. There are 237 video identities, and excluding any ID plus all its videos leaves at least 693 rows from the other 25 IDs. These are metadata/presence feasibility facts, not prediction results. A focused scan of existing saved score/CV/prediction files finds no matches for these IDs, and their public IDs do not overlap the closed cohort-2/cohort-4 sets. This does not establish globally different humans.

`cohort3_protocol.json` freezes a seed-20261110 split into **18 development IDs and 8 unscored reserves**, with label-file, metadata, eligibility-artifact and registry hashes before inspecting numeric outcomes. The split preceded numeric outcome use. Development fitting has now completed on the 18 allowed IDs; all eight reserves remain unscored. The model/query rules were separately preregistered before scoring. Metadata checks found that expected emotion exactly equals the marker target here, so changing to that grouping would duplicate the existing model. Training remains within cohort and excludes held ID plus every held video. The current `out/research_holdouts_v3.json` preserves all 47 closed cohort-2/cohort-4 IDs, permits cohort-3 development only on the 18 selected IDs, and protects all eight reserves. Neither historical registry may be edited.

`cohort3_data.py` joins official CSV keys to exact video identities and complete segment-relative metadata events, normalizing only pre-task category text. It retains every development ID and **613 trials**; three of the 616 present CSV entries fall outside complete recorded bounds. Original arousal values remain on 1–9, with no metadata-target substitution. The predefined stimulus-default emotion differs from the expected/marker target on **169/613** trials. The source-field meanings are documented in `DATASET.md`; the code name `normative_calibration.py` refers to that default field, not a claim that it measures the participant's actual emotion.

The first experiment fixes four ten-rating policies (chronological, expected-category coverage, prior-variance reduction and greedy clock-time spread). Every head/policy is evaluated on the **same 206 queries across all 18 IDs**, removing the union of calibration-video identities. The smallest individual query set is six trials; the interval estimates are correspondingly uncertain. The controls are all 41 existing context heads; candidates use default-category personal adaptation for two hierarchical heads, plus .25/.5/.75 convex blends with expected-category predictions. Missing default labels receive the exact original-head fallback. No post-task reports or numeric marker/video/person features are used.

The completed run/replay verifies **3,528 scores / 40,376 predictions**, with all nonallocated outcomes masked before every prediction and masked/unmasked parity on three real development IDs. A separate audit checks all official targets, ten own calibration ratings per policy, canonical video-union exclusions, identical query keys and every macroMAE. The best default/mixed candidate scores **1.66947 versus 1.61162** for the stronger expected-category/theme control, gain **-0.05785**, descriptive interval **[-0.13096, 0.01184]**, improving 7/18 IDs. Its development gate fails and no reserve is opened. Best control means on the common queries are 1.95823 (chronological), 1.67982 (time spread), 1.62784 (coverage) and 1.61162 (variance selection). These are development comparisons, with no isolated category-versus-time causal claim. New algorithm checks and the full core suite pass: **124 cases, 119 passed, five Torch skips**.

`cohort3_semantic_controls.py` additionally checks 14 uncalibrated semantic controls and all 49 chronological calibrated heads on both the **full 433 eligible first-ten queries** and the shared 206-query subset. On the full first-ten task, the best calibrated mean is **1.88746**, versus **1.94719** for the best uncalibrated semantic head. On the shared subset those chronological means are **1.95823 / 2.04522**, respectively. These are different target sets and must not be compared as a matched policy effect. The diagnostic preserves all **10,094** old chronological predictions on the shared subset, verifies population-prediction invariance when all held ratings are flipped on three real IDs, and independently recalculates **2,268 scores / 40,257 predictions**. It establishes stronger references for subsequent first-ten work without using the eight reserves.

A code-level mismatch motivates the next hypothesis: current personal covariance/variation is estimated around a category-only mean, while the semantic heads apply it to residuals after theme/assignment correction. That is a modelling assumption, not a demonstrated explanation for the failed gains. The next experiment should estimate the personal prior from **nested ID/video-disjoint residuals of the same semantic predictor**, compare homogeneous and category-dependent residual variation, and retain uncalibrated/bias-only/old-prior controls. Both the full first-ten and shared offline regimes remain separate. The matched-residual model and two-regime replay are now complete; results follow below.

## Matched semantic-residual personal priors

`matched_residual_prior.py` fits the exact existing Ridge20 theme or combined semantic mean, then obtains raw training residuals through an **inner held-ID/every-video-disjoint loop inside each outer fold**. It retains person offsets, learns a training-only macro-category bias, and estimates regularized personal covariance with shrinkage .1/.5. Homogeneous variation is compared with category-specific within-person/category residual variation, shrunk toward the population value. The same 21-point variance integration and Gaussian-mixture median are retained. Controls include bias-only corrections, old-prior calibration after bias, old class-only shrinkage .1, all previous 49 heads and uncalibrated semantic predictions. Residual variation combines real stimulus/state variation and reporting variation; it is not an identified self-report-error mechanism.

`cohort3_matched_prior_study.py` keeps the **full first-ten task / 433 queries primary** and the **four-policy common / 206 queries secondary**, with all old allocations unchanged. Eight new matched-prior heads and eight new control heads are evaluated per policy. The completed audit refits/replays **20,112 new prediction rows**, verifies **70,539 hash-bound control rows**, refits all 18 nested prior banks, directly checks the old full-first-ten heads on three real IDs, and independently recalculates all **6,354 scores / 90,651 rows**, official targets and per-regime query identities. The eight reserves remain unscored.

| Development regime | Best matched prior | Strongest matched control | MAE gain and descriptive interval |
|---|---:|---:|---|
| Full first ten, 433 queries | 1.84929 | 1.87368 | 0.02439 (1.30%), [-0.02115, 0.06921], 12/18 IDs |
| Offline common, 206 queries | 1.57686 | 1.59581 | 0.01895 (1.19%), [-0.02731, 0.06546], 10/18 IDs |

Both gates fail. Four focused checks pass: raw semantic prediction parity, inner ID/video exclusion with uncentered residuals, exact old-posterior parity at uniform variation, analytic weighted-noise shrinkage, synthetic high-variation-category recovery, positive covariance and hidden-query/post-report invariance. These are modest, uncertain development gains, not a large independently confirmed result.

## Short-range temporal calibration follow-up

`temporal_residual_diagnostic.py` uses only the 18 cohort-3 development IDs / 613 trials. Combined semantic residuals come from held-ID/all-video-disjoint predictions, then within-person/category means are removed. Fixed lag-one covariance is -0.26419, compared with -0.35780 under 4,999 within-person/category permutations (one-sided descriptive p = .0026). Mean removal and blocked categories make this null negative; the excess does **not** establish positive residual correlation. Lag three shows no positive effect (p = .891). These are exploratory diagnostics, not prediction gains or a mechanism claim.

`temporal_calibration.py` tests the limited short-range hypothesis directly: a temporal exponential covariance with fixed lengths of two/eight typical trial gaps is added to the previous combined semantic-matched personal prior. Its amplitude is fitted from **outer-training data only** by equal-person Gaussian marginal likelihood, within bounds 0–16. Each length has a diagonal-only control with the same marginal variance, separating temporal dependence from changed uncertainty. Ten-label allocations, original targets, old query sets and all 90,651 earlier control rows are preserved.

`cohort3_temporal_study.py` completes the full 18-fold run and replay: **6,285 new rows**, **96,936 total predictions / 6,804 scores**, all nested residual fits and exact static-reference parity. Both temporal amplitudes are **zero in every outer fold**. On the full 433 first-ten queries the model therefore equals the prior at **1.84929 MAE**, gain **zero**. On the 206 shared offline queries its best head is **1.58794**, worse than the strongest retained control at **1.57686**. Both gates fail. Two focused checks pass; the full suite reports **133 cases: 128 passed, five Torch skips**. A separate audit recalculates official targets, every query set, own-ten/video exclusions, source hashes, means and descriptive bootstrap intervals. The eight reserves remain unscored; no temporal improvement is claimed.

## Frozen theme-semantics follow-up

A feature-only check finds unseen query themes in **44/433** cohort-3 first-ten queries and **122/1,106** cohort-4 queries. `prepare_theme_vocabulary.py` reads only public pre-task theme strings for 18 cohort-3 and 32 cohort-4 development IDs; no rating columns or reserved/closed IDs enter the vocabulary. The resulting 84 themes are encoded by the frozen [all-MiniLM-L6-v2 sentence model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), pinned in `theme_encoder_protocol.json`. Inputs are fixed sentences about a theme, with no participant/video identifiers, numeric markers or post-task reports. This is a contextual-prediction hypothesis, not physiological decoding, and relies on theme availability at prediction time.

`extract_theme_embeddings.py` runs the published ONNX graph locally on CPU, with attention-masked token averaging and L2 normalization. The separate ignored `.venv-text` pins NumPy 2.4.6, ONNX Runtime 1.23.2 and tokenizers 0.22.2; `pip check` passes, and the older environments remain unchanged. The pinned model and tokenizer hashes, finite unit-norm 384-dimensional features, masked-pooling arithmetic, batch/padding consistency and a basic semantic-similarity check pass. This does not claim numerical equivalence to a separate PyTorch implementation. Encoder artifacts remain local under ignored `data/` and `out/`.

`theme_semantic_readouts.py` augments the original four pre-task one-hot groups with these vectors. Matched controls add unit-norm fixed random theme vectors, training-only word 1–2-gram TF-IDF or character 3–5-gram TF-IDF; unaugmented context is retained. All use participant-balanced Ridge20/100, the same raw category-residual target and population, half-offset or original hierarchical calibration. `cohort3_theme_study.py` preserves every previous control, all four own-ten allocations, the full **433 first-ten queries** and the separate **206 offline common queries**. All original Ridge20 raw predictions reproduce exactly.

The completed 18-fold development/replay verifies **37,710 new rows**, **134,646 total predictions / 9,504 scores**, unchanged source hashes and raw/calibration outcome-blinding on three real IDs. A separate calculation independently verifies official targets, every query identity, own-ten/video exclusions, all scores and selected descriptive intervals. Results are:

| Development regime | Best new semantic model | Strongest matched control | Gain and descriptive interval |
|---|---:|---:|---|
| Full first ten, 433 queries | 1.88456 | 1.84929 | -0.03527, [-0.13519, 0.06471], 6/18 IDs |
| Offline common, 206 queries | 1.62064 | 1.57686 | -0.04378, [-0.13441, 0.04259], 6/18 IDs |

Both gates fail. Frozen theme embeddings do not improve on the stronger personal calibration reference here; neither an extra model transfer nor reserve exposure is justified by this result. One focused readout test and the full core suite pass: **134 cases, 129 passed, five Torch skips**. Outputs are under `out/cohort3/theme_study/` and `out/theme_embeddings/`.

## Cohort-3 allocation-regime comparison

After the new physiological hypotheses fail, a separate comparison returns to **which ten personal ratings to collect**. It uses only already-audited cohort-3 development predictions, with **18 IDs and the identical 206 four-policy-common queries**. The reference is the strongest chronological/zero-label head across all existing development models; the candidate is the strongest existing offline-allocation head. This introduces no new predictor and does not improve on the existing best offline method.

The chronological matched-theme prior with shrinkage .1 and homogeneous variation scores **1.92196 MAE**; coverage allocation with the matched-theme .1 heterogeneous prior scores **1.57686**. The selected development gain is **0.34510 (17.96%)**, descriptive participant-bootstrap interval **[0.20556, 0.49169]**, improving **16/18 IDs**. It passes the declared credibility gate (.01 gain, 60% consistency and positive interval), while remaining below the 20% large-gain point target. Crossed fixed-head means are **1.92196 / 1.58024** under the homogeneous head and **1.92507 / 1.57686** under the heterogeneous head for chronological/coverage allocation. All four heads have exactly the same 206 query identities and targets.

This is an **offline calibration-regime comparison**: coverage may request later-session ratings. It is not an improvement on the unchanged prospective first-ten task, and the primary selected procedures also differ in their noise profile. Crossed controls are necessary to separate those changes. The interval is development-selected and does not establish independent improvement. Before any of the eight remaining cohort-3 IDs is scored, a new confirmation protocol must fix the selected procedures, crossed controls, training-only prior fitting, query-union rule, ten-label budgets and decision criteria. Those reserves were unscored at the development stage; the subsequent frozen confirmation below closes all eight under registry version 4. The evidence is `out/cohort3/allocation_followup/development_comparison.json`.

## Frozen cohort-3 offline allocation confirmation

`cohort3_allocation_confirmation.py` freezes the selected procedure before interpreting any numeric outcomes from the eight reserved cohort-3 IDs. Its development-only preflight reproduces five fixed procedures on P284/P305/P321, matches the original loader, checks hidden-query-rating invariance and finds no earlier saved scores for the reserved IDs across 139 tables. A separate metadata-only pass fixes **99 common query trials** before exposure. The protocol SHA256 is **`0c2d92f0f4b97f99809d269c4a6fa2460f8f8f5ea7d154f035fe5d92ba7260d5`**.

The primary candidate uses coverage-selected ten ratings with the matched-theme .1 heterogeneous prior; the reference is the strongest development chronological/zero-label head, the chronological matched-theme .1 homogeneous prior. Fixed crossed heads and a zero-calibration theme control are secondary. Only the original 18 development IDs train each test fold, after excluding every held-ID video identity before all inner nuisance fits. Each procedure sees only its own ten allocated arousal values; all unallocated values are masked. The four-policy video-union query rule exactly matches development, and all eight IDs are retained.

| Frozen primary comparison | Participant-ID macro MAE |
|---|---:|
| First ten chronological ratings | 1.59921 |
| Ten coverage-selected ratings | 1.37285 |

The reduction is **0.22636 MAE / 14.15%**, paired participant-bootstrap 95% interval **[0.07024, 0.37841]**, improving **6/8 held-out IDs**. The credibility gate passes; the prespecified **20% large-gain point target does not**. Fixed crossed-control means are 1.59882 for chronological/heterogeneous and 1.39362 for coverage/homogeneous; the zero-calibration theme control scores 1.70861. These fixed secondary results do not replace the primary comparison.

The full replay verifies **40 scores / 495 predictions**, all nested residual refits, pre-exposure allocation identities and masked/unmasked parity on P287/P308/P319. `verify_cohort3_allocation_confirmation.py` separately recomputes every official target, every query identity and own-ten/video exclusion, all outer/inner training-key hashes, all five macro means, the primary bootstrap interval, source hashes, freeze-before-exposure timing and registry lineage. The aggregate figure is visually checked at `out/cohort3/allocation_confirmation/heldout_comparison.png`, with a PDF export alongside it.

This supports an **offline calibration-regime benefit**, using later-session ratings when selected. It does not establish an unchanged prospective-first-ten gain, a physiological contribution, or a new predictor beating the existing best offline method. It assumes pre-task theme information is available at prediction time. Eight release IDs within cohort 3 do not resolve unknown cross-cohort human overlap. The evidence remains a small held-ID study, not an official competition test score.

At first exposure, `out/research_holdouts_v4.json` closes all eight IDs; versions 1–3 remain unchanged. None of these IDs may enter future training, model selection or new-method scoring. Only the exact frozen procedure may be replayed:

```powershell
.\.venv\Scripts\python.exe cohort3_allocation_confirmation.py --stage audit
.\.venv\Scripts\python.exe verify_cohort3_allocation_confirmation.py
.\.venv\Scripts\python.exe plot_cohort3_allocation_confirmation.py
```

A separate input-availability screen finds **16 additional unscored release-ID candidates across available days** (ten cohort-2, four cohort-3 and two cohort-4). The pinned file inventory is checked against the server; it matches the previous inventory. One earliest available session per ID is selected using rating presence and metadata availability only, with PREPROCESSED preferred over CURATED. Only metadata files are downloaded, and their hashes are recorded under `out/unused_participant_presence_screen/`. These are **candidate inputs, not yet an eligible confirmation pool**: video/marker/timing joins and adequate common-query coverage still need verification. Their numeric arousal values remain unused, and they must stay outside development or selection until a new protocol is frozen.

## Quiet-rest reference development experiment

A separate normalization hypothesis uses **paired day-1 resting recordings for the existing 32 cohort-4 development IDs**. The pinned release provides 64 BDF/map files (626.8 MB). `resting_reference_protocol.json` freezes that scope, source revision, metadata hashes and two ten-second windows at **2–12 / 16–26 seconds** inside public marker **10002**, the instructed 30-second quiet period without blinking or moving. Metadata calls these events artefacts, while the public marker dictionary identifies the instruction. The protocol uses the marker and measured segment coordinates; it does not treat the rest task as a measured neutral-arousal label. No new rating outcomes or reserved/closed recordings are downloaded.

`download_resting_reference.py`, `resting_reference_features.py` and `extract_resting_reference.py` produce 69 reference levels: 62 EEG regional/channel log-power or relative-power descriptors, transformed median conductance, five ECG level/variation descriptors and median pupil diameter. The EEG/ECG definitions match the video feature units; a valid stable pupil level is accepted at rest. Two-window finite medians preserve unavailable dimensions as missing. Raw/map/source hashes, all 64 measured quiet windows and every reference aggregation are verified. EEG references are available for **31/32 IDs**, and ECG, GSR and pupil references for **32/32**; every target trial remains eligible. All 64 raw files are verified excluded from Git.

Subtracting a per-person constant reference and then applying within-person median/IQR normalization **cancels the subtraction**. A focused check demonstrates this identity. `resting_reference_readouts.py` therefore compares **task-minus-rest** and **task+rest** under training-only global scaling with raw-task, original within-person-normalized task, rest-only, quality and missingness controls. EEG-only and fused levels use the same Ridge100/1000 settings and nested ID/video-disjoint semantic residual target. Missing paired references receive the exact calibrated raw-task fallback. This tests the resting anchor itself, with no target-row selection.

Five focused checks pass, including stable/invalid pupil handling, outside-window invariance, conductance domains, missing-reference aggregation, transformation invariance, hidden query outcomes and exact post-calibration fallback. `preflight_resting_reference.py` passes on real development ID P323: **23 raw / 90 calibrated heads**, both unchanged ten-label allocations, all validation ratings hidden from raw fitting, and unallocated ratings hidden from calibration. It computes no prediction-error statistic. The full core suite passes **139 cases: 134 passed, five Torch skips**.

`cohort4_resting_reference_study.py` is queued behind the conditional-physiology full replay **and** separate official-target/score verification. It will retain all **313 previous heads / 609,411 rows**, the original 1,106 first-ten queries and separate 841 coverage/common queries. The primary comparison tests resting correction against all matched controls; a declared secondary report also checks whether any new rest-only/control head improves on the strongest previous reference. Neither establishes a physiological mechanism. The complete run/replay verifies **175,230 new predictions**, **609,411 retained control predictions**, and **784,641 total rows / 25,792 scores**, including all 32 nested nuisance fits and three real raw/calibration outcome-blinding checks. The separate saved-output verifier passes every official target, score, per-model query set, own-ten/video exclusions, selected mean, descriptive interval and unchanged input hash. On the 1,106 first-ten queries the best resting-correction model scores **1.92615 versus 1.92028**, gain **-0.00587**, interval **[-0.02804, 0.01584]**, improving **15/32 IDs**. On the 841 coverage/common queries it scores **1.54642 versus 1.54304**, gain **-0.00338**, interval **[-0.02511, 0.01808]**, also **15/32**. Both gates fail. The secondary search across every new head, including rest-only controls, also finds no improvement over the strongest previous reference. **No resting-baseline gain is established**. The eight cohort-3 reserves remain unscored. Outputs are under `out/cohort4/resting_reference/`.

## Context-conditioned physiological follow-up

The next experiment uses **only the existing 32 cohort-4 development IDs / 1,427 trials**, with no new download or reserved data. Earlier physiological regressors used signal values without explicit pre-task categorical interactions. `conditional_physiology.py` now compares Ridge100/1000 products between signal values and expected/default/disagreement indicators, and native-categorical trees for context with EEG/EDA, ECG/pupil or full fusion. Ridge joint-additive and additive-signal models, semantic-only models, and semantic-plus-quality models are controls. All models share the same nested ID/video-disjoint semantic residual target and ten-label calibration rules.

Inputs are **131 physical descriptors** and **12 raw quality/timing fields**. Each signal and quality missingness flag is also provided to the quality-only controls, so availability cannot masquerade as an extra physical-value contribution. Signal values use the original offline, unlabeled within-ID median/IQR alignment; no causal-online claim is made. Missing physical input receives the exact corresponding **calibrated semantic-quality** fallback, retaining every query.

`cohort4_conditional_physiology_study.py` keeps **1,106 first-ten queries primary** and the existing **841 coverage/common queries secondary**. All **223 earlier calibrated/zero-calibration heads per regime** are retained as hash-bound controls (434,181 rows). The development-only P323 preflight passes all **90 new calibrated heads per regime** with validation outcomes hidden from raw regressors and unallocated outcomes hidden from calibration. Three focused checks pass, including recovery of opposite context slopes on held synthetic samples, query/post-report blinding, pre-task disagreement handling, and exact unavailable-input fallback. The full core suite passes **131 cases: 126 passed, five Torch skips**. The completed full refit replay verifies **175,230 new predictions**, all **434,181 hash-bound controls**, and **609,411 total predictions / 20,032 scores**. A separate saved-output check recomputes every official target, per-head query set, own-ten/video exclusions, score, selected mean and descriptive interval. On the 1,106 first-ten queries the best candidate scores **1.92535 versus 1.92028**, gain **-0.00507**, interval **[-0.03015, 0.02003]**, improving **15/32 IDs**. On the separate 841 coverage/common queries it scores **1.54852 versus 1.54304**, gain **-0.00548**, interval **[-0.03220, 0.02145]**, also improving **15/32**. Both gates fail. No context-conditioned physiological gain or independent confirmation is established; all eight cohort-3 reserves remain unscored.

A separate feasibility check examines all 32 development metadata files and the public marker dictionary. Neither provides rating-prompt onset markers, so the gaps after videos cannot be verified as clean delayed-response intervals. No post-video features are extracted; this check does not establish absence of delayed physiology. The record is `out/cohort4/postvideo_timing_feasibility.json`.

The first preflight caught a guard implementation error: it compared saved full-study hashes with core-module hashes. A direct comparison showed no changed shared inputs and exact full-study fingerprints. The new runner now verifies the complete spectral/cardiac study signatures; frozen parent sources and outputs were preserved. The failed guard log is archived separately. No performance scores were used to amend the model or inputs.

The isolated CUDA encoder benchmark runs faster but fails its original numerical-equivalence tolerance (maximum regional feature difference 0.000204 against tolerance 0.0001). The tolerance was retained and the verified CPU feature caches remain in use. This numerical difference is not a predictive improvement. Separately, the new median/IQR alignment helper exactly matches the old result on the recorded real-data parity check and reduces that preprocessing step from 5.79 to 0.107 seconds; this is a runtime improvement only.

Reproduce the completed cohort-2 neural readout and audit:

```powershell
.\.venv-eegfm-cuda\Scripts\python.exe -m unittest -v test_neural_readout
.\.venv-eegfm-cuda\Scripts\python.exe -u neural_readout_study.py --pool expanded68
.\.venv-eegfm-cuda\Scripts\python.exe -u report_neural_readout.py --pool expanded68
```

The separate cohort-4 waveform run and its queued audit use:

```powershell
.\.venv-eegfm-cuda\Scripts\python.exe -u cohort4_eegnet_study.py
.\.venv-eegfm-cuda\Scripts\python.exe -u report_cohort4_eegnet.py --wait
```

The complete waveform run and audit already exist locally under `out/cohort4/eegnet/`; these commands deliberately reproduce them.

All new findings remain exploratory. Large searches on observed development IDs cannot establish a competition improvement; a promising frozen procedure must still clear the predeclared development gate and then be evaluated once on the reserved IDs.

## Why this question

The downloaded starter example already illustrates the problem: its ECG+GSR concatenation scored below GSR alone, and its quality filter removed most trials from one participant. Those starter numbers are descriptive only and use a different target/evaluation from this pilot. We now test EEG+GSR, explicit sensor-availability handling, and stricter generalization.

This direction has a measurable outcome, established baselines, a controlled failure experiment, and modest compute requirements. A broad twelve-emotion classifier is harder to interpret under limited labels and shared stimuli. Predicting the entire EEG waveform from other sensors would make the initial project substantially larger.

## Run the pilot on Windows

From this repository directory:

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\habs.exe run --data ./sample --out ./out/pilot
.\.venv\Scripts\python.exe plot_pilot.py --out ./out/pilot
```

Or run the same entry point directly:

```powershell
.\.venv\Scripts\python.exe process.py --data ./sample --out ./out/pilot --max-participants 12
```

Root `requirements.txt` contains the job dependencies. `requirements-local.lock.txt` records the installed Windows environment. `process(data_dir, out_dir)` is the HABS-compatible entry point. The existing exploration/decoding notebooks are retained as reference examples.

## Pilot protocol, fixed before viewing the new model results

- **Inputs:** first twelve locally available day-1 PREPROCESSED emotion-video recordings, selected alphabetically. The local download manifest records the dataset revision. No new recordings are downloaded by the experiment.
- **Target:** `rating_arousal`, 1–9, with `TESTSUBJECT` treated as missing. Trials without matched ratings are logged and excluded from supervised evaluation. Ratings are not used to create subject-specific thresholds or normalize held-out participants.
- **Windows:** first 10 seconds following a paired video-onset marker; 2 preceding seconds for the GSR baseline. Incomplete windows are logged and excluded.
- **EEG:** record-map channel indices and header units; anti-aliased resampling from each file's header rate to 250 Hz (including P018 at 999 Hz), average reference over usable channels, regional theta/alpha/beta relative powers. Channels with nonfinite samples or standard deviation outside 0.1–1000 uV are rejected; fewer than half usable marks EEG unavailable. These are heuristic checks, not validated quality labels.
- **GSR:** baseline-relative rise, peak, slope and variability, with signed-log compression. Native header amplitude units are retained; these features are not claimed to be calibrated physical conductance. Nonfinite, near-constant, or more than 50% exactly repeated consecutive samples marks GSR unavailable. Flatness is a quality proxy, not ground-truth evidence that a participant was unresponsive.
- **Models:** training-label median, EEG-only Ridge, GSR-only Ridge, feature concatenation, concatenation trained with GSR dropout, equal prediction averaging, and quality-gated prediction averaging. Ridge alpha is fixed at 10; imputers/scalers are fitted only on each training fold. No model or threshold search is performed on these pilot test folds.
- **Quality-gated fusion:** weight the two unimodal predictions by the usable-EEG fraction and binary GSR availability. If neither is usable, return the training-label median. Predictions are clipped to the rating scale for every model.
- **Primary evaluation:** leave one participant ID out, additionally excluding every test-video identity from that fold's training set. Assertions verify both forms of separation. Participant-only holdout is a diagnostic comparison. Preprocessing is offline and uses organizer-preprocessed recordings; no online/causal decoding claim is made.
- **Failure conditions:** natural data and deterministic removal of GSR on 25%, 50%, or 100% of test trials. Masks are independent of target ratings and identical across models/protocols. Missing and detected-flat GSR use the same unavailable-modality route. This controlled test does not establish robustness to every kind of real sensor noise.
- **Primary metric:** per-participant MAE, averaged equally across participants, in arousal-rating points; lower is better. Trial counts and predictions are saved. Participant bootstrap intervals describe uncertainty in this small pilot; they are not independent confirmatory significance tests.

## First pilot observations (exploratory)

The run completed on 12 participant IDs, all from cohort 1. There were 431 paired video intervals, 409 eligible windows and **298 windows with a matching released arousal label**. All seven models used the same evaluated rows. The other 111 eligible windows had no participant/day/marker row in the released labels table; this prompted the source audit below; no labels were invented. The unmatched codes concentrate at repetition offsets 00, 06 and 12 across emotion categories. For P001, all 26 available metadata/table matches agreed on both video filename and arousal value. Metadata contains additional trials; the sources must not be silently substituted for each other.

Participant-and-video holdout, natural data; mean absolute error in 1–9 arousal points (lower is better):

| Method | Participant-macro MAE |
| --- | ---: |
| Training-label median | 2.070 |
| EEG only | 1.911 |
| GSR only | 2.057 |
| Early fusion | 1.963 |
| Early fusion + modality dropout | 1.959 |
| Equal late fusion | 1.961 |
| Quality-gated fusion | 1.953 |

**Adding GSR has not improved on EEG alone in this pilot.** The paired EEG-minus-gated difference was -0.042 points, with an exploratory participant-bootstrap interval of [-0.138, 0.053]. The gated advantage over the training median was 0.117 points, with interval [-0.099, 0.346]. These intervals span zero; neither a reliable fusion advantage nor a reliable gain over the constant baseline has been established.

P005 had only 5/35 eligible GSR windows passing the flatness heuristic, while the other eleven participants passed it throughout their eligible windows. This is useful evidence for inspecting sensor failures, but the quality rule itself still needs validation.

When every test GSR input was removed, quality-gated fusion matched EEG-only predictions by construction (MAE 1.911). Ordinary early fusion scored 1.887 in that condition, so this pilot does **not** establish superiority over the other fusion baselines under sensor failure either. A usable signal can still be unhelpful for prediction.

The next-stage audit and independently selected follow-up below were motivated by these pilot findings. Any further method development using these same twelve participants remains exploratory. No GPU job or remote code publication was performed for this research run.

## Label resolution and new-participant follow-up

The 111 omitted pilot windows have now been traced to session metadata using participant ID, day, marker, video identity and canonical-to-segment timing. All passed the 50 ms timing guard; the largest original-pilot timing difference was about 1.27 ms. They have no corresponding official CSV trial key. Of these metadata-only records, 102 are tagged `emotinder` and nine `default`. The exact reason they were omitted during CSV generation is not established by the released files.

The metadata and CSV are **not fully interchangeable**: P005/10600 has CSV arousal 6 versus metadata 5, and P018/10800 has CSV 1 versus metadata 2. Both official values are retained. P018 also has the same video filename under another marker; that other trial's rating is not copied. Filename alone is not a safe trial identifier.

Two label policies are therefore evaluated separately:

- **Primary, official CSV:** retain the original 298 rated pilot windows and all valid official labels for the new test participants. Missing CSV rows remain excluded from this benchmark.
- **Metadata sensitivity:** retain every official value, then add eligible metadata-only records with explicit `label_source`, `metadata_rating_tool`, timing error and conflict fields. This recovers all 111 pilot omissions and gives 409 training windows. These additional annotations are not claimed to be verified post-video self-reports. The two policies use different label coverage and must not be compared as if their test sets were identical.

Twelve additional cohort-1 participant IDs were selected uniformly without replacement from 49 eligible IDs, seed 20261106, excluding the original twelve. The selection was recorded before inspecting their signal quality or model performance. The original twelve supply training data; the new twelve are **test-only**. The strict condition additionally removes every new test person's video identities from the original training pool. All feature extraction, quality thresholds, model settings and failure masks remain unchanged. The source snapshot and original hash are preserved in `out/pilot/process_frozen.py` and `out/followup/study_plan.json`; the runner checks that preprocessing and estimator definitions match.

Reproduce after the original pilot and its frozen source snapshot exist:

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe -u followup_study.py
```

The runner downloads only the selected recordings, sidecars and session metadata at the original pinned dataset revision. It caches the new features under `out/followup/`. `label_resolution.csv` records every resolution; the `official_csv/` and `metadata_sensitivity/` subfolders contain separate predictions, fold errors, paired comparisons and figures. `combined_summary.csv` collects both policies without pooling them. All participant-derived outputs remain ignored by Git.

### Follow-up results

The completed follow-up covers **24 participant IDs in total**: the original twelve as training data and twelve newly selected, test-only IDs. There are 823 eligible windows: 611 with official CSV labels and 212 metadata-only annotations. All 298 original official training scores and video identities were verified unchanged.

The primary official-label policy has 298 training windows before per-fold video exclusions and **313 new test windows**. The metadata sensitivity policy has 409 training windows before video exclusions and **414 new test windows**. All twelve new test IDs occur in both analyses; no newly selected participant contributes training rows. The strict split removes overlapping videos separately for each test participant.

| Method | Official-label new test MAE | Metadata sensitivity MAE |
| --- | ---: | ---: |
| Training-label median | 1.984 | 1.948 |
| EEG only | 2.028 | 2.030 |
| GSR only | 1.969 | 1.982 |
| Early fusion | 1.967 | 1.998 |
| Early fusion + dropout | 1.972 | 2.004 |
| Equal late fusion | 1.971 | 1.974 |
| Quality-gated fusion | 1.972 | 1.976 |

These values use natural data and participant-and-video separation; lower MAE is better. The policies use different test coverage, so their columns do not estimate a causal benefit or cost of adding metadata labels.

For the primary test, the participant-paired EEG-minus-gated MAE difference was **+0.056**, with an unadjusted descriptive bootstrap interval **[0.011, 0.106]**. The median-baseline-minus-gated difference was only **+0.012**, interval **[-0.070, 0.091]**. Gated fusion therefore improved slightly over EEG alone on these new IDs, but did not establish an advantage over GSR, ordinary fusion, or the constant baseline. The multiple model/failure/protocol comparisons and small single-cohort sample limit inferential strength; these are not population-wide or clinical performance claims. Under the metadata sensitivity policy, the constant baseline had the lowest point-estimate error.

All nine unit checks pass, including protection of conflicting official values, exclusion of mistimed metadata, nonstandard sampling rates, and enforcement of the fixed training-ID pool. Integration checks verify that every evaluated condition uses identical trial rows across its seven models, all predictions are finite and bounded to 1–9, and full GSR removal makes gated predictions equal EEG-only predictions. The original model features and estimator definitions match the preserved frozen source.

**Remaining provenance question for the organizers:** why are the metadata-only trials omitted from `labels_train.csv`, and are their `emotinder`/`default` arousal annotations valid for the intended participant-reported-arousal target? Until confirmed, they remain a separate sensitivity analysis rather than replacements for the official CSV. The original 111 omissions are fully traceable, while the export-generation decision remains outside the evidence in the release.

## Expanded features and nested model selection

The previous 24 participants now form the **development set**: their earlier results have already informed the project. A further twelve cohort-1 participants are selected randomly, without replacement, from the remaining 37 eligible IDs (seed 20261107; a seed value, not an experiment date). Their IDs, the candidate list, source hashes, label policy and comparison plan are saved before extracting their signals or evaluating their scores in `out/improved/study_plan.json`. Only official CSV ratings enter this study.

`enhanced_features.py` adds regional delta/theta/alpha/beta/low-gamma power, absolute and relative power, log-power change from a two-second prestimulus baseline, frontal/posterior left-right asymmetry, Hjorth mobility/complexity, and early/late GSR response and derivative summaries. All are computed within the current trial without using labels or other participants. The short EEG baseline can be noisy, especially for delta power; these are candidate features, not established physiological biomarkers. GSR amplitudes retain their original unit limitation. Sensor quality remains a heuristic.

The twelve fixed candidates include the training median, the original fusion and GSR Ridge models, expanded-feature Ridge (alpha 10/100/1000), RBF support-vector regression (C 1/10, epsilon 0.2), single-modality SVR, Extra Trees, and absolute-error gradient boosting. Expanded models give participants equal total fitting weight. Imputation and scaling are fitted inside each training fold. Identifier, video, marker, emotion-category, and metadata-rating columns never enter the feature matrix.

Selection minimizes participant-macro MAE in leave-one-development-participant-out validation, also removing all validation videos. For each fresh test participant, **all their videos are first removed from the entire development pool, including the inner model-selection data**. The same candidate search is then repeated on that reduced pool and its winner refitted. Thus model settings can differ across final folds: the evaluated method is the predefined selection procedure, not a single globally chosen fitted model. No fresh participant supplies training or validation rows. Development rankings are exploratory and are not presented as unbiased performance estimates.

The primary comparison is selected-procedure versus training-median MAE on the same fresh participants. Old EEG, GSR, early fusion and quality-gated fusion are secondary comparisons. Natural data is primary; deterministic 50% and 100% GSR removal are secondary stress tests, without retuning. Reports include participant-paired differences, bootstrap intervals, and descriptive paired sign-flip results. Small single-cohort data, shared stimuli across test people, and multiple secondary comparisons still limit inference.

Reproduce from the existing setup and follow-up manifests:

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe -u improve_models.py --stage download
.\.venv\Scripts\python.exe -u improve_models.py --stage development
.\.venv\Scripts\python.exe ablate_features.py
.\.venv\Scripts\python.exe -u improve_models.py --stage final
.\.venv\Scripts\python.exe check_model_results.py
```

`Run Model Comparison.cmd` runs these steps in sequence. The study stops if its recorded source hashes change. Per-participant feature caches bind to extraction source and recording size/mtime. Outputs, selections and split audits stay in ignored `out/improved/`; `frozen_source/` preserves the experiment implementation. The existing `process.py` remains the original pilot entry point; this experiment does not silently replace the competition workflow with an unvalidated model. See the installed scikit-learn documentation for [grouped validation and preprocessing within folds](https://scikit-learn.org/stable/modules/cross_validation.html).

Two supplementary checks were added after protocol freeze and never alter the selected final models. `ablate_features.py` compares original, expanded EEG, expanded GSR and expanded fusion features on development participants only, using the same participant-balanced fitting weights and Ridge alpha 100/1000. `check_model_results.py` verifies saved predictions, targets, fold membership, inner selection scores, unchanged source hashes and missing-GSR fallback; it also compares the selected procedure against a training mean and participant-balanced training median. Those additional constants are secondary diagnostics, not replacements for the prespecified primary comparison.

### Completed model-search results

The development set contains **611 official-label trials from 24 participants**. The new test set contains **338 official-label trials from twelve additional participants**, out of 414 eligible windows. All twelve selected IDs contributed test data; no participant was replaced based on quality or scores. There were no CSV/metadata video conflicts in the new recordings. The extra metadata-only annotations were not promoted into training targets.

Expanded features give 70 EEG inputs, twelve GSR inputs, and two availability/quality inputs for full fusion (84 total). The original baseline uses nine EEG and four GSR inputs. All 611 original labelled trials retained matching original features, quality flags, targets and video identities.

On development data, expanded Ridge alpha 100 had the best search score: **1.920 MAE**, versus 1.932 for original early fusion. In the development-only matched ablation, keeping alpha 100 and participant-balanced fitting weights fixed gave 1.944 for original features versus 1.920 for expanded fusion; expanded EEG and GSR alone gave 1.998 and 1.964. These are exploratory development comparisons, not confirmation of an advantage.

The final nested procedure selected expanded Ridge alpha 100 for four fresh participants, expanded Ridge alpha 1000 for three, original early fusion for three, original GSR for one, and the training median for one. Selection used only the respective video-excluded development pool. Different choices across folds are part of the fixed procedure, not choices made after seeing test errors.

Natural-data fresh-test results, participant-macro MAE (lower is better):

| Method | MAE | Comparison status |
| --- | ---: | --- |
| Original GSR Ridge | 2.036 | Prespecified secondary |
| Training mean | 2.043 | Additional constant diagnostic |
| Original quality-gated fusion | 2.061 | Prespecified secondary |
| Original early fusion | 2.088 | Prespecified secondary |
| Participant-balanced training median | 2.111 | Additional constant diagnostic |
| Original EEG Ridge | 2.119 | Prespecified secondary |
| Nested-selected procedure | 2.130 | Evaluated new procedure |
| Training median | 2.166 | Prespecified primary baseline |

The primary paired gain (training-median MAE minus selected-procedure MAE) was **0.036 points**, with descriptive 95% participant-bootstrap interval **[-0.103, 0.208]** and two-sided sign-flip p = 0.703. Seven participants improved, four worsened, and one tied. The selected procedure was 0.041 points worse than original early fusion and 0.094 points worse than original GSR on average. The supplementary training-mean baseline also outperformed it by 0.087 points. These results do not establish a dependable improvement or a multimodal advantage.

Missing-GSR stress-test MAE:

| Method | Natural data | 50% GSR removed | 100% GSR removed |
| --- | ---: | ---: | ---: |
| Training median | 2.166 | 2.166 | 2.166 |
| Original EEG | 2.119 | 2.119 | 2.119 |
| Original GSR | 2.036 | 2.037 | 2.039 |
| Original early fusion | 2.088 | 2.098 | 2.102 |
| Original gated fusion | 2.061 | 2.089 | 2.119 |
| Nested-selected procedure | 2.130 | 2.167 | 2.167 |

Original GSR gives almost the same error with every GSR feature imputed, and a constant training mean is competitive with all models. This suggests that predicting the rating distribution's centre explains much of the observed performance; it does not prove that physiology contains no arousal information. The current features and evaluation have not demonstrated a useful incremental signal. Gated fusion still falls back to EEG exactly under complete GSR removal, but that guarantee does not establish superior predictive performance.

**Decision:** retain the original methods as reference baselines and keep the expanded models as research candidates. Do not promote the development winner as a validated competition improvement. A productive next experiment would examine participant-level feature normalization and rating-scale variation on development data, with a newly reserved test set; these twelve test participants must not be reused to claim fresh confirmation after further tuning. There are 25 remaining eligible cohort-1 IDs in the original available-recording pool, before any further availability checks. No labels, quality thresholds or candidate settings were changed in response to the final errors.

The final audit checked **6,084 predictions**, identical trial coverage across methods, all inner/outer split counts and exclusions, saved model choices against inner scores, finite bounded predictions, unchanged source hashes, and the full-missing-GSR fallback. All **15 unit tests** pass. `verification.json`, `preflight_checks.json`, `split_audit.json`, `inner_selection_*.csv`, `selections.csv`, `paired_comparisons.csv` and `constant_diagnostic_*.csv` preserve the evidence under `out/improved/`. `final_comparison.png` shows the fresh-test errors and paired participant gains. Code and participant-derived outputs remain local; no GPU job or remote publication was performed.

## Participant normalization and rating adaptation study

`participant_study.py` uses the previous **36 participants / 949 official-label trials as development data**. Sixteen fresh participants are selected without replacement from the remaining 25 eligible cohort-1 IDs, seed 20261108 (an arbitrary seed, not a date). Nine IDs remain reserved. Selection, source hashes and the analysis protocol are recorded in `out/participant_study/study_plan.json` before fresh signal extraction or evaluation. An integer-target casting correction preceded all model evaluation. A later development-only audit found one repeated calibration video among later trials for P005; the protocol was amended before any fresh scoring to exclude all calibration-video identities from queries. Both amendments and the superseded source/development scores are preserved. Earlier experiment source and outputs are preserved.

There are two distinct evaluation settings:

- **Offline, zero participant ratings:** robust feature normalization uses each person's unlabelled batch (median/IQR, standard-deviation fallback for tiny IQR, clipping at +/-5). Training-person normalizers see only fold training rows, after video exclusion. New-person normalizers use that person's batch of signal features without reading ratings. Global imputers, scalers and models are fitted on training rows only. This is explicitly transductive batch adaptation, not online prediction; one query's signal can affect another query's feature normalization.
- **Five-rating calibration:** the first five officially rated trials in BDF-onset order provide calibration ratings. Their labels are never scored as queries. Remaining trials whose video IDs do not occur in calibration form a separate query benchmark. Candidate offsets are mean calibration residuals, multiplied by 5/(5+k), with k selected from 0/5/20 on inner validation query errors. Simple first-five means, medians and a fixed k=5 shrunk mean are strong calibration-only comparators. A zero-rating model is also evaluated on the identical query trials.

Thirteen fixed candidates cover constant training priors, original GSR, raw expanded Ridge alpha 100/1000, normalized fusion and unimodal Ridge, and within-training-person centred or standardized rating targets. Centred targets are mapped back using the balanced training-person mean; standardized targets also use the mean training-person within-person SD (floor 0.5). A new participant's unknown rating mean/SD never enters zero-rating predictions. These target mappings are assumptions tested by validation, not recovered personal scales.

For each fresh person, all their video IDs are removed from the entire development pool before inner selection. Inner leave-one-person-out folds additionally remove the validation person's videos before fitting **or computing training-person normalizers/target statistics**. Zero-rating and calibrated candidates are selected separately by participant-macro MAE. Validation batches with at most five rows contribute to zero-rating selection but not calibrated-query selection. The primary comparison is zero-rating selected procedure versus training mean. Calibration comparisons are secondary and use identical query rows; comparing raw MAE across the two settings would mix different trial coverage.

Development participants' mean ratings range from 1.85 to 6.45. Their equal-person between-participant variance is 0.825, versus mean within-participant variance 4.686. These differences can reflect stimuli and state as well as response style. Development-only validation favoured raw expanded Ridge alpha 1000 (MAE 1.992) over the tested normalizations; five-rating adjustment with k=5 scored 1.900 on separate development queries after the calibration-video guard. These are model-development findings, not fresh-test evidence.

Reproduce after the previous model-comparison artifacts exist:

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe -u participant_study.py --stage download
.\.venv\Scripts\python.exe -u participant_study.py --stage development
.\.venv\Scripts\python.exe -u participant_study.py --stage features --part 0
.\.venv\Scripts\python.exe -u participant_study.py --stage features --part 1
.\.venv\Scripts\python.exe -u participant_study.py --stage final
.\.venv\Scripts\python.exe report_participant_study.py
```

The two feature partitions contain disjoint people and can run in separate terminals. `Run Participant Study.cmd` runs the full sequence. Caches reuse the frozen signal extractor from the previous experiment. Results, label-source audit, per-person inner selection scores and split membership remain under ignored `out/participant_study/`. `report_participant_study.py` independently checks saved targets, source hashes, candidate selection, participant/video exclusions and separation of calibration/query markers, then generates scientific figures. The source documentation for [robust median/IQR scaling](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html) and [preprocessing leakage](https://scikit-learn.org/stable/common_pitfalls.html) provides general context; our batch-adaptation setting is stated explicitly above.

### Fresh normalization/calibration results

The final evaluation contains **16 new participants, 395 officially rated trials, and 315 separate query trials after five calibration ratings per person**. No fresh query repeated a calibration video after the guard. This brings the complete local study to **52 participant IDs and 1,344 official-label trials**. The previous 36 people served only as development data for this experiment. Nine eligible cohort-1 IDs remain unused for future testing.

No-rating prediction on all 395 fresh rated trials:

| Method | Participant-macro MAE |
| --- | ---: |
| Training mean | 1.881 |
| Participant-balanced mean | 1.884 |
| Participant-balanced median | 1.893 |
| Validation-selected procedure | 1.902 |
| Original GSR | 1.929 |
| Original fusion | 1.940 |

The primary comparison failed to establish an improvement: the training-mean-minus-selected difference was **-0.021 points**, descriptive 95% participant-bootstrap interval **[-0.087, 0.040]**, exact paired sign-flip p = 0.531. The normalized/centred/scaled candidates did not provide a reliable advantage over training priors. This is evidence against promoting the tested normalization procedures, not evidence that every possible normalization is ineffective.

The following methods all use the **same 315 query trials**. Only the calibration methods receive the first five ratings; zero-rating approaches receive none:

| Method | Personal ratings provided | Query MAE |
| --- | ---: | ---: |
| Fixed shrunk calibration mean | 5 | 1.777 |
| Validation-selected calibrated EEG/GSR procedure | 5 | 1.799 |
| First-five rating mean | 5 | 1.827 |
| Population training mean | 0 | 1.847 |
| Zero-rating selected procedure | 0 | 1.872 |
| First-five rating median | 5 | 1.997 |

The fixed shrunk calibration rule is **(training-population mean + mean of the five calibration ratings) / 2**. It was a prespecified comparator, not a rule tuned against the fresh scores. Its point-estimate error is 0.069 points (about 3.8%) below the population mean on identical queries, with improvements for ten of sixteen people. An additional exploratory paired contrast gives interval **[-0.021, 0.168]**, so this small-sample gain is not established reliably. The rule requires five actual self-reports; it is not a zero-rating or physiology-only predictor.

Calibration of the selected EEG/GSR procedure improved over its selected zero-rating counterpart by **0.073 points**, interval **[0.007, 0.150]**; the exact sign-flip p = 0.065 does not cross 0.05. Relative to the stronger population-mean comparator, its gain was **0.047**, interval **[-0.031, 0.136]**. It was 0.022 points worse than the simple fixed calibration-only rule on average. All of these calibration comparisons are secondary; one favourable unadjusted interval must not be presented as decisive evidence among multiple contrasts. The two evaluation settings have different coverage, so compare methods within each table rather than comparing their raw MAEs across tables.

**Decision:** keep five-rating calibration as a practical candidate and the fixed shrunk mean as a strong personalization baseline. Preserve the no-rating training prior for participants who cannot provide calibration ratings. The current data do not justify claiming that EEG/GSR improves on these strong priors, and the expanded normalization candidates are not promoted. The new test people have now been inspected; further model changes must use development data and a genuinely new test plan, rather than repeated selection against these results.

All **21 unit tests** passed. The independent audit passed **4,260 predictions**, source-hash integrity, saved inner selections, participant/video exclusions, calibration/query separation and identical trial coverage. `verification.json`, `split_audit.json`, `inner_*.csv`, `zero_paired.csv`, `calibrated_paired.csv`, and `calibration_constant_diagnostic.csv` preserve the evidence in `out/participant_study/`. The inspected figures are `fresh_comparison.png` and `development_rating_differences.png`. Research changes remain local and uncommitted; no GPU job or remote publication was performed.

## Signal audit and final preprocessing test

This stage uses **all 52 previously inspected participants / 1,344 official-label trials for development**. The nine remaining available cohort-1 IDs were reserved before further development, without quality or outcome selection. Their recordings were downloaded in advance but not extracted or inspected until the procedure was frozen. Reservation, pinned dataset revision, source hashes, candidate list and endpoint definitions are preserved in `out/signal_audit/`.

### What the development audit established

1. **Our older fork's loader lacked the organizer's GSR conversion.** Earlier models deliberately used signed-log raw voltage features; those must not be interpreted as conductance. The current [organizer loader at commit bb32443](https://github.com/HABS-BRAIN/habs-hackathon-template/blob/bb32443c2b68641b2e894cbfacf8b345c05ab6ab/starting_notebooks/bdf_loader.py) supplies a nonlinear conversion: interpolate resistance in kiloohms from voltage in volts, then compute conductance as 1000/resistance in microsiemens. `clean_signals.py` reproduces that table exactly. A full upstream source snapshot is preserved in `out/signal_audit/organizer_loader_bb32443.py`. Correct units improve physical interpretation; they do not guarantee improved prediction.
2. **GSR availability is limited.** Raw flatness checks gave mean participant availability 86.4%; adding the organizer calibration-domain guard reduces it to 81.5%. Five development participants have no trials passing the new GSR rules. Out-of-range values are outside a documented calibration domain, not automatically proof of broken sensors. Raw plateau examples and their endpoint-clamped conversions are shown in `development_gsr_audit.png`; such values are masked rather than treated as valid emotional responses.
3. **Most EEG is retained, with an important exception.** The new block/channel quality fraction averages 98.2% across development people. One participant retains about 33.4%, with large voltage excursions (first inspected trial median channel peak-to-peak about 451 uV). These are heuristic flags, not expert-validated artifact labels; the old broad standard-deviation gate passing a channel was not sufficient evidence of clean EEG.
4. **The pre-video baseline is not guaranteed resting activity.** The starter notebook already warns that the preceding two seconds can contain activity from the previous rating. New EDA features therefore use only the current video, and EEG uses seconds 1–9. The matched old-feature/calibrated-GSR control retains the old baseline to separate changes rather than silently rewriting every comparator.
5. **The small learned advantage is fragile.** Development's best no-rating signal candidate, calibrated GSR Ridge alpha 1000, scores 1.953 MAE versus 1.961 for the training mean. Ten within-training-person label shuffles give mean 1.962 (range 1.960–1.964), preserving each person's label distribution while breaking trial alignment. This is a sanity check after candidate selection, not a formal permutation significance test. A size- and participant-composition-matched video-overlap diagnostic scores 1.910 versus 1.953 under strict video holdout; resubstitution error is 1.835. Those exploratory gaps show why training scores and overlapping-video results are optimistic references for our intended generalization. They do not isolate one biological cause or prove physiology contains no arousal information.

Two development recordings were additionally compared with their CURATED counterparts. Their GSR DC levels remain broadly comparable, with aligned-example correlations about 0.87/0.90; the observed between-person voltage-scale differences are not explained simply by every PREPROCESSED GSR channel having its DC level removed. This check covers two examples, not the entire acquisition system or the calibration table's physical accuracy.

### Revised preprocessing and controls

GSR is converted using the pinned organizer table. A video with more than 1% of samples outside its domain, more than 50% exactly repeated adjacent samples, or negligible converted variation marks that modality unavailable. New features describe 2-Hz-smoothed conductance level, early/late change, drift, positive/negative variation and detrended local peaks within the ten-second video, plus shape/noise measures. These are exploratory EDA descriptors, not validated skin-conductance-response detections. The conversion clamps endpoints exactly as the organizer function does, while quality flags prevent prolonged clamping from being interpreted as valid reactivity.

EEG uses header-verified units/rates and trial-local resampling/filtering at 250 Hz and 1–40 Hz. Eight one-second blocks inside seconds 1–9 reject channel/block standard deviations outside 0.5–80 uV, peak-to-peak above 150 uV, or extreme variance relative to the other channels. Blocks with fewer than half usable channels are unavailable. A median reference, robust regional spectra, early/late power differences and electrode-level alpha/beta features summarize retained blocks. Fewer than four available blocks yields missing EEG features. Every labelled trial remains in the benchmark; only its unreliable modality features are imputed.

MNE reads EEG faster, while pyEDFlib supplies native GSR and verified annotations. Their first-channel physical scaling is checked in every file. The parity audit caught a new-extractor comparator mistake before modelling: separately rounded endpoints produced 2,499 rather than 2,500 samples in two rated legacy EEG windows, changing Welch's segment count. Fixed-duration slicing now matches the preceding frozen extractor. Five affected recordings, including unrated edge cases, were re-extracted; unaffected caches were migrated only after verifying unchanged clean-feature function ASTs and unchanged epoch lengths. Migration history is recorded in `cache_migration.json`. All **1,344 legacy labelled feature rows now match to maximum absolute error about 2.5e-14**. Earlier published experiment outputs were not changed by this preflight repair.

Fourteen fixed candidates cover the population mean, original voltage GSR/fusion, matched raw-voltage and converted-GSR controls, new EDA, new EEG, full/compact fusion, and a training-person-centred target variant. Ridge settings are fixed at the documented 10/100/1000 values. Development favours calibrated GSR for zero-rating prediction (1.953) and original voltage GSR with five-rating shrinkage for calibrated queries (1.868). New EEG and fusion features do not establish an improvement on development priors.

The **primary final comparison** is the validation-selected, five-rating-calibrated procedure against the fixed calibration-only shrunk mean on identical query trials. Five chronological ratings and shrinkage k=5 are fixed from the preceding study; their video identities cannot reappear in queries. Zero-rating comparisons are secondary. For each final person, all their video IDs are excluded from development before inner leave-person-out model selection; inner validation video IDs are also excluded from training. Training means, imputers and scalers are fitted inside those folds. Labels from final queries never enter fitting or calibration. All predefined ablations are reported rather than choosing a winner from final errors.

Reproduce within the existing prepared workspace (previous study artifacts, reservation and pinned downloads required):

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe -u signal_study.py --stage development
.\.venv\Scripts\python.exe -u signal_study.py --stage shuffle
.\.venv\Scripts\python.exe report_signal_study.py --development-only
.\.venv\Scripts\python.exe signal_study.py --stage freeze
.\.venv\Scripts\python.exe -u signal_study.py --stage final
.\.venv\Scripts\python.exe report_signal_study.py
```

`Run Signal Audit.cmd` also rebuilds missing development feature caches before these stages. The frozen source guard prevents modifying the method while reusing this final holdout. Methods use offline filtering and ten-second observations, not live causal inference. All nine held-out people are tested regardless of observed signal quality. After this evaluation no uninspected cohort-1 recording remains in the original available pool.

### Final nine-person results

All nine reserved IDs contributed data: **231 official-label trials and 186 separate query trials after five calibration ratings per person**. All modalities' unreliable features were imputed rather than excluding people or labels. Calibration and query video IDs were disjoint. The completed local experiments now cover **61 cohort-1 participant IDs and 1,575 officially labelled trials**. No uninspected recording remains in the originally reserved PREPROCESSED/day-1 cohort-1 pool; this does not mean the entire multi-cohort dataset has been exhausted.

Zero-rating results on identical 231-trial coverage (participant-macro MAE; lower is better):

| Method | MAE |
| --- | ---: |
| Population training mean | 2.192 |
| Original voltage GSR | 2.197 |
| New EEG features, Ridge 1000 | 2.199 |
| New EDA dynamics, Ridge 1000 | 2.207 |
| Converted GSR with old features, Ridge 10 | 2.209 |
| Validation-selected procedure | 2.215 |
| New fusion, Ridge 1000 | 2.217 |
| Original expanded fusion | 2.224 |

The population-mean-minus-selected paired difference is **-0.023**, descriptive interval **[-0.050, -0.004]**, with exact paired sign-flip p = 0.070. The different summaries are not a basis for claiming a significant gain: the selected method's point error is higher, and it has not improved on the prior. Secondary model rankings must not be used to choose another final winner.

Five-rating results on identical 186-trial query coverage:

| Method | Query MAE |
| --- | ---: |
| Population mean, no personal ratings | 2.236 |
| Calibration-only shrunk mean | 2.255 |
| Zero-rating selected procedure on these queries | 2.258 |
| Validation-selected calibrated procedure | 2.260 |
| New EDA dynamics with calibration | 2.263 |
| Converted GSR with old features and calibration | 2.266 |
| Original expanded fusion with calibration | 2.273 |
| New EEG with calibration | 2.278 |
| New fusion with calibration | 2.280 |

The **primary comparison**—calibration-only MAE minus selected calibrated MAE—is **-0.005 points**, with descriptive 95% participant-bootstrap interval **[-0.034, 0.021]** and exact paired sign-flip p = 0.766. Four people improved, and five did not. Adding the selected signal model therefore did not establish an improvement over the same five-rating information alone. Calibration also failed to improve on the population mean in this group, so the previous sixteen-person calibration point gain has not replicated here. Absolute errors across stages use different people/trials; they cannot be attributed to preprocessing changes by comparing stage averages.

**What we can conclude:** the missing GSR conversion and overly permissive quality checks were real limitations and are now addressed in the revised feature pipeline. Their correction was insufficient to obtain a reliable cross-person, cross-video arousal improvement. Near-prior performance after within-person training-label shuffling, and better performance with video overlap even after size matching, are consistent with little demonstrated transferable trial-specific signal in these representations. They do not prove absence of emotion information, validate every quality threshold, or isolate a single biological cause. The organizer calibration's applicability remains an assumption; two CURATED/PREPROCESSED comparisons and visual inspection provide limited supporting checks, not an independent sensor calibration.

**Decision:** keep the corrected preprocessing for physically interpretable signal analysis, retain constant and calibration-only priors as mandatory comparators, and do not promote these models as a validated competition improvement. Further development can use the observed data, but independent confirmation needs a genuinely new pool, with cross-cohort identity reconciliation if expanding cohorts. The final nine people must not be recycled as a fresh test set after more tuning.

All **30 unit tests** passed. The independent audit passed **3,522 predictions**, reproduced both selected procedures from saved training/calibration inputs, and verified targets, source hashes, inner model choices, participant/video exclusions, and calibration/query separation. `verification.json`, `legacy_parity.json`, `cache_migration.json`, `development_shuffle_control.csv`, `development_generalization_diagnostic.csv`, `selections.csv`, `split_audit.json`, `inner_*.csv` and both settings' paired comparisons are stored under ignored `out/signal_audit/`. The inspected figures are `development_gsr_audit.png` and `final_comparison.png`. Frozen source snapshots preserve the method as tested. Changes remain local and uncommitted; no GPU job or external publication was performed.

## Cohort 2: ECG and pupil extension

The released participant table contains **383 globally unique release IDs**, while the available PREPROCESSED day-1 metadata covers **292 recordings**. The paper explicitly permits someone to return in another cohort under a different ID. Neither the table nor session metadata supplies a published cross-cohort identity map; the metadata `source` field is generic. Distinct IDs, the 383/355 count difference, age/gender similarity and signal similarity cannot establish human identity. We performed no biometric or demographic matching. The user does not have an organizer mapping.

We reserved **40 cohort-2 IDs from 100 available day-1 IDs with official arousal labels**, sampled without replacement with seed 20261110: the first 24 train and tune, the other 16 test. The seed is an arbitrary integer. The reservation preceded quality and outcome inspection and is recorded in `modalities_protocol.json`. All fitted coefficients, imputers, scalers and inner model choices for the final cohort-2 test use **cohort 2 only**. The 61 previously inspected cohort-1 IDs serve only for signal engineering/diagnostic checks. Their cross-cohort human overlap with this experiment remains unknown, so this is a **within-cohort-2 ID-disjoint test**, under the usual one-person-per-ID-within-cohort assumption; it is not verified globally new-person confirmation.

`cardio_pupil.py` adds six ECG summaries and ten pupil summaries. ECG is median-centered, resampled to 250 Hz with linear boundary padding, filtered at 5–20 Hz and detected using a squared-envelope peak heuristic. Rate, rate change, short RR dispersion/differences and QRS amplitude variation are computed from ten-second windows. Development plots exposed a DC-offset/zero-padding edge artifact that suppressed genuine beats; the fix precedes final testing and has a synthetic offset-invariance regression check. These short-window summaries are not clinical HRV measures, and detector quality flags are heuristic. See [SciPy's resampling boundary documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html).

Pupil timestamps use the record map's effective rate, onset and total master samples, following the organizer's approximate uniform-clock reconstruction. The BDF's stored native rate alone can produce substantial timing drift. Missing tail samples remain absent. Diameter values are checked in millimetres, median-binned at 20 Hz and screened for abrupt changes/coverage before within-video early-reference and relative-response features are calculated. A development check corrected a velocity filter that had mistakenly treated normal native-frame jitter as unusable data. Brightness, gaze and visual content remain pupil confounds; video separation reduces direct stimulus memorization but does not establish emotion-specific causality.

The final **18-candidate grid**, fixed before test extraction, covers constants, ECG, pupil, relative pupil, EEG/EDA, new-modalities fusion, four-modalities fusion, RBF SVR, fixed late fusion and quality flags alone. Ridge penalties are 100/1000. A training-only first pass found the median prior stronger than the squared-error models; three controlled histogram-boosted tree candidates were added before freezing, using absolute-error loss to match MAE. Their identical settings are 100 iterations, learning rate .05, at most seven leaves, minimum 30 samples per leaf, 32 histogram bins, L2 penalty 10 and no internal early stopping. These tree candidates use equal trial weights; Ridge/SVR use inverse participant-count weights. A weighted 255-bin tree configuration was much slower in training-only timing checks and did not win development selection; its scores are preserved in `out/new_modalities/development_weighted_255bin_trees/`. EEG/EDA, ECG+pupil and four-modality versions allow a matched model-family comparison. The initial development grid/configuration is preserved in `out/new_modalities/development_before_absolute_error_models/`.

The fixed EEG/EDA Ridge comparator uses alpha=1000. Missing sensor features are imputed inside training folds; no held-out ID is removed or replaced for poor signal quality. Every modality uses identical official-label rows, checked against metadata video identity and marker timing. Cohort 2 uses a continuous rating tool, whereas cohort 1 used integer ratings, so lower error across cohorts cannot itself demonstrate a method improvement. During preflight, concurrent workers were found capable of stamping old loaded logic with a newly edited source file's hash. All obsolete workers completed, all 85 engineering/training feature caches were rebuilt with stable source, and a loaded-source guard plus a regression test now reject that situation. ECG checks replayed one trial from every training ID before freezing; test features were still uninspected.

Inner leave-ID-out validation also excludes each validation ID's video identities. Before inner tuning for each final ID, all that final ID's videos are removed from the training pool. The **primary endpoint** compares the zero-rating selected procedure with training mean, training median and fixed EEG/EDA on identical trials. Added physiology must improve over the rating priors as well as EEG/EDA, including the matched tree comparator. The secondary endpoint uses the first five chronological ratings, fixed offset shrinkage k=5 and later queries with different video identities; calibration-only mean/median priors and zero-rating predictions are mandatory controls. Participant-macro MAE, participant-paired differences, bootstrap intervals and descriptive exact sign-flip results are saved. Multiple comparisons, only 16 test IDs and shared stimuli across test IDs limit inference.

Reproduce after Hugging Face approval/login, from this repository:

```powershell
.\.venv\Scripts\python.exe modal_study.py --stage download
.\.venv\Scripts\python.exe modal_study.py --stage extract-train
.\.venv\Scripts\python.exe cohort_audit.py
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe modal_study.py --stage train
.\.venv\Scripts\python.exe modal_study.py --stage freeze
.\.venv\Scripts\python.exe modal_study.py --stage extract-test
.\.venv\Scripts\python.exe modal_study.py --stage final
.\.venv\Scripts\python.exe report_modal_study.py
```

The frozen plan refuses first-time test extraction before freezing and records source hashes/snapshots. Results, per-person inner choices, label/timing checks, sensor-quality summaries and the independent prediction replay remain in ignored `out/new_modalities/`. `report_modal_study.py --development-only` draws engineering diagnostics; it also expects the earlier cohort-1 diagnostic recordings. Source code and the reservation are reviewable; recordings, derived participant tables and credentials remain private.

### Completed cohort-2 test

All 40 reserved IDs contributed data, with **1,152 training and 762 held-out officially rated trials**. The shared eligibility policy requires a two-second pre-video baseline, paired interval of at least 9.9 seconds and a complete ten-second signal window. The 1,994 eligible windows include 80 without an official rating (47 train, 33 test); these were logged and were not assigned invented targets. A further 155 official rated markers lack an eligible window: 119 short intervals, 32 insufficient pre-video baselines and four combined short/baseline/tail failures. `label_coverage.csv` and `window_exclusions.csv` trace every evaluated and excluded marker. Missing or unreliable modalities never removed an otherwise eligible rated trial or participant ID.

Zero-rating performance, identical 762 held-out trials; participant-macro MAE in 1–9 rating points, lower is better:

| Prespecified method | MAE |
| --- | ---: |
| Training median | 1.662 |
| Training mean | 1.684 |
| Nested validation-selected procedure | 1.666 |
| EEG/EDA, Ridge | 1.697 |
| EEG/EDA, absolute-error trees | 1.656 |
| ECG, Ridge | 1.692 |
| Pupil, Ridge | 1.677 |
| Relative pupil, Ridge | 1.683 |
| ECG+pupil, Ridge | 1.683 |
| ECG+pupil, absolute-error trees | 1.716 |
| Four modalities, Ridge | 1.693 |
| Four modalities, absolute-error trees | 1.681 |
| Quality flags only | 1.698 |

The **primary selected-procedure gain over the median is -0.0044 points**, descriptive 95% participant-bootstrap interval **[-0.0132, 0.0000]**, exact paired sign-flip p=1.000. Inner validation selected the median for 15 test splits and ECG+pupil trees for one. The selected signal substitution did not improve that participant's score. EEG/EDA trees' point gain over the median is only **+0.0063**, interval **[-0.0306, 0.0499]**, p=0.789; this is not a reliable baseline improvement.

The matched model-family comparison also fails to support adding ECG/pupil. Adding them to EEG/EDA trees increased MAE by **0.0255 points** (baseline-minus-method gain **-0.0255**, interval **[-0.0418, -0.0096]**, unadjusted descriptive p=0.0084). In Ridge, the corresponding gain is **+0.0044**, interval **[-0.0079, 0.0179]**, p=0.537. These secondary ablations concern these fixed representations/settings and have no multiplicity adjustment; they do not establish that the modalities contain no emotion information. `paired_ablation.csv` preserves the matched differences.

Five-rating calibration, identical **682 later video-disjoint query trials**:

| Method on the same queries | MAE |
| --- | ---: |
| Zero-rating selected procedure | 1.661 |
| Training mean | 1.675 |
| Calibration-only median prior | 1.691 |
| Calibration-only shrunk mean | 1.696 |
| Selected calibrated procedure | 1.697 |
| EEG/EDA trees with calibration | 1.695 |
| Four-modality trees with calibration | 1.716 |
| ECG+pupil trees with calibration | 1.760 |

The selected calibrated procedure's gain over the calibration-only median prior is **-0.0067**, interval **[-0.0167, 0.0000]**, p=0.500. Inner selection chose the median in 14 splits and ECG+pupil trees in two. Calibration did not improve over the zero-rating procedure on the same queries (gain **-0.0362**, interval **[-0.1184, 0.0420]**). Report the failed calibration replication rather than claiming improvement from the availability of five personal ratings.

All **41 unit tests** passed. The independent audit replayed **19,454 predictions**, verified official targets and metadata timing/video identity, identical trial coverage, all inner/final fits restricted to cohort 2, participant/video exclusions, calibration/query separation, frozen source snapshots and test feature files created after freezing. The inspected scientific figure is `out/new_modalities/cohort2_comparison.png`; ECG and pupil development diagnostic figures are retained alongside it. `verification.json`, `training_cache_verification.json`, `preflight_cache_rebuild.json`, `selections.csv`, `split_audit.json`, `inner_*.csv` and paired tables record the evidence.

The local work now covers **101 release IDs / 3,489 official-label trials across two cohorts**; these counts do not imply 101 verified distinct humans. The current cohort-2 test IDs are now observed data for future development. Sixty eligible cohort-2 IDs remain outside this selected pool, with cross-cohort human identity still unresolved. Keep median and calibration-only priors as mandatory benchmarks; neither additional modalities nor the best physiological point estimate has established a reliable improvement. Research changes remain local and uncommitted; no GPU job or external publication was performed.

## Within-person differences and personal calibration

This follow-up uses all **40 previously inspected cohort-2 IDs / 1,914 official-label trials as development data**. It does not reuse the former sixteen-ID test as new confirmation. The earlier frozen source and outputs remain unchanged. A further sixteen IDs were randomly reserved from the remaining sixty eligible cohort-2 IDs before the new model results were inspected, seed 20261111 (an arbitrary integer, not an experiment date). `pairwise_protocol.json` records the IDs, calibration budgets and decision rule. Cross-cohort human identity overlap remains unresolved.

**Hypothesis:** physiological changes between two trials from the same person may transfer better than their absolute signal levels. `pairwise_study.py` samples up to 32 unordered pairs per training ID and adds both directions. Reversing the pair reverses the target. Pairs never cross participant IDs, and all final/validation video identities are removed before fitting. The effective independent sample size remains the number of IDs, not the larger number of dependent pairs. Related context is [Pairwise Ranking Network for Affect Recognition](https://ieeexplore.ieee.org/document/9597392/); this implementation uses ordinary difference regressors and known personal rating anchors.

Six transfer models combine ECG+pupil or all four modalities with Ridge and ECG+pupil histogram trees, using raw target differences or differences normalized by each training person's rating IQR (minimum one rating point). A new person's response scale is estimated using only the first five or ten known ratings and shrunk toward the training-fold scale. Differences in rating spread can reflect stimuli and state as well as response style; the procedure does not identify a pure psychological response-style variable. Ridge uses alpha=1000; pairwise trees use absolute-error loss, 60 iterations, seven leaves, 32 bins, minimum 40 samples per leaf and L2 penalty 10.

Pair predictions are antisymmetrized: swapping two observations negates the predicted difference. A query is predicted relative to each known calibration trial, then the median anchor estimate supplies a correction. Two further Ridge models use only elapsed session time as context controls. Three personal-neighbor models use the three closest calibration anchors under a training-feature difference metric: six compact autonomic features, ECG+pupil features or all four modalities. They fit no cross-person label relationship. Equal-distance ties include all tied anchors, and insufficient shared sensor dimensions fall back to the rating prior.

The four reference priors are the population median, personal median, and personal/population median combinations with shrinkage 5 or 20. Signal/context corrections are blended at .25 or 1.0. This produces **92 configurations per calibration budget**, scored using strict leave-ID-and-video-out validation. Budgets are five and ten chronological ratings; query video identities cannot repeat a calibration video. Only training-fold statistics and the allowed calibration ratings enter prediction. Tests explicitly mutate all query targets without changing predictions, verify within-person offset invariance, and check missing-sensor and neighbor-tie behavior.

### Development results and the fresh-data gate

| Known ratings | Best rating prior MAE | Selected procedure MAE | Prior minus procedure gain | Descriptive 95% interval | IDs improved |
| --- | ---: | ---: | ---: | --- | ---: |
| 5 | 1.6966 | 1.6896 | +0.0070 | [-0.0137, 0.0294] | 23/40 |
| 10, primary | 1.6973 | 1.6945 | +0.0028 | [-0.0035, 0.0099] | 20/40 |

With five ratings, the selected method uses all-modality calibration neighbors, .25 blending and shrinkage 20. With ten ratings it uses IQR-normalized ECG+pupil Ridge differences, .25 blending and the population-median anchor. The original six-transfer-model grid is preserved in `out/pairwise_study/first_pairwise_grid/`; its five-rating gain was only 0.0021. Adding the time controls and calibration neighbors improved the selected five-rating point estimate but did not establish a reliable gain. The best time-only controls remained worse than the corresponding rating priors.

Candidate selection and evaluation share these development folds. The selected gains and participant-bootstrap intervals are therefore optimistic and are **not independent confirmation**. Five-rating and ten-rating conditions initially have different query sets (1,714 versus 1,514 trials). On their **identical 1,514 common queries**, the five-rating selected procedure scored 1.6870 and the ten-rating procedure 1.6945: five-minus-ten gain -0.0075, interval [-0.0466, 0.0293]. More calibration did not establish an improvement here. `common_query_budget.csv` preserves this matched comparison.

Five shuffle repetitions provide a diagnostic check. For the local-neighbor procedure, only the calibration anchor labels are permuted, preserving each personal median and the prior. For the learned difference regressor, training labels are shuffled within each training ID, preserving its rating distribution. One shuffled training-label run produced a ten-rating gain of **0.00295**, at least as large as the observed **0.00283**. The five-rating shuffled gains ranged from -0.0110 to +0.0015. Five repetitions are insufficient for a calibrated permutation test, and the winning models were already selected on these development folds. Their mean query Spearman correlations were weak: +0.048 with five ratings and -0.017 with ten.

Before these results, we required the primary ten-rating development procedure to beat the selected rating prior by **at least 0.01 MAE and improve at least 60% of IDs** before consuming fresh signals. It failed both thresholds. The sixteen reserved recordings were neither downloaded nor extracted, and no new test score is claimed. This preserves them for a future candidate with a stronger development case rather than repeatedly testing weak selected fluctuations.

All **47 unit tests** passed. Independent checks verified **7,360 fold scores**, replayed **6,456 selected/prior query predictions**, checked **400 shuffle-control cases**, verified official labels, participant/video exclusions, chronological calibration/query separation and source integrity, and confirmed that all sixteen fresh signal caches and BDF files remain absent. The development figure is `out/pairwise_study/development_comparison.png`. Outputs also include `development_family_summary.csv`, `shuffle_summary.csv`, `development_rank_correlations.csv` and `verification.json`.

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe pairwise_study.py
.\.venv\Scripts\python.exe report_pairwise_study.py
```

**Decision:** keep the pairwise/personal-neighbor implementations as development candidates and retain the rating priors as the benchmark. These results do not establish a stronger competition model. Source changes remain local and uncommitted; the previous independent test and the new reserved pool are preserved.

## Context, spatial EEG and pretrained features

All work in this section uses the **40 previously observed cohort-2 development IDs**. Neither reserved sixteen-ID pool has supplied new recordings, calibration ratings or test scores. `context_protocol.json` and `eegfm_protocol.json` record a second sixteen-ID reservation, disjoint from the earlier `pairwise_protocol.json` reservation. The remaining unreserved IDs are also unused. Distinct release IDs still do not prove globally distinct people across cohorts or across external pretraining datasets.

### Context availability and the stronger baseline

Pretask stimulus information is a necessary control. On the earlier **1,914-trial physiological-window benchmark**, the training-fold population median has **1.714 MAE**; a predefined default-emotion median reaches **1.507**, about 12% lower. This explains a substantial predictable component without establishing physiological decoding. Context models that additionally assume access to themes, expected labels or enrollment demographics are favorable-input diagnostics.

`DATASET.md` states that descriptive test fields, including emotion labels and demographics, are masked. `marker_context.py` instead recovers the **intended category from public `markers.csv` and the start marker**. The lookup agrees with the provided expected category on all 1,914 development trials; this equality is a provenance check, not a requirement to read a query's masked expected label during prediction. Numeric marker identity, repetition index, participant identity and video filename are not model covariates. The intended-category prior reaches **1.510 MAE**, using only training-fold category medians shrunk toward the population median with k=5. Unknown categories fall back to the population median.

### Spatial EEG representation

`spatial_features.py` extracts five-band, early/full/late covariance matrices from 32 canonical EEG channels in a 31-dimensional common-reference-free basis. Artifact checks produce missing features rather than remove labeled trials. `spatial_models.py` implements training-fold/feature-only Euclidean alignment, supervised SPoC filters, matrix-log covariance features and dynamic log-power contrasts. The alignment is offline batch adaptation; it does not demonstrate online decoding. Relevant primary references are [MNE SPoC](https://mne.tools/stable/generated/mne.decoding.SPoC.html) and [Euclidean alignment](https://arxiv.org/abs/1808.05464).

A development preflight found that the dynamic SPoC flag was not forwarded to its shared feature function. The duplicated run was archived under `out/spatial/preflight_duplicate_dynamic/`; a failing regression check was added, the flag was corrected, and the full development evaluation was rerun. The corrected models have distinct outputs. The best zero-rating spatial/body blend scores **1.505 versus 1.507** for its favorable default-context prior: gain 0.0024, descriptive 95% paired interval **[-0.0027, 0.0076]**. This is not an established benefit. `report_spatial_study.py` replays **17,140 predictions** and verifies covariance provenance and the dynamic/full distinction.

### Frozen pretrained EEG features

The public [Braindecode LaBraM checkpoint](https://huggingface.co/braindecode/labram-pretrained) is pinned at revision `0563b6c626e7b40d9a36653b763715db94d945d7`, weights SHA-256 `53b752edb366fd6395dd3cb7d63ae3e1e16aabed040aa0901d64ef32e8f444f8`. The [LaBraM paper](https://arxiv.org/html/2405.18765v1) supplies the preprocessing context. Extraction uses video-only EEG, 200 Hz, 0.1–75 Hz filtering, a 50 Hz notch and microvolts/100. All **221 checkpoint tensors** are checked exactly. The 2,000-sample input override matches ten-second trials; `use_mean_pooling=False` preserves the checkpoint's token normalization instead of introducing a new fine-tuning normalization layer. No weights are trained during extraction.

`eegfm_features.py` caches 800-dimensional features from token mean, temporal variability, late-minus-early activity and the CLS token. All 1,994 eligible development windows have been encoded locally, with label-free timing manifests and provenance stamps. The original Python environment is unchanged; PyTorch/Braindecode live in ignored `.venv-eegfm/`, pinned by `requirements-eegfm.lock.txt`. The public model card does not establish global human disjointness from HABS, so no such claim is made.

`eegfm_study.py` tests 16 frozen-embedding readouts/blends plus two reference controls, with strict leave-ID-and-video-out fitting and training-only transformations. Models include Ridge, linear/RBF support vectors, context-conditioned heads, physiological fusion and a hierarchical state/trait head. On the marker-context benchmark:

| Setting | Context baseline MAE | Best EEG candidate MAE | Gain |
| - | -: | -: | -: |
| Zero ratings, all eligible rated trials | 1.5100 | 1.5094 | 0.0006 |
| Ten calibration ratings, later video-disjoint queries | 1.4991 | 1.4980 | 0.0011 |

The gains are tiny and uncertain. `report_continued_studies.py --study fm` independently replays **1,440 fold scores / 61,704 predictions**, checks source/model/cache provenance and verifies identical coverage. Favorable default-context encoder results and their exact earlier source are preserved separately under `out/eegfm/default_context_development/`; current results are under `out/eegfm/marker_context/`.

### Category-specific personal response styles

`rating_style_study.py` learns a regularized covariance of training participants' category-specific rating residuals, then conditions that prior on the first 5, 10 or 20 known ratings. It also tests local EEG-embedding and body-feature similarity kernels. This is Gaussian conditioning with a training-estimated covariance and noise floor; see [Gaussian-process regression](https://scikit-learn.org/stable/modules/gaussian_process.html). Differences can reflect stimulus preferences and state as well as response style; they do not isolate a psychological trait.

On the original 1,914-trial feature benchmark, ten-rating category calibration reaches **1.412 MAE versus 1.477 for affine calibration**. The best added EEG and body similarity variants score **1.423 and 1.428**, respectively, and do not improve the category-only method. Across all three budgets, **3,000 fold scores and 108,550 predictions** are independently replayed under `out/rating_style/`. Query ratings and masked descriptive fields do not enter predictions.

A context-only predictor has no need for the earlier physiological-baseline or adjacent BDF marker eligibility rules. `context_personalization.py` therefore evaluates a **separate complete-video benchmark of 2,066 officially rated trials**, with timing from metadata and intended category from the public marker lookup. It includes the initial video when complete. Metadata emotion annotations, arousal scores and self-reports never supply features or targets; all targets come from the official CSV. These coverage changes mean that its errors must not be directly compared with the earlier physiological-window benchmark.

The best ten-rating category method scores **1.4103 versus 1.4533 for affine calibration**, gain **0.0429 (2.95%)**, descriptive paired interval **[0.0035, 0.0845]**. It improves only **22/40 IDs**. Because this is development selection among several settings, the interval is optimistic; the prespecified gate requires at least 0.01 MAE gain **and 60% of IDs improving**. The consistency gate fails, and no fresh test is opened. `report_context_personalization.py` independently verifies **640 fold scores / 6,664 query predictions**, official targets, timing, split membership, source integrity and predictions with every query target removed.

All **65 base-environment unit tests** pass. The three encoder preprocessing tests also pass in the isolated EEG environment, whose `pip check` reports no broken requirements. The figures under `out/eegfm/marker_context/` and `out/context_personalization/` have been inspected. Artifacts remain local and ignored; no GPU workflow or remote publication was performed.

```powershell
# Restore only if the isolated environment/checkpoint is missing.
py -3.12 -m venv .venv-eegfm
.\.venv-eegfm\Scripts\python.exe -m pip install -r requirements-eegfm.lock.txt
.\.venv\Scripts\python.exe prepare_eegfm.py

# Existing signal/timing caches are required for extraction and readout studies.
.\.venv-eegfm\Scripts\python.exe -u eegfm_features.py
.\.venv\Scripts\python.exe -u eegfm_study.py
.\.venv\Scripts\python.exe report_continued_studies.py --study fm
.\.venv\Scripts\python.exe -u rating_style_study.py
.\.venv\Scripts\python.exe report_continued_studies.py --study style
.\.venv\Scripts\python.exe context_personalization.py --stage development
.\.venv\Scripts\python.exe report_context_personalization.py
.\.venv\Scripts\python.exe -m unittest discover -p 'test_*.py'
```

**Decision:** retain the marker-derived category baseline and category-specific calibration as strong controls for subsequent multimodal work. Further development should improve consistency across IDs before spending the reserved test set. No large independent improvement has been established.

## Files written to the chosen output folder

`trial_features.csv`, `extraction_audit.csv`, `predictions.csv`, `fold_metrics.csv`, `summary.csv`, and `run_config.json`. `plot_pilot.py` adds `paired_comparisons.csv`, `pilot_performance.png` and `sensor_availability.png`. The paired differences use identical held-out participants; positive baseline-minus-gated MAE favors the gated method. Derived participant-level files stay under ignored `out/`; do not publish them without checking the dataset agreement. The raw/gated data and credentials must remain outside commits.

## What would make a defensible final project

1. Compare fusion to the strongest prespecified single-modality and dropout baselines on identical test rows; report negative results too.
2. Inspect quality failures, label/marker matches, and cases where fusion increases error. Validate quality rules against reviewed signal examples rather than treating the proxy as ground truth.
3. Freeze the method after this pilot, then evaluate on additional participants chosen independently of the observed scores. Expand within a cohort first; participant IDs across cohorts may refer to the same person and need identity reconciliation before claims of independence.
4. Check the effects of video overlap, quality selection, preprocessing provenance, rating differences and missing labels. Report participant-level paired error differences, coverage and uncertainty. The stricter split also reduces training size; a size-matched control is needed before attributing a performance gap specifically to stimulus overlap.
5. Produce a short reproducible codebase, at least two clear figures, the required 2–5 page research summary and recorded presentation after the experiment is complete. Do not turn pilot observations into a clinical or general emotion-reading claim.

## Research context

- HABS dataset guide: [DATASET.md](DATASET.md) and the supplied `docs/Dataset_Paper.pdf`. The manuscript describes the broader acquisition; the actual release/manifest determines which files we use.
- Gerster et al., 2026, [Stimulus identity rather than emotion drives EEG classification on the FACED dataset](https://www.biorxiv.org/content/10.64898/2026.06.12.731889v1). Preprint motivating stimulus-separated evaluation; it is not evidence for the outcome of this dataset.
- [Uncertainty-Aware Dual-Teacher Distillation With Latent Autoregressive Regularization for Modality-Incomplete Emotion Recognition](https://ieeexplore.ieee.org/abstract/document/11692610/), IEEE Transactions on Affective Computing, 2026. Related EEG–GSR/missing-modality work. Our simple pilot does not reproduce that architecture or claim methodological novelty.

---

## Organizer setup instructions

# HABS Neuro-AI Hackathon

**Build advanced AI models on real EEG data and contribute to the next generation of neurotechnology.**

Université Paris-Saclay · 2–30 November 2026 · [hackathon.habs.ai](https://hackathon.habs.ai/)

You write `process.py`. Run it on your own machine against data you download, or
send it to one of our H100s when you want one. **The GPU is optional** — a lot of
good work in this hackathon will never need it.

---

## 0 · Three accounts

All free, all quick. Make them before anything else.

|   |   |
| - | - |
| [**GitHub**](https://github.com/signup) | Your team's code lives here, and it is what a GPU run is authorised against. |
| [**Hugging Face**](https://huggingface.co/join) | Where you download the dataset from. |
| **Slack** | Mentors, announcements, and where your team key comes back. We email you the invitation — there is no public join link. |

## 1 · Setup, once

|   |   |
| - | - |
| **Copy this repo** | **Use this template** → *Create a new repository*. Call it anything, public or private. |
| **Join Slack** | Accept the invitation we email you. Mentors, announcements and everyone else are there. Nothing to find: if it has not arrived, ask us. |
| **DM `@HABS Bot` your repo** | Send your repo link, or `your-name/your-repo`. One message per team. Your **team key** and **results link** come back in that DM. Tell us even if you never plan to use a GPU: it is also how we know where your results belong. |
| **Paste the key** | In [`.github/workflows/submit.yml`](.github/workflows/submit.yml), replace `PASTE-YOUR-TEAM-KEY-HERE`, keeping the quotes. Only needed for GPU runs. |

> **Do not rename or move the repository afterwards.** Your key is bound to its exact
> address, so renaming it silently breaks GPU runs. If you must, tell `@HABS Bot` and
> we will issue a new key.

## 2 · The data

📖 **[DATASET.md](DATASET.md)** — 355 participants, three tasks, EEG with ECG, skin
conductance, respiration, gaze and pupil size, plus trial labels.
**Read it before you write anything.**

|   |   |
| - | - |
| [`sample/`](sample) | P001, day 1 — already here. Enough to write code against. |
| [🤗 the full dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) | Pull what you want onto your own machine: one file, one folder, or all 351 GB. |
| `/data` | The whole dataset, mounted read-only on the GPU. Nothing to download. |

Access is per person. Open the dataset page with a Hugging Face account, accept
the terms, and HABS approves your request — so ask early, not the night before.

```bash
pip install huggingface_hub && hf auth login

hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data \
    --include "CURATED/P001/*"                 # one participant
#   --include "CURATED/*/*resting-state*"      # one task, everyone
#   --include "*.csv"                          # the tables only
#   (no --include)                             # everything, 351 GB
```

This download is for working on your own machine. A GPU run needs none of it —
`/data` is already mounted there.

## 3 · Your code

[`process.py`](process.py) is the only file you have to change.

```python
def process(data_dir: Path, out_dir: Path) -> None:
```

We call it once. `data_dir` is the dataset root, read-only and identical for every
team. Everything you write into `out_dir` is kept and is yours.

Put dependencies in [`requirements.txt`](requirements.txt) — CUDA and PyTorch are
already in the image. For examples and setup instructions, see the
[starting notebooks](starting_notebooks/README.md).

## 4 · Run it on your machine

This is the normal way to work, and for many projects it is the only way you need.

```bash
pip install -r requirements.txt
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"

habs run --data ./sample --out ./out
```

Same contract, no queue. Worth doing before every submission.

## 5 · Run it on a GPU — optional

Only if your work needs one: heavy training, or the whole 351 GB at once. Everything
else belongs on your own machine, where the loop is faster anyway.

**Actions** → **HABS** → **Run workflow**. That is the submission — pushing does not
spend GPU time, so commit as often as you like. Jobs share a pool of H100s with every
other team.

|   |   |   |
| - | - | - |
| **build your image** | red here means `requirements.txt` | seconds |
| **run on a GPU** | red here means your code; the log is your own output | minutes to an hour |


## 6 · Your results

Open them with your **results link**:

- **[Azure Storage Explorer](https://azure.microsoft.com/products/storage/storage-explorer)**
  → *Connect to a resource* → *Blob container* → *SAS URL* → paste.
  `out/` holds a folder per job, `logs/` the full output.
- or `export HABS_SAS='<your link>'`, then `habs status` · `habs watch` · `habs ls` ·
  `habs logs` · `habs get`.

---

**Stuck?** Contact your mentor on Slack.

Good luck!
