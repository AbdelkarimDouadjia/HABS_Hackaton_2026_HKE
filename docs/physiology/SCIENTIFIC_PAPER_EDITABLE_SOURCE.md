# Selective calibration of multimodal physiological profiles during emotional-video viewing

Team 30 · HABS Neuro-AI Hackathon 2026 · Multimodal AI
Team members in kickoff roster order: Élodie Floret, Abdoul Sattar Hasmath, Abdelkarim Douadjia
Hackathon mentor: Domenico Guarino

## Abstract

We asked when early EEG and peripheral measurements improve prediction of later physiological summaries during emotional-video viewing. In a frozen C1 comparison on separately reserved recorded IDs, adaptive per-modality correction reduced overall normalized mean absolute error (MAE) from 1.243343 to 1.210564 relative to full personalization, a 2.64% reduction across 1,088 matched later trials from 31 IDs. The paired gain was +0.0328 (95% recorded-ID interval [0.0081, 0.0672]). The estimate conditions on observed post-video ratings and query-window recording quality. Development studies showed level gains through 15 chronological support clips and errors from applying full correction to within-video changes. Across two pre-video development protocols, early measurements improved prediction chiefly for levels. C1/C2 donor controls provide supporting evidence of recorded-ID-linked information. In exploratory C3, Day 1 support improved Day 3 prediction over common, while the primary matched-donor interval spanned zero. These findings motivate selective calibration and leave biological specificity, recording effects and improvement in self-reported emotion unresolved.

## Research question

Can measurements from early trials improve predictions of an individual's later measured physiology, and when should the correction be reduced? The prediction target is a vector of physiological summaries drawn from later windows. We examine two questions: how much a measured early profile helps, and whether its information survives a change in recording session or a swap to an incorrect recorded ID. A separate rating experiment [A2] asks whether physiological inputs improve self-reported arousal or valence prediction over a stimulus model.

## Dataset and experimental design

HABS [1] provides synchronized EEG and peripheral measurements during video viewing. We use authorized subsets and the organizer's recorded identifiers. C4 and C1 development data informed the initial profiles and calibration checks. A frozen reserve of 36 C1 Day 2 recordings yielded 1,911 eligible windows, 1,335 jointly observed rows and 1,088 matched later queries from 31 IDs. No reserve ID entered the audited original development training or tuning. This confirmation is separate from the public release's 29 masked cases.

The longitudinal comparisons use C1 PerfumFemme2025, C2 protocolimage and C3 protocolaudio. The C3 acquisition verified 39 recordings and retained 1,228 event-aligned windows. All C3 predictiveness studies were predefined on a previously exposed roster. Day numbers identify organizer recording labels. Actual elapsed time and equivalence of instrumentation are unknown. [A1, A3]

## Physiological features

The confirmation combines 12 derived measurements spanning EEG, ECG, electrodermal activity (EDA), respiratory effort and pupil diameter. The feature blocks include relative EEG power and alpha change, heart-rate change and RR variability, conductance changes, respiration log amplitude and ratio, and pupil changes. The change endpoint uses its defined within-video subset. Five recording-quality proxies form a distinct outcome check. The later inclusive C2 and primary C3 analyses use the same four level definitions, three EEG relative powers and respiration log amplitude. The original C1/C2 near-donor and literal transfer analyses use the separate five-level endpoint. [A1, A3]

## Prediction methodology

A training-only common reference estimates expected responses using supported video/context and recorded covariates. The primary confirmation conditions on ratings reported after the video and quality summaries computed from the query’s own physiological window, together with duration, exposure, order and category. As assessed, the method is quality-aware conditional prediction. A prospective forecast made before acquisition would lack these query inputs. The later cross-day C2/C3 models do not require numeric ratings as predictors. A full correction averages signed early physiological residuals, with finite-support shrinkage equivalent to multiplying its mean by n/(n+5). The first ten distinct chronological support trials are selected before completeness filtering and are never refilled from later queries. Unsupported inputs use the common prediction under the frozen policy. The adaptive arm scales the full correction independently in each modality. The weights were learned from development-only held-ID folds and frozen at EEG 1.000, ECG 1.000, EDA 0.291, respiration 1.000 and pupil 0.036. The reference, full and adaptive arms share the same confirmation query keys. [A1, A3]

## Evaluation protocol

Confirmation computes absolute errors in training-defined units, aggregates within modality and weights modalities and recorded IDs equally using the archived within-video aggregation. Paired 95% intervals use 10,000 recorded-ID bootstrap draws with frozen fits. The C1/C2/C3 linkage studies use their own paired metrics and scales. Wrong-ID assignments stay within eligible original held blocks and match observed support conditions. C2/C3 also block held canonical video groups. The older C1 donor study holds recording IDs and separates source and query clips, and can reuse the cohort-wide library in fitting. Crossed participant/video sensitivities address recurrent clips. Same-video analyses compare signed differences and account for reused dyad endpoints and videos. Absolute errors across studies are scale-specific. [A3]

## Reserved C1 confirmation

Common, full and adaptive overall MAEs were 1.261710, 1.243343 and 1.210564. Adaptive correction lowered error versus full on 20 IDs, raised it on eight and tied three. Leaving out the largest positive effect gave a descriptive mean gain of +0.01889. The reduction over full came from shrinkage in EDA and pupil, as the other weights were one. Within-video change improvement over common was +0.0060 [−0.0216, 0.0336]. The overall and change full-versus-adaptive differences coincide algebraically because both endpoints use the same changed EDA and pupil contributions. Both contrasts reflect the same changed terms and are reported as one piece of evidence. [A1]

## Cross-cohort and cross-day supporting findings

The C1 fixed-query calibration curve reduced level MAE from 0.79331 with no support to 0.61752 with five early clips and 0.54060 with fifteen, over 1,337 queries and 44 IDs. Five-clip change MAE rose from 0.63786 to 0.65947. A conservative fixed level rule kept the level correction and tied common on change forecasts by construction. [A2]

Two development analyses excluded later ratings, quality and actual query duration from the predictors. The pre-video reference uses the assigned clip and context known before onset under a known playlist. For held C1 development IDs, full calibration over five assigned early slots improved normalized composite MAE from 0.582668 to 0.530684 on 298 later queries from eight IDs, a paired gain of 0.051984 (95% crossed recorded-ID and clip interval 0.025055–0.080069). Seven IDs had at least one complete support observation. This previously inspected population is small.

In a separate C2 development transfer, the frozen C1 pre-video reference and C1 scoring scales gave 0.660091 MAE. Earlier observed C2 support with full correction lowered it to 0.604786 over 839 queries and 24 IDs (gain 0.055305, crossed interval 0.038569–0.075868). There were 87 complete early trials across 22 IDs. Levels drove the gains in both analyses. Additional frozen weighting improved neither contrast reliably. Only 19 of 839 C2 queries (2.26%) involved clips absent from the C1 fit. Cross-cohort person aliases remain unresolved. The two absolute error scales are protocol-specific. [A2]

The near-donor comparison favored correct linkage for the original five levels in C1 (+0.02849 [0.00922, 0.04750], 23 IDs) and in exposed C2 (+0.03690 [0.02002, 0.05353], 22 IDs). The inclusive C2 four-level result remained positive (+0.06158 [0.04315, 0.07989], 32 IDs). The literal C1 pipeline transported frozen preprocessing, scales and coefficients to C2. With permitted early C2 support, it improved on its frozen common model from 0.80698 to 0.77226 on 729 matched queries. C2 scoring scales were used for matched error comparisons. The transfer kept C1 preprocessing and model coefficients frozen and used observed early C2 physiology for calibration. [A3]

On 293 later C3 queries from 12 IDs, common, correct Day 1 and near-wrong Day 1 MAE were 0.97284, 0.84481 and 0.93214. The primary wrong-minus-correct gain was +0.08733 [−0.03570, 0.21214]. Removing the two largest positive contributors reduced it to +0.01157. A prespecified learned control favored correct training linkage over shuffles by +0.03239 [0.01744, 0.04873]. Its 0.92231 MAE exceeded the direct profile's 0.84481. Day 3 support recency and the blend versus Day 1 remain uncertain. These are exploratory estimates. [A3]

## Negative controls and discussion

Recording-quality proxies themselves were predictable (common minus adaptive +0.1955, paired 95% interval 0.1246–0.2868, separately normalized), supporting acquisition continuity as a viable explanation. Held clips, donor swaps and shuffled training links constrain the signal without eliminating effects from equipment, electrode placement, respiratory scaling, different stimulus sets or tonic physiology. Signed relaxed same-video level comparisons improved in C1 and C2, but the strict sets comprise only six C1 pairs and zero C2 pairs. Similar ratings and the same clip leave subjective experience and device conditions unresolved.

C1 and C4 crossed ID/video tests did not establish that adding physiology improves self-reported arousal or valence over stimulus baselines. Liu et al. [3] study cross-session EEG identification as a separate target. We estimate later measured feature values for already specified recorded IDs under observed context. This study identifies where selective calibration improved that forecast, and how easily a broader interpretation could fail. [A1-A3]

## Conclusions

Frozen modality shrinkage modestly improved the measured physiological composite on a separate C1 research reserve. Chronological budgets and change controls indicate when personalization has value and when conservative fallback is preferable. Across-day results support further investigation of recorded-ID-linked information under the evaluated protocols. The C3 primary specificity comparison remains inconclusive. A controlled acquisition design and a separately reserved stimulus/ID split would be needed to attribute the signal or evaluate affect-specific gains.

## Reproducibility

The release runner checks the archive and role-file digests, verifies held-ID exclusion, rebuilds the common Ridge nuisance fit using the frozen development recipe, and applies archived weights without tuning on the reserve. Replaying archived prediction errors and independently rebuilding predictions from verified feature inputs both recover the headline. The largest difference across 39,168 archived feature-level error values was 7.11e-15, within the 1e-10 comparison tolerance. Aggregate estimates and interval endpoints use 1e-12 tolerance. The original extraction from recordings was outside this rehearsal. The headline CLI implements the reserved C1 comparison. The C1 and C2 pre-video development estimates are documented separately. The organizer template [2] defines the runtime interface. Team 30's entrypoint runs the historical arousal development reference. Restricted inputs remain governed by HABS data-use conditions.

## References

1. HABS (Human Augmented Brain Systems). (2026 release). Multimodal EEG, physiology and eye-tracking during emotional video viewing [Dataset]. Hugging Face. [Dataset card](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion).
2. HABS. (2026). HABS Neuro-AI Hackathon [Project template]. GitHub, revision c1fef43. [Pinned documentation](https://raw.githubusercontent.com/HABS-BRAIN/habs-hackathon-template/c1fef43c2073c90a3eb84d23d8d12936b13e293e/README.md).
3. Liu, H., Jin, X., Liu, D., Kong, W., Tang, J., and Peng, Y. (2024). Affective EEG-based cross-session person identification using hierarchical graph embedding. Cognitive Neurodynamics, 18(5), 2897-2908. [doi:10.1007/s11571-024-10132-x](https://doi.org/10.1007/s11571-024-10132-x).

## Reproduction appendix

From the repository checkout, install the pinned physiology requirements and run the synthetic smoke test first. The statistics command re-aggregates archived prediction errors. The predictions command uses verified saved features, trial metadata and authorized development ratings. The input audit lists the timing and provenance of each predictor. The CLI guide provides exact invocation, expected coverage, input digests and numerical tolerances. Both real-data commands emit aggregate JSON only.

1. python -m pip install -r research/physiology/requirements.txt
2. python -B -m research.physiology smoke
3. python -B -m research.physiology reproduce --mode statistics --archive ARCHIVE --out statistics.json
4. python -B -m research.physiology reproduce --mode predictions --archive ARCHIVE --development DEVELOPMENT --labels LABELS --out result.json
5. python -B -m research.physiology figures --result result.json --output-dir figures

## Internal experimental archives

HABS Team 30 (2026). [A1] Frozen C1 method, confirmation results and exact reproduction. [A2] Calibration budgets, pre-video development and rating comparisons. [A3] C1-C3 donor controls and frozen cross-day transport. Team research records. Access follows the HABS data-use conditions.

## Figure 1 · Reserved C1 confirmation

Mean absolute error in development-normalized units across the twelve-feature composite, weighting modalities and recorded IDs equally. The three arms share 1,088 later queries and 31 reserved IDs. Error bars in the gain panel are paired 95% recorded-ID intervals. The 2.64% reduction uses full personalization as its denominator.

## Figure 2 · Calibration budget by outcome

C1 development, 44 recorded IDs and 1,337 matched later queries across early support budgets. The level and within-video change panels use their own axes. Under this protocol, level error decreased through all evaluated budgets. Within-video change error did not follow the same pattern. The data do not determine an optimal budget.

## Figure 3 · Across-day recorded-ID linkage

Each line is a separate study-specific near-wrong minus correct contrast, with 95% paired recorded-ID intervals. C1 and complete-case C2 use five levels. Inclusive C2 and exploratory C3 use four. Positive gain favors linkage to the correct recorded ID. The C3 interval includes zero. The estimates are displayed side by side without pooling.
