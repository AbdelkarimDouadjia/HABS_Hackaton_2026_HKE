---
name: habs-validity-audit
description: Independently audits HABS multimodal physiological prediction and machine learning experiments for train-test leakage, stimulus overlap, participant alias collisions, pre-video information availability, protected cohorts, masked labels, and uncertainty. Use before accepting or publishing any model improvement.
---

# HABS validity audit

Audit independently from the implementer. Default to read-only inspection. Do not assume a successful test suite implies valid inference.

## Required gates
1. Detect role contamination: check original protected 36 C1 candidate IDs, full C1 exclusion if needed, organizer masked targets, and reused cross-cohort recorded-code aliases. Never disclose roster values.
2. Trace fit/transform history of each feature and scaling step. Check train-only fit, canonical clip/theme membership, temporal order, overlapping windows and repeated recordings.
3. For **pre-video** models, prohibit current query post-video rating, query-window physiological quality, future clip duration and any variable computed from query outcome. Conditional analyses may use these only if honestly labeled retrospective.
4. Compare baseline versus candidate on strictly identical query_id x modality x feature keys, same target standardization and model-accessible covariates. No mismatched grids or pooled incomparable metrics.
5. Verify participant-level bootstrap, crossed ID/video sensitivity, per-sensor ablation, missingness changes and leave-one-most-influential-ID-out.
6. Check post-selection bias: a score on an already inspected evaluation set is development evidence for a redesigned method, not sealed confirmation.

## Result schema
- **Pass / fail / unknown** for every gate with file:line or run receipt.
- Verified count of eligible, available, aligned, matched, and scored sessions/IDs/queries.
- Result class: software test / development / frozen internal holdout / new untouched test / official hidden score.
- Precise language an honest scientific paper can use.

Never write protected IDs, raw physiology, tokens or participant-level tables to model messages, logs, Git or external tools.
