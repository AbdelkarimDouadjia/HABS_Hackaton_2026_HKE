# HABS Team 30 — condensed local agent context (historical through 21 Nov 2026)

This document is only an index. Confirm current SHA, source code, exact releases, datasets, test receipts and organizer messages. Do not publish it automatically.

- Project: Multimodal AI HABS Paris-Saclay, session-aware EEG/ECG/EDA/respiration/pupil calibration.
- Frozen internally reserved C1: 31 recorded IDs and 1,088 matched later queries; normalized conditional MAE common 1.261710, full 1.243343, adaptive 1.210564; adaptive/full relative gain +2.64%, not an emotion score and not external-cohort validation.
- One successful non-C1 HABS run reported 21 Nov, workflow 44903272872, source SHA 16fae1f91e304384abbf074bcc03c13b914889c0; 322 aligned sessions / 14,600 trials / 203 recorded IDs extracted, but conditional comparison 29 IDs / 957 matched queries; full 0.672185 vs adaptive 0.659258 (+1.92%). CUDA/H100 acceleration not verified; science ran CPU.
- Pre-video level coordinates improved under early calibration but change coordinates worsened under historical cloud protocol. This suggests an A/B candidate **not** a proven new result. Emotion-rating fusion did not establish incremental arousal/valence benefit.
- Next clean R&D: dev-only endpoint gating, robust residual shrinkage, early-support reliability, independent time/stimulus/leakage audit. Preserve historical reserve and do not select on inspected cloud data.
- Highest remaining practical delivery blockers: organizer-upload instructions, team/author approval, human narration, final receipt and QA. Historical reported deadline: Nov 30, 22:00 Europe/Paris.
- Main code root according to historical handoff: F:/Hackathon_Habs/HABS_Hackaton_2026_HKE. Other F:/HABS_* dirs contain distinct historical research archives. Protected C: backup must not be touched. The current agent must discover paths rather than assume their contents.

See custom `habs-senior-research` skill references for experiment protocol, caveats and approval matrix.
