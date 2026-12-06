# Nexus experiment-designer API — contract `nexus_designer/1`

Module: `physiotrust/nexus_designer_api.py` (outside the E25-B code manifest; `experiment_designer_api.py` is unchanged, SHA-256 `840a3641…75f9`).
Server routes (existing Studio server, `physiotrust/server.py`, binds 127.0.0.1):

| Route | Purpose |
|---|---|
| `GET /api/designer/schema` | States with plain-language text, request kinds, allowed fields, modalities, omega rule, evidence rule |
| `GET /api/designer/demo` | Ten machine-readable example decisions (none measured) |
| `POST /api/designer` | One decision. HTTP 200 unless `status == "refused"` (HTTP 422) |

Studio: section "Study designer" in `physiotrust/studio/index.html` (same nav as the other Studio pages).
Machine-readable snapshots: `nexus_designer_schema.json`, `nexus_designer_demo.json` (this folder).

## Request (JSON object; unknown fields are refused)
`contract` (optional, must be `nexus_designer/1`), `request_kind` ∈ {`historical_benchmark`, `design_feasibility`, `sensor_check`, `assurance_claim`, `acquisition_plan`, `acquisition_claim`}, `target_assurance` ∈ (0,1), `within_session_coverage` ∈ (0,1), `budget_W` ≥ 0, `caps_b` (10 finite ≥ 0, needs `budget_W`), `omega` (10 finite ≥ 0, sum 1 ± 1e-9), `m_eff` int ≥ 0, `feasible_bags_F_cal` int ≤ `m_eff`, `personal_support_k` int ≥ 0, `requested_modalities` / `available_modalities` ⊆ {EEG, ECG, EDA, Respiration} without duplicates, `valid_measurement_scales` bool, `missing_policy` ∈ {`observed_subset_explicit`, `strict_complete_required`}, `evidence_id` string, `requires_unconditional_per_person_guarantee` bool.

## Response
`contract`, `state`, `status` (`accepted` | `gated` | `refused` | `advisory_unproven`), `plain_language`, `measured` (bool), `unconditional_per_person_guarantee` (always false), `pac_certified` (always false in this release), `reasons[]`, `warnings[]`, `details{}`, `evidence` (binding or null).

## States
| State | Reached when | Measured? |
|---|---|---|
| HISTORICAL_ASSURANCE | `historical_benchmark`: frozen mounted E19 aggregates (run 47458157945) | yes (historical) |
| HYPOTHETICAL_DESIGN_FEASIBILITY | valid design arithmetic; F_cal bound returned only as `diagnostic_calibration_plugin_bound` | no |
| SENSOR_AVAILABILITY_GATED | `sensor_check`, a requested modality missing, or invalid scales (refused under strict policy) | no |
| INSUFFICIENT_CALIBRATION | k_rank > m_eff (returns `min_m_eff_for_target`) or F_cal = 0 | no |
| UNSUPPORTED_REQUEST | malformed request, unknown field/modality, non-normalized omega, caps over budget, unconditional per-person request, unregistered or unverified evidence, any `acquisition_claim` | no |
| MEASURED_ASSURANCE_IMPROVEMENT | `assurance_claim` + `evidence_id` registered on the server AND re-scored by `score_e25b/3` as organizer-mount `PROMOTE_TO_CHAMPION` with verified provenance and SHA256SUMS | yes |
| ACQUISITION_RECOMMENDATION_UNPROVEN | `acquisition_plan` | no |
| VERIFIED_ACQUISITION_IMPROVEMENT | unreachable: no acquisition / decision-burden evaluation scorer is registered | — |

## Evidence rule
Receipts never travel in requests. The server owner starts the Studio with `--evidence-registry <file>`; the registry maps ids to receipt, provenance and SHA256SUMS paths under one root. The server hashes the receipt once, re-scores it, checks it did not change during scoring, and returns the binding (receipt SHA-256, protocol SHA, code manifest SHA, scorer revision, selected arm). An interval-width promotion is reported as assurance efficiency only.

## Frontend copy rules
Show the state name, its icon letter and `plain_language`; show "not a measured result" whenever `measured` is false; never render `diagnostic_calibration_plugin_bound` as a guarantee; never show VERIFIED_ACQUISITION_IMPROVEMENT as available.
