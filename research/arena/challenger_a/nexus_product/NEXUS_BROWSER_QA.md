# PhysioTrust Nexus: browser QA receipt (2026-12-06)

Route `http://localhost:8770/nexus`, served by `physiotrust/server.py` from the research worktree; the Studio at `/`
remains the fallback (HTTP 200). Engine instance: synthetic demonstration cohort (`fitted_on: synthetic cohort`),
fit 245.5 s. Browser: Claude desktop Browser pane (Chromium). Tests driven by in-page scripts that set the lab state,
call the page's own `run()`/`gateway()`, capture the response the UI received and re-request it directly.

**Load caveat:** the NEXUS decision study (4 worker processes) was running on the same CPU during these tests, so all
latencies below are contended upper bounds, not clean cold/warm benchmarks.

## Lab scenarios (UI response vs direct `/api/mode` replay, timing fields excluded)
| Scenario | Request | HTTP | UI time (ms) | Parity |
|---|---|---|---|---|
| Personal, budget 0 | rest_aware_prior | 200 | 3,182 | identical |
| Personal, budget 1 | personal_calibration 1 | 200 | 7,881 | identical |
| Personal, budget 3 | personal_calibration 3 | 200 | 7,457 | identical |
| Personal, budget 5 | personal_calibration 5 | 200 | 6,942 | identical |
| Personal, budget 10 | personal_calibration 10 | 200 | 9,411 | identical |
| Missing EEG / ECG / EDA / Respiration (budget 5) | missing_measurement (+ zero-slot comparator) | 200 | 6,427–12,196 | identical |
| Unsupported pre-onset | sequential_preonset | 422 MODE_NOT_SUPPORTED | 102 | identical |

Missing EDA (rendered): both EDA targets show support 0, source `population_only`, forecast equal to the zero-slot
prior; other modalities keep `calibration_support`; widths remain on the frozen rule and a notice states the point
fallback does not establish missing-sensor intervals. For the missing scenarios, the last captured request (the zero-slot comparator) was the one replayed.

## Malformed and unsupported requests (direct)
Bad JSON 400 INVALID_JSON; budget "5" / true / 7 422 UNSUPPORTED_BUDGET; unknown mode 422 MODE_UNKNOWN; modality
"Pupil" 422 UNKNOWN_MODALITY; array body 422 INVALID_MODE_REQUEST; empty `/api/decide` 422 with a structured
decision body; unknown route 404; `/favicon.svg` image/svg+xml.

## Gateway story (`/api/decide` through the UI)
b5 → EXPLORATORY (HTTP 200; reasons: synthetic instance; acquisition stability assumed). b0 → EXPLORATORY (adds: no
personal reliability flag without calibration clips). Eye-tracking field → refusal card, EYE_DATA_REJECTED, HTTP 422.
Two requests fired back to back: the later one is displayed (sequence guard).

## Failure handling (fetch replaced in-page)
Network failure, timeout (TimeoutError) and an unstructured HTTP 500: the lab and gateway show an error notice and
state that no forecast or verdict was substituted. Offline (file://) mode stays labelled "Offline design preview".
A real server stop was not exercised, to avoid a 4-minute refit during the study.

## Export
Engine export `physiotrust_synthetic_engine_response.json` (15 keys incl. information_used,
applicability_limitations, relevant_evidence, global_limits, not_claimed). Scan of the serialised exports: no UUIDs,
no participant-like IDs, no URLs, no token-like strings.

## Responsive, keyboard, motion
375×812: no horizontal overflow on Overview, Lab or Evidence. Text under 11 px after fixes: only the logo wordmark.
Keyboard: Tab reaches nav, scenarios, budgets and sensors in order; focus ring 3 px solid #6854DA. The active nav
item has `aria-current="page"`. Moving focus to the page heading after navigation is implemented but was not
observed: the Enter-key step of the browser test timed out. `prefers-reduced-motion` CSS present
(animations ~0, transitions off, waveform static); not visually tested under an emulated reduced-motion setting.

## Screenshots
`screenshots/01`–`08` (desktop overview, lab with missing EDA, refusal, gateway, evidence; mobile overview and lab;
keyboard focus). Screenshots 01 and 05 predate the audit's caveat wording (exposure, date, CPU and population labels), which was applied afterwards and checked to load without errors. No demo video was recorded; the sequence 01→05 is the intended demo order.
