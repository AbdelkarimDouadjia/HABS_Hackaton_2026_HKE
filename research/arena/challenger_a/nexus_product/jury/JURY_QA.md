# Nexus Jury mode: acceptance receipt (2026-12-06)

Route `/jury` (six guided scenes), served by `physiotrust/server.py` next to `/nexus` (flagship) and `/` (original
Studio, kept as the fallback). Engine instance: synthetic demonstration cohort, engine code sha256 `2248c71d…`.
Machine-readable results: `JURY_QA_RESULTS.json` (34/34 checks passed). Script: `../jury_qa.py` (Playwright +
Chromium, headless). Load caveat: the run shared the CPU with other jobs, so latencies are upper bounds.

## Scenes
1. **Experiment:** four modalities and ten targets (waveforms labelled illustrative); the clip order of the synthetic
   session is read from `/api/demo`.
2. **Personal calibration:** real engine outputs at budgets 0 (rest-aware prior), 1, 3, 5 (`/api/modes`
   demonstration) and 10 (`/api/mode`), next to the measured 17.31% with its population caveat.
3. **Missing sensor:** `/api/mode missing_measurement` for EEG, ECG, EDA and respiration; affected targets show
   support 0 and return to the budget-0 prior; the interval limit is stated.
4. **Individual vs joint uncertainty:** ten 80/90% intervals from `/api/predict`; E16 marginal 91.19% vs joint 52.32%
   read from `/api/evidence`; E19 explained as a session-adequacy rate, a different event.
   A "Four different questions" panel (recorded receipts) separates marginal coverage (91.19%), joint coverage
   (52.32%), interval width (NEXUS 33% narrower) and decision usefulness (22.7% vs 20.1% supported; review 2.6 points
   lower, short of the 20% gate; at 30% action NEXUS erred more, 18.7% vs 16.5%).
5. **Decision:** `/api/decide` (budget 5 and 0 → INDETERMINATE/EXPLORATORY on a synthetic instance; eye field →
   REFUSED 422) and `/api/mode sequential_preonset` (REFUSED 422). Engine errors get a separate ENGINE ERROR state.
   A dashed, labelled **illustrative sandbox** applies the frozen study's direction rule by hand to the scene-4 forecast. It states that the rule is not a validated product feature (no_decision_gain).
6. **Evidence:** live registry checks (17.31%, E16), recorded receipts (E19, C1 boundary), negatives, the decision
   study result (`no_decision_gain`), and the startup commands.

## Checks (all observed in the browser)
| Area | Result |
|---|---|
| API parity: response the page received vs direct replay, timing excluded | 11/11 identical: `/api/modes`; `/api/mode` b10, missing EEG, ECG, respiration and EDA; `/api/predict` b5; `/api/decide` b5, b0, eye (422); pre-onset mode (422) |
| UI shows engine values | Scene 4: 10/10 row labels contain the engine's own predictions; E16 meters equal the registry |
| Gateway outcomes | b5, b0 → INDETERMINATE · exploratory; eye → REFUSED (EYE_DATA_REJECTED); pre-onset → REFUSED (MODE_NOT_SUPPORTED) |
| Backend error ≠ refusal | Injected HTTP 500 on `/api/predict` → "The engine request failed… No forecast or verdict has been substituted", no rows drawn; unknown verdict string → ENGINE ERROR; aborted connection → "not a scientific refusal" |
| Hostile server strings | Verdict `<img onerror>` and reason `<b id=inj>` rendered as text; no element created, no script ran (the page uses no `innerHTML`; the unit test enforces this) |
| Server unavailable | `/api/health` refused → "The live engine did not answer" card; nothing is presented as live |
| Offline presentation | Opt-in "Present recorded evidence" and `file://` both open in recorded mode, labelled "Recorded evidence · captured … · not live inference" in the header and "Recorded response · not live" on every view; scenes 3, 4, 5 and 6 render from the recording |
| Keyboard | ←/→, 1–6, R (reset), M (motion), T (tour); focus moves to the scene heading; scene keys are ignored while the slider has focus; Tab reaches controls with a 3 px solid focus ring |
| Reduced motion | `prefers-reduced-motion: reduce` → scene animation 0.01 ms, waveforms static; the M toggle does the same and is remembered per browser |
| Mobile 390 × 844 | No horizontal overflow on scenes 1, 2, 5 and 6; header not sticky on phones |
| Script errors | None during the desktop run |
| Data exposure | The recording holds synthetic engine responses and aggregate registry entries only; no participant identifiers (unit test) |

## Demonstration sequence (90–120 s, reproducible)
Press **T** (or the Tour button) on `/jury`; the timings are in `TOUR` in `jury.html`. Recorded run: 104 s,
`video/nexus_jury_tour.webm` (1440 × 900, 9.5 MB, sha256 `3ae7e338…`, re-recorded 6 Dec 21:21 from the final page).

| t (s) | Action |
|---|---|
| 0 | Scene 1: modalities, clip order |
| 14 / 19 / 23 | Scene 2: prior → 1 clip → 5 clips |
| 29 / 33 | Scene 3: EDA switched off, fallback shown |
| 45 | Scene 4: ten intervals, marginal vs joint |
| 60 / 64 / 72 / 79 | Scene 5: budget-5 request (indeterminate) → eye field (refused) → sandbox margin 0.25 |
| 84–102 | Scene 6: evidence board, decision-study result |

To regenerate: `python research/arena/challenger_a/nexus_product/jury_qa.py http://127.0.0.1:8780 --video`.

## Run on another computer
```
git clone <Team 30 repository> HABS_Hackaton_2026_HKE
cd HABS_Hackaton_2026_HKE
git checkout research/arena-claude-20261205
python -m venv .venv            # Python 3.12
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m physiotrust.server --port 8770
```
Open `http://127.0.0.1:8770/jury` (Nexus: `/nexus`, original Studio: `/`). The engine fits on synthetic data at
startup (about 2–4 minutes on a laptop CPU). Without a server, open `physiotrust/studio/jury.html` directly: it runs
in labelled recorded mode. To refresh the recording: `python physiotrust/tools/record_jury.py http://127.0.0.1:8770`.
Tests: `python -m unittest physiotrust.tests.test_modes` (5 tests, including the `/jury` route, labels and sanitisation).

## Independent audit (read-only, after the first acceptance run)
A separate read-only review checked every claim on the page against repository sources. All numbers matched. Fixed
afterwards: a control byte in the startup command; the budget-0 gateway reason (`reliability_flag_not_supported_at_budget_0`)
now shows plain text; the negative-result and decision-study cards are tagged as recorded receipts; the study text
states the achieved 3.3% relative reduction and the held-out risk drift (11.6% vs 12.0%, above the 10% target);
"errors move together" is marked untested; the sandbox describes the study's multiplier × per-target scale; the 5.3%
card names its comparator; E19's 2.32x width names its reference; "pre-registered" was removed from the
guided-acquisition line. Acceptance was rerun after the fixes: 33/33 (the video check was not repeated; the video
predates these wording fixes).

## Not verified
- Screen-reader output was not listened to (ARIA roles and live regions were checked in code only).
- Colour contrast was not machine-measured for the new page; the palette reuses the Nexus tokens checked earlier.
- Latency on an uncontended machine was not benchmarked.

## Final acceptance (6 Dec, 21:2x, after the four-questions panel and sandbox wording)
- Browser acceptance rerun: 34/34 passed, including the re-recorded tour video (`JURY_QA_RESULTS.json`).
- New panel checked visually at 1440 px and 390 px; there is no horizontal overflow at either width.
- Unit tests: `physiotrust.tests.test_modes` and `final/jury/demo/test_demo`, 29 tests OK. Earlier today:
  `release/test_verify_release` and `physiotrust/tests/test_hardening_and_gateway` exited 0 with no failures.
- `release/scan_identifiers.py`: no identifier or credential pattern. No token, SAS or key pattern appears in the
  diff since `a5a843e`.
