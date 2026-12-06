# PhysioTrust | Team 30 | HABS Neuro-AI Hackathon 2026

**When does personal physiological evidence justify changing a forecast, and when is the uncertainty too large
to support a research decision?** We forecast observable physiology (EEG, ECG, EDA, respiration) from the HABS
multimodal recordings. We quantify how reliable those forecasts are, and we test whether better uncertainty
actually leads to better research decisions. We do not claim emotion decoding, clinical use or advertising
outcomes.

Team: Élodie Floret, Abdoul Sattar Hasmath, Abdelkarim Douadjia. Mentor: Domenico Guarino.

## Deliverables
| File | What it is |
|---|---|
| [`deliverables/PhysioTrust_Paper.pdf`](deliverables/PhysioTrust_Paper.pdf) | Research paper: 5 pages, 5 figures (abstract, introduction, methods, results, discussion) |
| [`deliverables/PhysioTrust_Presentation.pptx`](deliverables/PhysioTrust_Presentation.pptx) | PowerPoint presentation: 19 slides, speaker notes, and 8 hidden backup slides for questions |

## Repository map
| Path | What it holds |
|---|---|
| `physiotrust/` | The PhysioTrust engine and web application (`server.py`; pages in `studio/`; tests in `tests/`) |
| `research/arena/challenger_a/release/START_HERE.md` | **Evidence index:** every reported result, with its source file and how to verify it |
| `research/arena/challenger_a/release/CLAIMS.json` | Claim registry: 18 results, each with its receipt and an automatic check |
| `research/arena/challenger_a/nexus_decision/` | Frozen decision-value study: protocol, code, results and dossier |
| `research/arena/challenger_a/final/jury/` | Sources of the paper figures and slides, plus a single-file offline demo (`demo/index.html`) |
| `research/` (other folders) | Earlier experiments, frozen protocols and receipts, kept unchanged for provenance |
| `process.py`, `reference_model.py`, `frozen_reference.py`, `marker_context.py`, `research_data.py`, `research_protocol.json`, `requirements.txt` | HABS template entry point and its modules |
| `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`, `DISPATCH_AUTHORIZATION_AUDIT.md`, `FINAL_ASCENT_*`, `COMPETITOR_TRANSFER_LEDGER.md`, `source_manifest.json`, `EMPIRICAL_SUPREMACY_REPORT.md` | Acceptance records and ledgers that code and manifests reference by path, so they stay at the root |
| `docs/` | Dataset paper, organizer guidelines, physiology notes, earlier project reports (`docs/project_reports/`), and the original template README (`docs/HABS_TEMPLATE_README.md`) |
| `dispatch/` | Records of the organizer-mounted runs |
| `starting_notebooks/`, `DATASET.md`, `sample/` | Organizer starter material (`sample/` holds the organizers' example recording) |

## How to run it
Python 3.12, from the repository root:
```bash
pip install -r requirements.txt
```

**1. Live demo, PhysioTrust Nexus (synthetic data, no HABS data needed)**
```bash
python -m physiotrust.server --port 8770
```
Wait about a minute while the engine fits, then open **http://127.0.0.1:8770/nexus**. The header should read
"Synthetic engine connected".
- **Try the lab:** run *Personal calibration* at budget 5. Then choose *Missing calibration measurement* and remove
  EDA: the forecast falls back to its prior.
- **Learn why uncertainty matters:** widen the interval until it crosses the band. A narrower interval that still
  crosses the line means "Indeterminate · review".
- **Ask the evidence gateway:** *Five calibration clips* returns `EXPLORATORY`. *Request with an eye-tracking
  field* is refused before any forecast is made.

Every forecast in the demo comes from a synthetic person; it is not a measured accuracy on HABS data. With no
install at all, open `research/arena/challenger_a/final/jury/demo/index.html` in a browser.

**2. Tests**
```bash
python -B -m unittest physiotrust.tests.test_modes                           # demo and API routes (5 tests)
python -B -m unittest discover -s physiotrust/tests -t .                     # full engine suite (441 tests, about 2.5 h)
cd research/arena/challenger_a/final/jury/demo && python -B -m unittest test_demo   # offline demo (24 tests)
```

**3. Verify the reported results** (needs PyMuPDF; reads the git history of this clone):
```bash
python -B research/arena/challenger_a/release/verify_release.py               # prints RELEASE OK
```

**4. HABS template pipeline** (see [`docs/HABS_TEMPLATE_README.md`](docs/HABS_TEMPLATE_README.md)):
```bash
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"
habs run --data ./sample --out ./out
```

## Main findings
- **Personal calibration helps forecasts, with limits.** Five calibration clips lower the error; a single clip is
  inconclusive.
- **Reliability is not one number.** Nominal 90% intervals reached 91.19% coverage per target but only 52.32% when
  all ten targets of a query had to be right together.
- **Session assurance has a price.** 90.83% of 109 sessions met an 80% joint-coverage criterion, with intervals
  2.32 times wider.
- **Narrower is not more useful.** In a frozen decision study run once (100 participants), personal intervals were
  33% narrower, but review fell by only 2.6 points [0.6, 4.6], short of the pre-registered 20% gate.
  - At a matched action rate, one global width made fewer errors (16.5% vs 18.7%).
  - We report this as a negative result (`no_decision_gain`); no review or measurement saving is claimed.

AI assistance and its limits are declared in
[`research/arena/challenger_a/final/jury/AI_PROVENANCE.md`](research/arena/challenger_a/final/jury/AI_PROVENANCE.md).

## Versions
- **This branch (`main`):** the final release.
- **Tags:**
  - `archive/main-stable-da196cc`: the earlier stable `main`;
  - `archive/main-e25b-dispatch-8963e62`: a temporary dispatch state, never run.
- **Other branches:** research branches kept unchanged as history.
