<p align="center">
  <img src="assets/banner.svg" alt="PhysioTrust: forecast physiological responses from early calibration, and know when the evidence is too weak to act on" width="100%">
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="HABS Neuro-AI Hackathon 2026" src="https://img.shields.io/badge/HABS%20Neuro--AI%20Hackathon-2026-6854DA">
  <img alt="Team 30" src="https://img.shields.io/badge/team-30-2868B4">
  <img alt="The demo runs on synthetic data" src="https://img.shields.io/badge/demo-synthetic%20data-007F83">
</p>

<p align="center">
  <a href="deliverables/PhysioTrust_Paper.pdf"><b>Paper (PDF)</b></a> &nbsp;|&nbsp;
  <a href="deliverables/PhysioTrust_Presentation.pptx"><b>Presentation (PPTX)</b></a> &nbsp;|&nbsp;
  <a href="deliverables/PhysioTrust_Video.mp4"><b>Video</b></a> &nbsp;|&nbsp;
  <a href="#2-live-demo"><b>Live demo</b></a> &nbsp;|&nbsp;
  <a href="research/arena/challenger_a/release/START_HERE.md"><b>Evidence index</b></a>
</p>

# PhysioTrust

**PhysioTrust** forecasts how a person's physiology (EEG, ECG, skin conductance and respiration) responds to a
video, using a few calibration clips recorded earlier in the same session. It also measures how far each forecast
can be trusted, and tests whether better uncertainty really leads to better research decisions.

The question behind the project:

> When does personal physiological evidence justify changing a forecast, and when is the uncertainty too large to
> support a research decision?

We forecast observable physiology only. PhysioTrust does not decode emotions and makes no clinical or advertising
claim.

## Table of contents

1. [Deliverables](#1-deliverables)
2. [Live demo](#2-live-demo)
3. [Installation](#3-installation)
4. [Usage](#4-usage)
5. [Main findings](#5-main-findings)
6. [Project structure](#6-project-structure)
7. [Data and privacy](#7-data-and-privacy)
8. [Versions and branches](#8-versions-and-branches)
9. [Team](#9-team)

## 1. Deliverables

| File | What it is |
|---|---|
| [`deliverables/PhysioTrust_Paper.pdf`](deliverables/PhysioTrust_Paper.pdf) | Research paper: 5 pages, 5 figures (abstract, introduction, methods, results, discussion) |
| [`deliverables/PhysioTrust_Presentation.pptx`](deliverables/PhysioTrust_Presentation.pptx) | Presentation: 19 slides with speaker notes, plus 8 hidden backup slides for questions |
| [`deliverables/PhysioTrust_Video.mp4`](deliverables/PhysioTrust_Video.mp4) | Recorded presentation (10 min) |
| [Submission pack](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE/releases/tag/habs2026-submission) | The pack handed in to the jury (`PhysioTrust_Team30_HABS2026.zip`): paper, presentation, video, demo pages and the code at commit `e12cb4c` |
| [`research/arena/challenger_a/release/START_HERE.md`](research/arena/challenger_a/release/START_HERE.md) | Evidence index: every reported number, its source file and how to check it |

## 2. Live demo

**PhysioTrust Nexus** is a small local web app. It runs the real engine on a synthetic person, so it needs no HABS
data and shows no participant data.

<p align="center">
  <img src="research/arena/challenger_a/nexus_product/screenshots/01_desktop_overview.jpg" alt="PhysioTrust Nexus home page" width="88%">
</p>

<table>
  <tr>
    <td width="50%"><img src="research/arena/challenger_a/nexus_product/screenshots/02_desktop_lab_missing_EDA.jpg" alt="Lab view with the EDA sensor removed"></td>
    <td width="50%"><img src="research/arena/challenger_a/nexus_product/screenshots/03_desktop_refusal_MODE_NOT_SUPPORTED.jpg" alt="The engine refuses an unsupported forecasting mode"></td>
  </tr>
  <tr>
    <td><b>Missing sensor.</b> With EDA removed, the two EDA targets fall back to their prior instead of inventing a value.</td>
    <td><b>Refusal.</b> A forecasting mode that was tested but not validated is refused before anything is computed.</td>
  </tr>
</table>

How to start it is described in [Usage](#41-run-the-demo). With no installation at all, open
[`research/arena/challenger_a/final/jury/demo/index.html`](research/arena/challenger_a/final/jury/demo/index.html) in
a browser: it is a single-file offline version.

## 3. Installation

Python 3.12.

```bash
git clone https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE.git
cd HABS_Hackaton_2026_HKE
python -m pip install -r requirements.txt
```

## 4. Usage

All commands run from the repository root.

### 4.1 Run the demo

```bash
python -m physiotrust.server --port 8770
```

Wait about a minute while the engine fits, then open **http://127.0.0.1:8770/nexus**. The header should read
"Synthetic engine connected". Three things to try:

- **Try the lab:** run *Personal calibration* at budget 5. Then choose *Missing calibration measurement* and remove
  EDA: the EDA forecasts fall back to their prior.
- **Learn why uncertainty matters:** widen the interval until it crosses the band. An interval that still crosses
  the line, even a narrower one, means "Indeterminate · review".
- **Ask the evidence gateway:** *Five calibration clips* returns `EXPLORATORY`. *Request with an eye-tracking field*
  is refused before any forecast is made.

Every forecast in the demo comes from a synthetic person; none of them is a measured accuracy on HABS data.

### 4.2 Run the tests

```bash
python -B -m unittest physiotrust.tests.test_modes                 # demo and API routes (5 tests)
python -B -m unittest discover -s physiotrust/tests -t .           # full engine suite (441 tests, about 2.5 h)
python -B -m unittest test_reference                              # HABS template reference model (7 tests)
cd research/arena/challenger_a/final/jury/demo && python -B -m unittest test_demo   # offline demo (24 tests)
```

### 4.3 Verify the reported results

```bash
python -B research/arena/challenger_a/release/verify_release.py     # prints RELEASE OK
```

The verifier needs PyMuPDF and a git clone (it reads the commit history). It checks the 18 registered claims in
[`CLAIMS.json`](research/arena/challenger_a/release/CLAIMS.json) against their receipts, the file manifest of the
paper and slide sources, and the numbers printed in the paper.

### 4.4 HABS template pipeline

[`process.py`](process.py) is the entry point required by the hackathon template (see
[`docs/HABS_TEMPLATE_README.md`](docs/HABS_TEMPLATE_README.md)). It needs HABS dataset access.

```bash
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"
habs run --data ./sample --out ./out
```

## 5. Main findings

<p align="center">
  <img src="research/arena/challenger_a/final/jury/figures/fig1_measurement_assurance.png" alt="Figure 1 of the paper: interval coverage under amplifier gain, marginal versus joint coverage, and session assurance" width="92%">
</p>
<p align="center"><sub>Figure 1 of the paper. (a) An unknown amplifier gain shifts interval coverage unless the gain range is
declared (synthetic). (b) Coverage is close to 90% per target, but much lower when all ten targets must be right
together (E16). (c) Share of sessions meeting the joint-coverage criterion (E19).</sub></p>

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

The full study, with its protocol and code, is in
[`research/arena/challenger_a/nexus_decision/`](research/arena/challenger_a/nexus_decision/NEXUS_DECISION_DOSSIER.md).
Earlier studies and negative results are described in [`docs/TECHNICAL_README.md`](docs/TECHNICAL_README.md).

## 6. Project structure

```text
.
|-- README.md                    # This guide
|-- deliverables/                # Paper (PDF) and presentation (PPTX)
|-- assets/                      # Logo and banner
|-- physiotrust/                 # The engine and the web app
|   |-- server.py                # Local server: demo pages and API
|   |-- studio/                  # Web pages (nexus.html is the demo)
|   |-- method/, raw/, verify/   # Forecasting method, guarded signal reader, scorers
|   `-- tests/                   # Engine test suite
|-- process.py                   # HABS template entry point
|-- reference_model.py, frozen_reference.py, marker_context.py, research_data.py
|                                # Modules used by process.py
|-- research/
|   |-- arena/challenger_a/
|   |   |-- release/             # Evidence index, claim registry, release verifier
|   |   |-- nexus_decision/      # Frozen decision-value study
|   |   |-- final/jury/          # Sources of the paper figures and slides, offline demo
|   |   `-- ...                  # Earlier experiments and receipts, unchanged
|   |-- h100/                    # Studies run on the organizer-hosted machines: code, frozen protocols, tests
|   `-- physiology/              # Earlier physiology model and its frozen protocol
|-- docs/                        # Dataset paper, hackathon guidelines, technical README, notes
|-- dispatch/                    # Records of the organizer-hosted runs
|-- sample/, starting_notebooks/, DATASET.md
|                                # Organizer starter material
`-- *.json, *.md (root)          # Acceptance records and ledgers that the code reads by path
```

The folder names under `research/` are the original experiment names. They are kept as they were because the
receipts, hashes and claim checks refer to these exact paths.

## 7. Data and privacy

- Raw HABS recordings are not redistributed. `sample/` holds the organizers' example recording (P001, day 1).
- Experiments on the full dataset ran on the organizer-hosted machines; rerunning them needs HABS dataset access.
- Eye-tracking streams are excluded by design: the signal reader refuses them, and so does the demo API.
- No raw recordings are included apart from the organizers' sample.

## 8. Versions and branches

| Name | What it is |
|---|---|
| `main` | The final version (this page) |
| Release [`habs2026-submission`](https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE/releases/tag/habs2026-submission) | The submitted pack; its tag points to the submitted code, commit `e12cb4c` |
| Tag `archive/main-stable-da196cc` | The earlier stable `main` |
| `gsr_conversion` | An early working branch from the start of the hackathon |

## 9. Team

- Élodie Floret
- Abdoul Sattar Hasmath
- Abdelkarim Douadjia

Mentor: Domenico Guarino. Thanks to the HABS team and Université Paris-Saclay for the hackathon, the dataset and
the compute.

