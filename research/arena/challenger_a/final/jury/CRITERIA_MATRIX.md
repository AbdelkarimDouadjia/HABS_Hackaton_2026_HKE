# Criterion-to-evidence matrix (internal coverage check, not a score)

**Purpose:** map every judging criterion to our strongest *actual* artifact. This is an internal check of evidence
coverage. It assigns **no points** and claims no ranking. A "covered" status means that an artifact exists and is
traceable; it does not mean the jury will agree.

## Primary sources (re-read 2026-12-05)

| Source | Location | sha256 | What it states |
|---|---|---|---|
| Hackathon Guide | `docs/Hackathon_Guidelines.pdf`, section "Selecting the winner" (pdftotext lines 164–187) | `70516ef69f875ae05053c8c1355b0ff65b1f50b98d4bef91215765187adaf74b` | The four criteria and weights below. "A well-supported negative result or a careful account of a limitation can be as strong as a successful model" |
| Kick-off deck | local `C:/Users/pc/Desktop/Hackathon_Habs/kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf` (not in the repo) | prefix `31df06721247bc7d` | "Evaluation: what will matter": six unweighted criteria; finalists selected by mentors (10 Dec). Grand Final on 14 Dec: "Pitches: 10 min + 5 min of questions" |

**Weights (verified):** Research question and scope **15%**; Method and evidence **35%**; Insight and learning
**25%**; Reproducibility & Communication **25%**. The historical internal ordering "35/25/25/15" lists the same
weights in a different order; the mapping to criteria above is the authoritative one.

**Unverified:** how the guide's grid and the kick-off criteria combine; the length of the recorded PowerPoint; the
submission channel; whether post-30-Nov runs count for judging.

## A. Hackathon Guide criteria (weighted)

| Criterion (weight) | Strongest supporting artifact | Precise verified result | Remaining limitation | Action for closure | Coverage |
|---|---|---|---|---|---|
| **Research question and scope (15%)** | `ascent/jury/EVIDENCE_INDEX.md` (question and Parts I–IV); `ascent/jury/PAPER_OUTLINE.md` §1 | One question: when does individual physiological evidence justify changing a prediction, and how much is enough. Four parts with explicit, distinct estimands | The four parts do not share one estimand, so the scope must be explained carefully in 15 s | The paper's abstract and slide 1 must state the question in one sentence; the human team rehearses it | covered (pending final paper wording) |
| **Method and evidence (35%)** | `e24c/mounted/SCORE_E24C.json` (strict scorer `scored`, trusted provenance); `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19`; `final/feasibility/DURATION_AUDIT_E26.json` | E24C PH1 − T −0.0000348 [−0.00207, +0.00179] against the strongest history baseline T (which itself adds +0.00813 [+0.00406, +0.01290]); E19 0.9083 [0.8532, 0.9541] against a frozen rule; crossed participant × video bootstrap; matched pairs; frozen labels; E26C infeasibility found outcome-blind before dispatch | All populations exposed; CIs conditional on fitted predictions; E24C inner-stacking disclosure (P0 5.1); E19 receipt file not in this tree (ledger record) | E27C done: frozen, independently accepted, mounted and strict-scored, with both gains excluded (`e27c/PART_M_DECISION_E27C.md`); state the eligibility caveat | covered |
| **Insight and learning (25%)** | `final/jury/voi/VOI_MATH.md`; `ascent/math/MATH_ASCENT.md`; `e24c/PART_L_DECISION.md` | Scale reproduces 45–61% of the "taste" effect; 77.6% of the history log-loss gain is on unchanged pairs; marginal 0.912 vs joint 0.523 coverage; V = 0 iff evidence cannot change the action (proved; 16 tests); clips of about 10 s limit temporal physiology (0/4,941 trials ≥ 12 s) | The VoI policy is untested on HABS data; the E19 frontier is exploratory | Keep the "what transfers to HABS designs" list (`TECHNICAL_DEFENSE.md` §12) on one slide | covered |
| **Reproducibility & Communication (25%)** | `ascent/jury/REPRODUCE.md`; `ascent/jury/MANIFEST.sha256`; strict scorers in `physiotrust/verify/`; `final/jury/demo/index.html` (self-check 144/144) | Hash-pinned freezes, scorers and receipts; demo numbers read from committed files with sha256 | The paper PDF and slide deck are produced by the paper workstream and must be visually checked; the repository-level README is an owner decision | Owner reviews the PDF, deck and README; run `make_manifest.py --check` at hand-in | partial, until the PDF and deck are reviewed |

## B. Kick-off criteria (unweighted; mentor finalist selection and the final)

| Criterion | Strongest supporting artifact | Precise verified result | Remaining limitation | Action for closure | Coverage |
|---|---|---|---|---|---|
| **Relevance** | `TECHNICAL_DEFENSE.md` §11; fork D `final/competitors/HABS_CONNECTION.md` | Recommendations for when to use shared vs personal predictions, when to abstain and how much evidence is needed. No claim about proprietary HABS indicators | No industry validation; ordinal arousal is not brand preference, attention or memory | Keep the scope statement on the relevance slide | covered |
| **Innovation** | `final/jury/voi/`; `e25c/` rank-native pipeline; the E19 session-fraction rule | A rank-native pipeline invariant to per-session monotone maps (bit-exact tests); a session-fraction assurance accepted on the mount; a value-of-evidence demonstrator with a validity gate | The mathematics is classical (EVSI; Kaplan-Damary for confidence vs ordering). The novelty is in the application | Say the novelty limits out loud (`TECHNICAL_DEFENSE.md` §2, §16) | covered, with stated limits |
| **Technical quality** | strict scorers and provenance (`e24c/mounted/`); `ascent/math/test_decision_math.py`; `final/jury/voi/test_voi.py` | Mounted receipts checked with SHA256SUMS and trusted provenance; 16/16 VoI tests; 9 decision-math tests; outcome-blind feasibility audit with 0 eye-access violations | No CUDA benefit is claimed; E24C records `"device": "cpu"` (`e24c/mounted/physiotrust_e24c_study.json`) | — | covered |
| **Feasibility** | `final/feasibility/DURATION_AUDIT_E26.json`; E19 finite availability 1.0 | The temporal design was rejected *before* dispatch on measured clip durations; E19 is usable (every query has a finite interval) | Operational acquisition costs are unmeasured | State what deployment would require: declared costs and calibrated pre-posterior predictions | partial |
| **Presentation** | `ascent/jury/PRESENTATION_NARRATIVE.md`; deck from the paper workstream | Grand Final format verified: 10 min plus 5 min of questions | The deck and its recording are not yet reviewed by the team | Rehearse to 10:00 with the timing in the narrative | partial |
| **Quality of answers / project mastery** | `ascent/jury/TECHNICAL_DEFENSE.md` (§1–§18); `final/jury/TEAM_BRIEFING.md` | 18 prepared answers, each tied to committed files | Mastery is human: every speaker must be able to explain folds, the strongest baseline, E19's scope and the E26C feasibility finding | Team rehearsal with the Q&A in `TEAM_BRIEFING.md`; the team assigns speaking roles | gap until rehearsed |

## C. Deliverables required by the guide ("How we evaluate")

| Deliverable | Required | Our artifact | Status |
|---|---|---|---|
| GitHub repository | documented, readable, reproducible, with example scripts | `REPRODUCE.md`, scorers, manifests | exists; README framing is an owner decision |
| Recorded PowerPoint | results and how we got there (confusions, what took longer, where AI helped or could not be relied on, biggest learning, 4 more weeks) | narrative B1 and `TEAM_BRIEFING.md`; deck from the paper workstream | deck pending review and recording by humans |
| Paper (PDF) | 2–5 pages, abstract to discussion, at least 2 figures | `PAPER_OUTLINE.md`; figures in `final/jury/figures/` (5 figures: fig1–fig4 from `make_figures.py`, Figure 5 from `leviathan/figures/make_key_figures.py`) | PDF pending review |

**Not claimed anywhere:** 100/100, a jury score, a rank, or eligibility of post-30-Nov runs.

## D. DOMINION closure (6 December 2026, Claude challenger A)

Eligibility: **A** = hand-in candidate `main` `ac3a79a` (before the deadline); **B** = post-deadline research on this
branch, never combined with A (`release/ELIGIBILITY.md`). "Human review" says what a team member still has to do.

| Criterion | Artifact | Result | Class | Eligibility | Limit | Closure test | Human review |
|---|---|---|---|---|---|---|---|
| Method and evidence | E19 receipt via `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` | 0.908 [0.853, 0.954] of sessions ≥ 80% jointly covered (bar 0.85) | measured | B (A carries E3–E5) | exposed population; small margin | `release/verify_release.py` re-reads the value | confirm wording |
| Method and evidence | `e30c/SCORE_E30C.json`, `release/CLAIMS.json` E30C | gate cut spike harm by 0.0113 [0.0096, 0.0133]; always trimming did better | measured | B | synthetic perturbations of real support | strict scorer `score_e30c/1` | read the corrected decision note |
| Insight and learning | `dominion/E30C_REGRET_ANALYSIS.json` | no rule wins everywhere; fixed shrinkage max regret 0.020; break-even 3.6% shift, 25.9% spike | measured aggregates, descriptive | B | chosen after seeing the receipt; prevalence hypothetical | `dominion/test_dominion.py` (15 tests) | decide whether to show B7 and B8 |
| Insight and learning | `dominion/MATHEMATICS.md`, `math_witnesses.py` | coherent-shift claim corrected (0 → 1/18); joint shift invariant | mathematical | B | normal rule bound; others bounded by |δ| | W1–W8, `test_reference_stability.py` (16) | check the proof sketch |
| Method and evidence | `physiotrust/FREEZE_E31C.md`, `verify/score_e31c.py` | frozen candidate, **not run**, no result | proposed | B | dispatch suspended (exposed key) | 23 tests; independent acceptance GO_WITH_FIXES, scorer fixed | approve or reject dispatch after rotation |
| Reproducibility | `dominion/LATENCY_BENCHMARK.json` | estimate + envelope ≈ 22 ms median per session (CPU) | measured (local) | B | excludes signal preprocessing and observation time | rerun `latency_benchmark.py` | none |
| Reproducibility | `release/START_HERE.md`, `RELEASE_MANIFEST.sha256` | paper 5 pages, deck 21 slides (13 + 8 backup), offline demo | sanitized release | B | draft, not submitted | `verify_release.py`, `make_release_manifest.py --check`, demo tests | review paper, deck, demo |
| Quality of answers | `final/omega/DEFENSE_BRIEFING.md` §5 | answers to the 23 §30 questions | AI-drafted | A and B | not rehearsed | none automatic | rehearse and own every answer |
| Reproducibility | `final/omega/SECURITY_INCIDENT_SUMMARY.md` | exposure documented; replacement procedure | process | A and B | key still live until organisers revoke it | `release/scan_identifiers.py` | owner contacts organisers |
