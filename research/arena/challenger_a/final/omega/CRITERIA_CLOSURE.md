# Criteria closure matrix (internal; no scores)

Written 2026-12-06 by Worker E (an AI agent) on branch `research/arena-claude-20261205` (HEAD `95fed4f`). Draft for
team review. **No points, scores, ranks or chances of winning are given or implied.** "Closed" means a traceable
artifact exists; it does not mean the jury will agree.

## 1. Criterion names and weights

**Verified this session** from `docs/Hackathon_Guidelines.pdf` (sha256 `70516ef69f875ae05053c8c1355b0ff65b1f50b98d4bef91215765187adaf74b`),
section "Selecting the winner" (read with `pdftotext -layout`):

| Criterion | Weight | What judges look for (paraphrased) |
|---|---|---|
| Research question and scope | 15% | A clear, focused question that fits the data and time |
| Method and evidence | 35% | Appropriate comparisons and baselines; conclusions supported by results |
| Insight and learning | 25% | A useful finding, pipeline or limitation others can learn from |
| Reproducibility & Communication | 25% | Enough documentation and code to reproduce the main result; a clear explanation of question, approach, findings and limitations |

The same section says a well-supported negative result or a careful account of a limitation can be as strong as a
successful model.

**Presentation dimensions (not re-verified this session):** `../jury/CRITERIA_MATRIX.md` records six unweighted
kick-off criteria (Relevance, Innovation, Technical quality, Feasibility, Presentation, Quality of answers / project
mastery) and the Grand Final format "10 min + 5 min of questions", from a local kick-off deck that is not in the
repository. I did not re-read that deck.

## 2. The central results

### 2a. Positive: physiology forecasting (session-aware calibration)

All rows are physiological summaries, not emotion. "Exposed" means the population had been analysed before.

| Result | Population | Baseline → method | Relative | Data role | Source |
|---|---|---|---|---|---|
| Available-coordinate design, budget 5 | 109 IDs, 4,195 queries | M0 1.126843 → M13 0.931693 (engine M18 0.931744) | 17.32% lower MAE | Pre-video, held ID, no-eye scoring; H100 job, revision `56bb131`; exposed (7th look) | `physiotrust/evidence.json` `PRED-AVAIL-BUDGET` |
| Strict complete-case design, budget 5 | 78 IDs, 2,620 queries | M0 1.213914 → M13 1.014935 | 16.39% | Pre-video, held ID; pupil-conditioned population; exposed | `physiotrust/evidence.json` `PRED-STRICT-B5` |
| C1 reserve confirmation (historical) | 31 IDs, 1,088 queries | full personalisation 1.243343 → adaptive 1.210564 (common 1.261710) | 2.64%; paired gain +0.0328 [0.0081, 0.0672]; 20 better, 8 worse, 3 tied | **Retrospective conditional**: conditions on post-video ratings and query-window quality, not pre-video | `docs/HISTORICAL_C1_README.md`; `docs/physiology/SCIENTIFIC_PAPER_EDITABLE_SOURCE.md` |
| Non-C1 conditional | 29 IDs, 957 queries | 0.672185 → 0.659258 | 1.92% | Conditional | **Owner-supplied; no committed source found in this worktree.** Do not quote until located |
| Pre-video level vs within-video change | — | level 19.85% better; within-video change worse | — | Pre-video | **Owner-supplied 19.85%; source not found in this worktree.** Nearest committed analogue: C1 development, 44 IDs, 1,337 queries, level MAE 0.79331 → 0.61752 at 5 clips (22.16%), change MAE 0.63786 → 0.65947 (3.39% worse) (`SCIENTIFIC_PAPER_EDITABLE_SOURCE.md`) |

The 17.32% and 16.39% compare against the population model M0. They are the size of the calibration effect, not a
win over a strong competitor model.

### 2b. Positive: E19 session assurance

| Quantity | Value | Source |
|---|---|---|
| Sessions / queries | 109 / 4,195 (query key `85c7cded…`) | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` → `mounted_executions.E19` |
| Share of sessions with ≥ 80% joint coverage | 0.908256880733945, 95% CI [0.8532, 0.9541]; frozen bar: lower bound ≥ 0.85 (met) | same; `release/CLAIMS.json` E19-PRIMARY |
| Worst-modality coverage | 0.940945 | same |
| Width ratio vs cross-fitted intervals | 2.318745 | same |
| Mean width 10.0777 | 10.07769923149687: organiser receipt `physiotrust_e19_study.json` (sha256 `92d25af7…`, pinned in committed `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`), field `E19.analysis.Stage_E_usable_assurance.practical_width` (located 6 Dec) | same |
| Limits | Exposed (18th look); physiological coordinates only; not transferable to arousal ordering; CPU | `release/CLAIMS.json` |

### 2c. Failed promotion gates and negatives (all preserved)

| Gate or test | Outcome | Source |
|---|---|---|
| M13 strict advancement gate | **Failed**; M7 (1.045945) stays the retained champion | `evidence.json` `NEG-M13-GATE` |
| A1 uncertainty-guided acquisition | **Failed** (C2 and H100) | `NEG-GUIDED-ACQUISITION` |
| S2 leave-one-out scale beats raw | **Failed** | `NEG-LOO-SUPERIORITY` |
| Earlier-visit video profiles; stimulus shrinkage; forgetting weights; rank-one interaction | **Failed** | `NEG-VIDEO-PROFILE`, `NEG-STIMULUS-SHRINKAGE`, `NEG-FORGETTING`, `NEG-RANK-ONE` |
| E4 one-slot equivalence | Inconclusive | `H100-EYEFREE-E4` |
| E8 cross-day prior at zero support | Not resolved (−0.0113 [−0.0265, +0.0019]) | `HABS-E8-CROSSDAY` |
| E16 joint interval target | Not met (0.887) | `HABS-E16-SPLIT-CONFORMAL` |
| E20 second-order microstate arm | `practical_gain_excluded` | ledger E20 |
| E24C static physiology beyond history | Gain excluded: −0.0000348 [−0.00207, +0.00179] | `e24c/mounted/SCORE_E24C.json` |
| E25C personal ordering | Inconclusive | `e25c/` |
| E26C temporal design | Stopped before dispatch: 0/4,941 trials ≥ 12 s | `final/feasibility/DURATION_AUDIT_E26.json` |
| E27C same-horizon physiology and time order | Both gains excluded | `e27c/SCORE_E27C.json` |
| E28C learned evidence-use policy | `value_use_gain_excluded` (−0.0005 [−0.0020, +0.0009]); acquire also excluded | `e28c_closure/E28C_CLOSURE.md` |
| E29C synthetic reference witnesses | 2 of 28 frozen predictions not met | `e29c/E29C_REPORT.md` |
| Physiology for self-reported arousal or valence | Not established (C1, C4; CatBoost/TabPFN no gain over 2.230577) | `README.md` §4 |

## 3. Matrix: weighted criteria

| Criterion (weight) | Evidence | Status | Gap |
|---|---|---|---|
| **Research question and scope (15%)** | `release/START_HERE.md`; `final/jury/paper/PhysioTrust_paper_draft.pdf`; `final/jury/NARRATION_AND_DEMO.md` (slide 1) | Closed in writing | Two framings exist: the historical calibration question and the later "when is evidence sufficient" question. The talk must link them in one sentence. Owner to confirm the final wording |
| **Method and evidence (35%)** | Section 2 above; strict scorers `physiotrust/verify/`; receipts `e24c/mounted/`, `e27c/mounted/`, `e28c/mounted/`; `release/CLAIMS.json` checked by `release/verify_release.py` | Closed for what is claimed | All populations exposed: explanatory, not confirmatory. Two owner-supplied numbers (non-C1 conditional, 19.85%) lack a committed source; the E19 mean width is now located in the pinned E19 receipt. CIs conditional on fitted predictions. December-run eligibility unverified |
| **Insight and learning (25%)** | Marginal 0.912 vs joint ≈ 0.52 coverage (E16); E19 assurance and its 2.32× price; reference-stability envelope (`physiotrust/reference_stability.py`); E28C regret decomposition; VoI bound (`final/jury/voi/VOI_MATH.md`); `LITERATURE_TRANSFER.md` | Closed | The mathematics is classical; the novelty is in application and discipline. Say so |
| **Reproducibility & Communication (25%)** | `release/verify_release.py`, `make_release_manifest.py --check`; `physiotrust/tests/` (reference-stability: 16 passed this session); demo `final/jury/demo/index.html`; paper and deck | Partly closed | I ran only the reference-stability tests this session. The release verifier and other suites were not run by me. Paper, deck and README need human review. `build_demo.py` and `index.html` show uncommitted edits in the worktree (another worker) |

## 4. Matrix: presentation dimensions (unweighted; source not re-read)

| Dimension | Evidence | Status | Gap |
|---|---|---|---|
| Relevance | `HABS_ALIGNMENT.md` | Closed with limits | No HABS metric is validated by our data |
| Innovation | E19 session-level assurance; exact deletion envelope; rank-native ordering targets | Closed with stated limits | Classical foundations (see literature file) |
| Technical quality | Strict scorers, hash-pinned receipts, freeze-before-outcome, independent read-only audits | Closed | No CUDA use claimed; CPU |
| Feasibility | E26 outcome-blind audit; E19 finite availability 1.0 | Partly closed | Acquisition costs not measured |
| Presentation | `DEFENSE_BRIEFING.md`; `final/jury/NARRATION_AND_DEMO.md` | Draft | **Not rehearsed or timed by any person** |
| Quality of answers | `DEFENSE_BRIEFING.md` §2; `final/jury/TEAM_BRIEFING.md` | Draft | Mastery is human; the team must rehearse |

## 5. What needs an owner decision

1. Locate or drop: non-C1 conditional (29 IDs, 957 queries, 1.92%) and pre-video level 19.85%. (E19 mean width 10.0777 located on 6 Dec: see section 2.)
2. Confirm whether December runs (E27C, E28C) are eligible for judging.
3. Review paper, deck and README; run the release verifier before any hand-in.
