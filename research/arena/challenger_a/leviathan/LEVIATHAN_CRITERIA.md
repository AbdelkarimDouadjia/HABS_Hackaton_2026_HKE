# LEVIATHAN criterion-to-evidence closure (§29)

Claude (challenger A), 6 December 2026. This adds the LEVIATHAN layer to `../final/omega/CRITERIA_CLOSURE.md`, which
remains the base matrix. **No points, scores, ranks or chances of winning are given or implied.**

- "Closed" means that a traceable artifact and a repeatable closure test exist. It does not mean that a jury will
  agree.
- Nothing here has been reviewed by a person yet.

## 1. Criterion sources

| Criterion set | Source | Status |
|---|---|---|
| **Research guide**, weighted: method and evidence 35%; insight and learning 25%; reproducibility and communication 25%; research question and scope 15% | `docs/Hackathon_Guidelines.pdf`, "Selecting the winner" (sha256 `70516ef6…`) | verified in the repository |
| **Article 6**, unweighted: performance des prédictions; interprétabilité et validation interne; clarté et structure des livrables; impact sur les travaux de HABS; dépassement des points de départ fournis | owner's brief (LEVIATHAN §29) | **The primary regulation text was not found** in the repository or in the local Hackathon folder. A person must check the wording against the regulations. **No weights are given, by design.** |
| **Kick-off presentation dimensions**, unweighted: relevance, innovation, technical quality, feasibility, presentation, quality of answers / project mastery | `../final/jury/CRITERIA_MATRIX.md`, from the local kick-off deck | recorded earlier; covered in `../final/omega/CRITERIA_CLOSURE.md` §4, not repeated here |
| Format | Guidelines PDF: paper of 2–5 pages with at least two figures. Kick-off deck (local, 2 Nov 2026): "Pitches: 10 min + 5 min of questions" | verified locally (the kick-off deck is outside the repository) |

**Evidence classes:**

- measured: an organiser receipt, hash-pinned;
- mathematical: proof plus witness;
- replayed: re-run locally on synthetic fixtures, with logs archived;
- synthetic;
- proposed: frozen, not run;
- record.

**Eligibility:**

- **A:** committed before the deadline. Every item labelled A here is present at both candidate commits, `a03e78d` (remote `main` at the deadline, according to this clone's reflogs) and `ac3a79a` (named in `../release/ELIGIBILITY.md`). The two differ only by 6 added ECLIPSE files. Which one is release A is open for the owner and organisers.
- **B:** post-deadline. It may be shown only if the organisers allow it.

## 2. Research guide (weighted)

| Criterion | Strongest supporting finding | Source artifact | Numerical result | Class | Elig. | Principal limitation | Closure test | Human review |
|---|---|---|---|---|---|---|---|---|
| **Method and evidence (35%)** | Session-aware calibration lowers pre-video, held-ID physiological forecasting error | `physiotrust/evidence.json` `PRED-AVAIL-BUDGET` | M0 1.126843 → M13 0.931693 (17.32%); 109 IDs, 4,195 queries | measured | A | Exposed population (seventh look); explanatory, not confirmatory | `verify_release.py` → `RELEASE OK` (claims registry) | Check that the talk says "against the population model" |
| | Strict, fail-closed scoring before any outcome | `physiotrust/verify/score_e31c.py` (`/4`); `acceptance_v3/` | 17/17 witnesses rejected; original suite 53/57 caught; 28 E31C tests OK | replayed | B | Cannot detect a coherent fabricated receipt (V3-10/11); only organiser provenance can | `python -B -m unittest physiotrust.tests.test_campaign_e31c` | Owner decides V3-08 |
| **Insight and learning (25%)** | Personalization gain differs strongly by modality | `MODALITY_HETEROGENEITY.json` (receipt `db9e12e5…`) | Clean gain: EEG 10.00%, ECG 2.94%, respiration 2.25%, EDA 0.38% | measured aggregates, descriptive | B | Post hoc; selects no method; cause not identified | `python -B modality_heterogeneity.py` rewrites the JSON byte-identically (`logs/modality_rerun.log`) | Speakers must not call EDA "worse sensors" |
| | A correction budget gives an exact, tight worst-case price; a full-mask budget fails under retrospective masks | `LEVIATHAN_MATHEMATICS.md` T1–T8; `bounded.py` | Tight bound Σ a_j r_j; mask ratio 8 on the 4/2/2/2 layout; anchor example 1.1 vs 0.1 | mathematical | B | Classical inequalities; novelty lies in the application; not an absolute-error guarantee | `python -B test_leviathan.py` (14 OK, `logs/leviathan_suites.log`) | A person should re-derive T1, T2 and T6 |
| **Reproducibility and communication (25%)** | One-command release verification and pinned manifests | `release/verify_release.py`; `RELEASE_MANIFEST.sha256` (69 files); `e32a/E32A_FREEZE.json` | `RELEASE OK: 0 failure(s)`; E32A freeze OK | record | B (A has its own manifest) | Paper and deck not yet updated for LEVIATHAN. The release manifest covers `final/jury` and `release` only; the E32A freeze covers `e32a/` only; other `leviathan/` outputs are pinned only by the Git commit | `verify_release.py`; `make_freeze.py --check` | Paper, deck and demo need human reading |
| **Research question and scope (15%)** | "How far should a system adapt to individual physiology when reliability is uncertain?" | `HABS_DESIGN_RECOMMENDATION.md`; `e32a/E32A_DESIGN.md` §1 | One principal estimand: Δ = MaxRegret(CLIP_T) − MaxRegret(PPC_T); absolute margin 0.005 | proposed | B | Not run; a run would use an exposed population | `make_freeze.py --check` | The team must link it to the historical calibration question in one sentence |

## 3. Article 6 (unweighted; criterion names as given by the owner)

| Criterion | Strongest supporting finding | Source artifact | Numerical result | Class | Elig. | Principal limitation | Closure test | Human review |
|---|---|---|---|---|---|---|---|---|
| Performance des prédictions | Calibration effect (above); C1 historical confirmation | `PRED-AVAIL-BUDGET`; `docs/HISTORICAL_C1_README.md` | 17.32% (109 IDs); C1 1.2433428687714332 → 1.2105637272637702 (31 IDs, 1,088 queries) | measured | A | C1 is retrospective conditional (uses post-video ratings), not pre-video | `verify_release.py` | Say which endpoint each number uses |
| Interprétabilité et validation interne | Every arm applies a closed-form correction with a few fitted parameters (by LP or grid); bounds are exact | T1–T8; `e32a/E32A_DESIGN.md` §3 (2–6 effective parameters) | Bound = Σ a_j r_j; certificate grid gap ≤ 6.06e-4 (synthetic) | mathematical / synthetic | B | Internal validation only; all populations exposed | `test_leviathan.py`; `opt_certificate.py` | — |
| Clarté et structure des livrables | Two separated releases; START_HERE; labelled demo panels | `release/ELIGIBILITY.md`; `release/START_HERE.md`; `final/jury/demo/` | 23 demo tests OK, 1 skipped (`logs/test_demo.log`); in-page self-check 400/400 (browser, agent-reported) | record | A and B, kept apart | Not rehearsed or timed by any person | `test_demo.py` | Rehearsal |
| Impact sur les travaux de HABS | A concrete design for bounded, modality-aware personalization | `HABS_DESIGN_RECOMMENDATION.md` | — | proposed | B | No endorsement; validates no HABS metric | — | Owner checks the alignment wording |
| Dépassement des points de départ fournis | Beyond the starter: freeze-before-outcome, strict scorers, mathematics of bounded personalization, preserved negatives | `final/omega/CRITERIA_CLOSURE.md` §2c; LEVIATHAN | Before the deadline: the M13 strict advancement gate failed, and M7 (1.045945) stayed champion (`physiotrust/evidence.json` `NEG-M13-GATE`). After it: E24C gain excluded, −0.0000348 [−0.00207, +0.00179] | measured / mathematical | A (M13 negative) and B (E24C, LEVIATHAN) | Thirty campaigns are one programme, not thirty discoveries | — | — |

## 4. The central narrative, step by step

| Step | Evidence | Class | Elig. |
|---|---|---|---|
| 1. Personal physiological information is useful under some conditions | 17.32% calibration effect against the population model | measured | A |
| 2. The reference may be unreliable | T5 (the budget does not cover an anchor error); E29C failure analysis §3 (a coherent offset cannot be told apart from a genuine level using the support alone; derived, synthetic witnesses) | mathematical / synthetic | B |
| 3. Complex detection rules do not necessarily resolve this | E28C value-use gain excluded (−0.0005 [−0.0020, +0.0009]); E30C gate results | measured | B |
| 4. Strong simple shrinkage can outperform sophisticated gates | E30C: FIXED_SHRINK max regret 0.020247133901925896, lowest of seven arms; gated arms 0.131–0.182 (`../dominion/E30C_REGRET_ANALYSIS.json`) | measured; descriptive, post hoc, no interval; synthetic perturbations of real sessions | B |
| 5. The modalities differ | EEG 10.00% vs EDA 0.38% clean gain | measured, descriptive | B |
| 6. Bounded personalization gives a precise operational restriction | T1–T2 (tight), T6 (per-coordinate radii under retrospective masks). Historical context: C1 found adaptive personalization better than full personalization (1.2433 → 1.2106; retrospective conditional, no population comparator) | mathematical; C1 measured | B; C1 A |
| 7. Empirical evaluation decides how much useful personalization can be retained | E32A (PPC_T vs CLIP_T) and E31C | **proposed; neither run** | B |

Step 7 is a question, not a result. Say it as a question.

## 5. Open items for people

1. Check the Article 6 wording against the primary regulations, and say whether they still apply alongside the
   research-guide weights.
2. Decide which commit is release A (`a03e78d` or `ac3a79a`), and confirm the eligibility of December (B) material with the organisers, after the key issue is resolved.
3. Read the paper, the deck and the demo; rehearse the 10 + 5 minute format; write the human-contribution section of
   `AI_PROVENANCE.md`.
