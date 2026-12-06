# Workstream D index: competitors, literature, HABS context (CHALLENGER_A, 2026-12-05)

**Ground rules:**

- Public sources only. Nobody was contacted.
- No issues, PRs, stars or forks were made.
- No other challenger's branches or worktrees were read.
- Different endpoints are never ranked together, and no weakness is inferred from absent files.
- Nothing in this directory is a new measured result of ours.
- Every number of ours cited here is a **committed** result with its source file. Every competitor number is labelled
  with its own source.

## Files

| File | Content |
|---|---|
| `TEAM19_ANALYSIS.md` | Team 19 individual EEG artifact-threshold calibration: every implementation claim checked against code line numbers, exact results, relation to our E13/E14/E16/E19 |
| `COMPETITOR_LEDGER_FINAL.md` | Per-technique rows for Teams 19, 12, 05, 32, 11, 06, 36, 24, 03 (verified source, contribution, limitation, transfer, implement, measure, cannot compare), retained rows for Teams 01, 04, 07, 09, 13, and the not-located teams |
| `LITERATURE_VERIFIED.md` | EDA (Benedek & Kaernbach 2010, full text; Boucsein et al. 2012, abstract only), costly-feature classification (Janisch et al. 2019, 2024), value-of-information background, subject-aware contrastive learning, REVE, Kaplan-Damary et al. 2026 |
| `HABS_CONNECTION.md` | KTH seminar abstract, Gerster et al. 2026 (FACED stimulus confound), HABS Insights and Publicis/Razorfish public pages; vendor claims labelled |
| `INDEX.md` | This file |

## Repository SHAs verified this session (public, via `gh api`)

| Team | Repository @ SHA |
|---|---|
| 19 | `adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing` @ `09fc4dd5` (`main`); `adam` @ `4e160960`; `evan` @ `d0c5fead` |
| 12 | `mathiaschebbah/habs` @ `1d7837b0` |
| 05 | `ShuaiLUO2024/habs-team05-physio-sync` @ `161ac0de` |
| 32 | @ `71a489fa` |
| 11 | `integration/team11-final` @ `9a6cd68b` |
| 06 | @ `1c6a3312` |
| 36 | `sashsutton/hack-paper-2026` @ `0e32dcd4` |
| 24 | @ `4f0f7602` |
| 03 | @ `138ff389` |
| 01 | `vivientraining-art/neuro-ai-team01` @ `6745c7a4` |
| 04 | `firdaouseloua/neurohackathon-2026` @ `a57e6b57` |
| 07 | `alexandre-martel/habs-EEG` @ `1420920c` |
| 09 | `HibvKh/habs-team09` @ `38a52ee8` |
| 13 | `164Imran/164Imran.github.io` @ `5f62f7b0` |
| Gerster et al. | `moritz-gerster/faced-stimulus-confound` @ `156d1efc` |

Full owner/repository names for the rows given only as a SHA are in `COMPETITOR_LEDGER_FINAL.md`.

## Inaccessible or not verified

**Competitor repositories:**

- **Team 03:** no committed numeric results in the tree at `138ff389`. Only the configuration and code were read.
- **Team 05:** `video_features.py:6–8` notes that metadata events last 10 s while the video files run 10–30 s or
  more. The conclusion of that check is not committed.
- **Team 07:** the prior figure 0.9712 was **not re-verified**. The README is the template.
- **Team 11:** the presentation deck (pptx) was not opened. Only its existence was recorded.
- **Teams 14, 18, 23, 35:** no public repository located.

**Team 19:**

- Files not read: `blinks_fp.py`, `explo_calib_propre.py`, `figures_rapport.py`, `make_lots.py`, `merge_lots.py`,
  `archive/`.
- No licence is declared, so no code was copied.

**Literature:**

- **Boucsein et al. 2012:** full text paywalled, abstract only. No numeric criterion is attributed to it.
- **Raiffa & Schlaifer 1961:** not verified online.
- **REVE:** the licence text and pretraining-dataset overlap with HABS were not checked.
- **KTH seminar:** the recording was not viewed.
- **Microsoft–HABS collaboration:** metadata only.

## Five strongest transferable insights

Each insight names the public source and our committed number. None is a new measured gain.

### 1. Validate the personal reference before personalising

**Source:** Team 19 report and code at `09fc4dd5`.

- Calibrating on raw rest **hurts**: −5.8 [−10.4, −1.3] points of sensitivity, pre-specified, n = 222.
- The damage is worst for frequent blinkers: −18.3 [−25.8, −10.8].
- Calibrating on another day hurts too: −16.3 / −18.4.
- A blink-free same-session reference helps: +13.1 [+8.7, +17.6], but this is exploratory and chosen among 4 variants.

**Ours (committed):**

- E14 traced our gain-invariance failure to absolute quality gates: with the mask fixed, targets move ≤ 5.0e-15, but a
  √2 gain alters at least one EEG target by > 0.05 in 20–30% of trials.
- The scale-free gate E(g) uses a relative reference. That reference has **not** been tested under contamination.

**Transfer:**

- Implement a "reject invalid measurement" check before any personal adjustment.
- A blink-injection test of E(g) is the cheapest bounded next step. It is **not implemented**.

### 2. The stimulus dominates, so every individual claim must beat a strong stimulus or history reference

**Sources:**

| Source | What it reports |
|---|---|
| Team 05 | CLIP ρ 0.80/0.88; physiology adds ≤ 0.002 |
| Team 32 | video r 0.63/0.89, against physiology r 0.14/0.19 |
| Team 36 | video prior BA 0.67, against intra-participant contrastive 0.54 [0.51, 0.57]; inter 59% versus intra 27% same-participant nearest neighbour |
| Gerster et al. 2026 | the same confound on FACED |

**Ours (committed):**

- Population ordering accuracy is about 0.69 (E25C R0 0.6925, NB0 0.6965).
- Static clip physiology adds nothing beyond personal history: E24C Part M PH1 − T −0.00003 [−0.00207, +0.00179],
  `physiology_ordering_meaningful_gain_excluded`.
- Personal history beats population plus context by a small margin only: T − REF +0.0081 [+0.0041, +0.0129].

### 3. Information time decides what a 10-s clip can contain

**Sources:**

- **Benedek & Kaernbach 2010:**
  - phasic EDA onset typically ≥ about 1 s;
  - average driver impulse 1.38–3.23 s;
  - measured for discrete stimuli.
- **Team 12** latency hierarchy: EEG under 1 s, HR and breathing 1–3 s, EDA 4–10 s.
- **Team 06's** preregistered 2–12 s EDA window gained +0.007 AUC (p = 0.020). It extends past the clip end, so it
  is **retrospective** under our rules.
- **Team 11:** arousal from the opening 8 s improved MAE by −0.061 [−0.122, −0.002].

**Transfer:**

- Same-horizon designs should credit late-clip EDA blocks.
- Causal derivative features should be labelled as such, not as driver estimates.
- These are design constraints only. The successor temporal design is owned by Workstream A and has no result here.

### 4. Marginal validity is not joint validity

**Sources:**

- Team 19 calibrates the trial-level threshold on 5-window pseudo-trials rather than inheriting window-level
  specificity.
- Team 24 is the opposite case. Its checkpoint is chosen on `test_loader` balanced accuracy (`train.py:361–365`)
  and reported on the same loader (`:385`), so selection and evaluation share a split. This is a code fact. The size
  of any resulting optimism was not measured.

**Ours (committed):**

- E16: cross-fitted marginal coverage 0.9119 [0.9028, 0.9206], but joint coverage only 0.5232 [0.4904, 0.5577].
- E19 joint session-fraction assurance: 0.9083 [0.8532, 0.9541]. Its guarantee is on physiological coordinates, not
  ordinal arousal decisions.

### 5. Sufficiency of personal evidence depends on its validity, not only its amount

**Sources:**

- **Team 19 duration curve:**
  - on raw rest, from −11.6 at 5 s to −3.5 at 60 s;
  - with a blink-free reference, from +5.9 at 30 s to +13.1 at 60 s.
- **Team 12:** averaging K = 10 trials reaches AUC 0.68–0.70, against single-trial AUC of about 0.57.
- **Janisch et al. 2024** costly-feature objective: loss + λ·cost.

**Ours (committed, exploratory):** E19 Stage C adaptive stopping used 7.440 against fixed K10 9.523 usable slots.
These are point estimates, and equal quality is not established.

**Transfer:**

- With a single optional acquisition and calibrated probabilities, the value of evidence is closed-form:
  acquire iff V > λ.
- No reinforcement learning is needed.

## Organizer guideline finding (for the parent; outside this workstream's ownership)

**Source:** `Hackathon_Guidelines.pdf`, a public copy committed in Team 19's repository (`docs/`). It is 101,666 B
with sha256 `70516ef6…adaf74b`, 5 pages, read with `pdftotext`. It is treated as a public copy, not as a message
addressed to us. **Verify against the original organizer message before hand-in.**

**Evaluation:**

| Criterion | Weight |
|---|---|
| Research question and scope | 15% |
| Method and evidence | 35% |
| Insight and learning | 25% |
| Reproducibility & communication | 25% |

**What is evaluated:**

- the GitHub repository;
- a **recorded PowerPoint** presentation;
- a PDF short research paper.

**Repository:**

- The guidance stresses that less code is better, with a bare minimum of files and lines.
- It asks for 1–2 impactful READMEs or notebooks.

**Paper:**

- 2–5 pages, **plus** at least two figures "in addition to this page count".
- The introduction need not review the existing literature.

**Presentation questions to answer:**

- what confused you;
- what took longer than expected;
- where AI helped and where it could not be relied on;
- your biggest learning;
- what you would do with 4 more weeks.

**Judging principles:**

- A well-supported negative result or a careful account of a limitation can be as strong as a successful model.
- Model scores are compared only when tasks and baselines are comparable.

**Not stated:** the presentation length.

## Downloads (session scratch only; untrusted; nothing committed)

Location: `<scratchpad>/competitors_dl/team19/`. All files come from `raw.githubusercontent.com/adamoulfi2005-hub/Hackathon_HABS_Team_19_Preprocessing/09fc4dd59a3e7377f3d6351aa5e749733922f762/`.

| File | Repository path | Bytes | sha256 (abbrev.) |
|---|---|---|---|
| `Report_team19_HABS_EN.pdf` | `docs/rapport/` | 111,891 | `5484be87…ec41709f` |
| `Hackathon_Guidelines.pdf` | `docs/` | 101,666 | `70516ef6…adaf74b` |
| `fig1_groupes.png` | `docs/figures/` | 56,903 | — |
| `fig2_types_seuils.png` | `docs/figures/` | 86,717 | — |
| `fig3_duree.png` | `docs/figures/` | 73,863 | — |

**Other material read (not executed):**

- **Literature text:** PMC XML (Benedek & Kaernbach), the arXiv API, and Springer HTML (Janisch et al. 2024), saved
  under `<scratchpad>/lit/`.
- **Competitor source files:**
  - Team 03 `process.py`;
  - Team 12 `submission_paper.tex`, `study11_numbers.tex`, supplement and synthesis;
  - Team 24 `model.py`, `load_signals.py`, `train.py`.

  These were fetched by `gh api` to the scratchpad root for reading only.
