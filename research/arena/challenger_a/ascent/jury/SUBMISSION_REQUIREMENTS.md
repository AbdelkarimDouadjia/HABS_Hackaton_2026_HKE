# Submission requirements and judging criteria: what is verifiable from local files

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

**Status:** read-only recovery, 2026-12-05. No web research was done here; the ledger worker covers that in
`ascent/ledger/`. Nothing has been submitted.

## Verification labels

| Label | Meaning |
|---|---|
| **VERIFIED-DOC** | Read this session in an organizer document, with its location cited |
| **SECONDARY** | Stated in a committed team document whose primary source was not re-read here |
| **UNVERIFIED** | Not found in any primary source |

## Sources read

| Source | Location | sha256 (first 16 hex) | Provenance |
|---|---|---|---|
| Hackathon Guide | `docs/Hackathon_Guidelines.pdf` (in the repo since the initial template commit `b1e2452`, 2026-11-03) | `70516ef69f875ae0` | Organizer template document |
| Kick-off deck | `C:/Users/pc/Desktop/Hackathon_Habs/kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf` (local, not in the repo) | `31df06721247bc7d` | Organizer kick-off slides, 2 Nov 2026 |

## 1. Deliverables (VERIFIED-DOC: Hackathon Guide, "How we evaluate")

The guide lists three deliverables: (1) the GitHub repo, (2) a recorded PowerPoint presentation and (3) a written
summary.

| Deliverable | Requirement (paraphrased from the guide) | Our draft |
|---|---|---|
| GitHub repository | Well documented, readable and reproducible. Example scripts that replicate the most important findings. "The less code the better." Document the environment. Provide 1–2 impactful READMEs or notebooks | `REPRODUCE.md`, `MANIFEST.sha256`. The repo-level README update is an owner decision |
| Recorded PowerPoint presentation | Results, *and* how we got there: confusions, what took longer, where AI helped or could not be relied on, our biggest learning, and 4 more weeks | `PRESENTATION_NARRATIVE.md` (10 slides plus 4 backup; B1 answers the process questions) |
| Summary (PDF research paper) | Abstract, Introduction, Methods (exact), Results, Discussion; **2–5 pages** plus **at least two figures** | `PAPER_OUTLINE.md` |

**Not stated in the guide (UNVERIFIED):** a length limit for the presentation, a file-naming convention and the
submission channel.

## 2. Judging criteria

### 2a. Hackathon Guide, "Selecting the winner" (VERIFIED-DOC)

The guide says the jury values a focused question, sound methods, conclusions backed by evidence, useful learning,
reproducibility and clear communication. It adds that a well-supported negative result can be as strong as a
successful model, and that model scores are compared only when tasks and baselines are comparable.

| Criterion | Weight | What judges look for (paraphrased) |
|---|---|---|
| Research question and scope | 15% | A clear, focused question fitting the data and time |
| Method and evidence | 35% | Appropriate comparisons and baselines; conclusions supported by results |
| Insight and learning | 25% | A useful finding, pipeline or limitation others can learn from |
| Reproducibility and communication | 25% | Enough documentation and code to follow or reproduce the main result; a clear explanation of the question, approach, findings and limitations |

The historical internal grid (35 / 25 / 25 / 15) **matches** this organizer document.

### 2b. Kick-off deck, "Evaluation: what will matter" (VERIFIED-DOC)

The deck lists six criteria:

1. Relevance
2. Innovation
3. Technical Quality
4. Feasibility
5. Presentation
6. Quality of answers / project mastery

It also states that "10 finalist teams will be selected by the mentors".

The deck gives **no weights**. How 2a and 2b combine (the written-research grid versus finalist selection or the
final) is **UNVERIFIED**.

## 3. Timeline (VERIFIED-DOC: kick-off deck, "What happens next?")

| Date | Event |
|---|---|
| 2 Nov | Kick-off |
| 3–30 Nov | Build, test, iterate |
| **30 Nov** | **Final submission** |
| 10 Dec | 10 finalist teams announced |
| 14 Dec | Grand Final: pitches to the jury |

The deck also states: "The hackathon ends on 30 November."

**The time of day:** "30 Nov 2026, 22:00 Paris" appears only in `AGENTS.md` and
`DISPATCH_AUTHORIZATION_AUDIT.md:55` (SECONDARY). The hour is UNVERIFIED in a primary organizer source.

**The owner's 6 Dec sprint target** is an internal target, **not** an official extension (`AGENTS.md`; mission
text).

## 4. Execution constraints (SECONDARY: `DISPATCH_AUTHORIZATION_AUDIT.md` §4, citing `habs-hack` source)

| Constraint | Value |
|---|---|
| Running GPU jobs per team | 1 |
| Jobs queued per team | 10 |
| Quota per team | 40.0 GPU-hours |
| Maximum time per job | 1 h. The guide also states "Jobs can run for up to one hour" (VERIFIED-DOC) |
| Maximum source tarball | 256 MB |
| Runtime | Python 3.11 container |

**Quota use** at the last recorded `habs status`: 2.0 of 40 GPU-hours (`e24c/mounted/RUN_RECORD_E24C.txt`).

**The key binding:** the guide warns not to rename or move the repository, because "the key is linked to its
address" (VERIFIED-DOC, "How to get started", step 2). The repository was transferred. Organizer confirmation of the
key binding is recorded only in team documents (SECONDARY).

## 5. Open eligibility questions (owner action; not resolved by any local document)

1. **Post-deadline runs:** do runs after 30 Nov (E22–E25C and any E26C) count for judging? No written organizer
   statement was found (`e24c/DISPATCH_REQUEST_E24C.md`; `e24c/mounted/PART_M_DECISION.md`).
2. **Submission status:** what was actually submitted on 30 Nov, and can it still be amended? There is no record
   here.
3. **Finalist status:** is Team 30 a finalist? Finalists are announced on 10 Dec, so this is not yet knowable.
4. **Final format:** the pitch length and format for the 14 Dec final are UNVERIFIED.
