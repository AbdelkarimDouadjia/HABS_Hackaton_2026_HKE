# AI provenance and disclosure

**Why this file exists:** the Hackathon Guide asks teams to explain "where AI helped or could not be relied on". This
file records which AI tools were used, what they did, how their output was checked, and which decisions are reserved
for humans. It states only what the repository shows. It does not describe any person's contribution: the team
writes that section (§5) and decides authorship.

Written 2026-12-05 by an AI agent (Claude Code), from `git` metadata and committed files on branch
`research/arena-claude-20261205` (HEAD `727a7b4` at the time of writing).

## 1. Tools, and the evidence that each was used

| Tool | Role | Evidence in the repository |
|---|---|---|
| **Claude Code** (Anthropic; model recorded in trailers as "Claude Opus 5.5") | Code, tests, analyses, freezes, audits, documents, the VoI module and the offline demo | branches `research/claude-h100-*` (3), `docs/claude-handoff-20261123`, `research/apex-claude-response-20261129`, `research/arena-claude-20261205`; 52 commits carry a `Co-Authored-By` trailer naming the model (§3) |
| **`habs-evidence-auditor`** (a read-only Claude Code subagent; tools Read, Grep, Glob only) | Independent checks of claims, leakage and provenance before a result is accepted | definition in the main checkout `.claude/agents/habs-evidence-auditor.md` (not committed); audit records `e24c/AUDIT_E24C.md`, `e25c/PART_L_DECISION_E25C.md` (round 1 verdict NOT_GRANTED, then resolved) |
| **Claude Code forks** (parallel workstreams of one session, 2026-12-05) | Paper and figures; jury package (this file, VoI, demo, matrix, briefing); competitor ledger | `final/jury/`, `final/competitors/`; no separate commits yet |
| **Cursor** (historical) | Earlier research branches | 11 branches named `cursor/…` (for example `cursor/jury-ship-package-72d5`) |
| **OpenAI Codex** (historical) | Earlier research branches | worktrees under `C:/Users/pc/.codex/worktrees/` (5) and branch `research/codex-eda-transfer-20261124` |

The tool attribution for Cursor and Codex rests only on branch and worktree names. Which model each used, and which
committed content each produced, is not recorded in the repository.

A second challenger branch exists for the internal comparison. Its content was not inspected for this file, by rule.

## 2. What AI did, and how its output was checked

AI agents wrote most of the code, tests and text in `research/arena/challenger_a/` and `physiotrust/`. No AI output was
accepted as evidence on the agent's word alone. The checks were:

1. **Unit tests** written before or with the code (for example 16 tests in `final/jury/voi/test_voi.py`; 9 in
   `ascent/math/test_decision_math.py`).
2. **Freezes before outcomes:** protocols, labels and decision rules were committed before any result was produced.
3. **Strict scorers** in `physiotrust/verify/` that recompute the decision from the receipt and check its hashes and
   provenance (for example E24C: status `scored`, trusted provenance, `e24c/mounted/`).
4. **Independent read-only audits** by a separate agent with no write access.
5. **Outcome-blind data checks** of real data before running a design (the E26 duration audit).

The mistakes these checks caught are listed in `TEAM_BRIEFING.md` §5, with how each was found. They include two
overclaims in wording, a hash mismatch caused by line endings, a temporal design built on unrealistic synthetic
clip durations, and a filter bug.

**DOMINION work, 6 December 2026 (Claude, challenger A).** AI helped: regret and break-even analysis of the E30C
receipt, proofs and executable witnesses (`dominion/MATHEMATICS.md`), the frozen E31C candidate with a strict scorer,
the latency benchmark and the demo panel. AI failed, and checks caught it: (1) an agent-written theorem summary said
the deletion envelope "cannot see" a coherent shift; a referee counterexample (width 0 → 1/18) refuted it, and the
docstring, a misnamed test, the decision record and every jury file were corrected; (2) an exact linear program for
E31C weights would not finish (> 600 s) and was replaced by a deterministic grid; (3) a tie tolerance made the E31C
mixture's training objective worse than its own nested sub-model until a nesting test caught it; (4) an edit
converted a file's line endings and produced a 1,951-line diff, reverted before commit; (5) a status command twice
showed the team identifier unmasked inside the agent session (not written anywhere).

**LEVIATHAN work, 6 December 2026 (Claude, challenger A; post-deadline release B).**

*AI helped with:*

- bounded-personalization proofs T1–T8 and their witnesses (`leviathan/LEVIATHAN_MATHEMATICS.md`);
- two hardenings of the E31C scorer (`score_e31c/3`, then `/4`);
- an optimiser certificate;
- the frozen E32A successor design and engine;
- a latency and causality study;
- the safety-frontier demo panel;
- the defense, criteria and design notes (`leviathan/LEVIATHAN_DEFENSE.md`, `LEVIATHAN_CRITERIA.md`,
  `HABS_DESIGN_RECOMMENDATION.md`).

*AI failed, and the checks caught it:*

1. An independent AI reviewer showed that `/3` still scored impossible receipts.
   - `/4` addresses V3-01…07 and V3-09; the plausible-value case D07 stays accepted, by a documented choice.
   - V3-08, which was over-strict, became a disclosure for the owner to decide.
   - A further independent review of `/4` returned GO_WITH_FIXES: 3 MINOR gaps, 4 of 74 new attacks fail open
     (`leviathan/acceptance_v4/`).
2. A fixed pooling price over-fitted. Synthetic train/test operating characteristics caught it before the freeze.
3. A dense exact linear program needed about 5 GiB (agent-reported). It was rebuilt as a sparse problem.
4. Wrong statements were made and corrected:
   - "five of six" problems converged (correct: six of eight);
   - a demo text said a bound was attained when it was not;
   - display rounding showed a value above its own bound.
5. An archived review contained a machine-specific path. It was redacted before commit.
6. An independent evidence audit of the LEVIATHAN defense, criteria and design notes found 3 major and 18 minor
   errors, including:
   - a wrong release label;
   - an unverified basis for which commit is release A;
   - a false "exactly the E32A arms" claim.

   They were corrected before commit.

**Confidentiality incident:** a template identifier was masked. No further detail is recorded here, by design.

## 3. Git authorship and trailers

- Commits on this branch are authored under team members' Git accounts. The author field records who made the
  commit, not who or what wrote the content. Git authorship was not altered.
- **52 commits** carry a `Co-Authored-By: Claude Opus 5.5` trailer: 4 dated 2026-11-23, 2 dated 2026-11-24, 33 dated
  2026-12-05 and 13 dated 2026-12-06 (`git log --format='%(trailers:key=Co-Authored-By,valueonly)'`, counted
  6 December 2026 at `42ab32d`; an earlier count of 35 was made before later commits).
- Other commits were also made with AI assistance and carry no trailer. **The absence of a trailer does not mean a
  commit was written without AI.** This file is the disclosure for those commits.
- Later instructions asked agents not to add optional automated trailers or promotional footers. Existing trailers
  were kept: history was not rewritten and nothing was force-pushed.
- From `42ab32d` (6 December 2026) the owner asked for no optional automated trailer. Project-local, git-ignored
  settings (`.claude/settings.local.json`: `"attribution": {"commit": "", "pr": ""}`) implement this. Commits from
  then on are still AI-assisted; this file remains the disclosure.
- **Re-checked on 6 December 2026 (LEVIATHAN §32).**
  - Claude Code version: 2.1.332 (`claude --version`).
  - Both local checkouts set `attribution` to empty strings; the research worktree also sets `sessionUrl: false`.
  - The settings files are git-ignored through the user's global ignore file.
  - The 4 commits from `42ab32d` to `42708e0` carry no trailer (`git log 42ab32d..42708e0 --format='%(trailers:key=Co-Authored-By,valueonly)'` prints nothing).
  - The history still holds 52 trailers, unchanged.
  - No history was rewritten.

## 4. Decisions reserved for humans

The project rules (`AGENTS.md`) require fresh, scope-specific owner approval for each of these. Agents prepare
requests and stop:

- GPU or workflow dispatch on the organizer infrastructure (dispatch requests such as
  `e24c/DISPATCH_REQUEST_E24C.md`);
- push, merge or any change to the shared repository;
- the official submission;
- any communication with organizers or mentors;
- authorship, work allocation and speaking roles.

Agents may not use the protected C1 reserve for selection, open masked organizer targets, export participant-level
data, or print credentials.

## 5. Human contributions (to be written by the team)

*This section is intentionally empty. The team writes it and approves it. An AI agent must not fill it in.*

- Authorship and order:
- Who decided the research question:
- Who approved each dispatch and freeze:
- Who reviewed the paper, slides and recording:
- Speaking roles at the Grand Final:
