# PhysioTrust (HABS Team 30): start here

This is the single authoritative entry point for the jury-facing release on branch `research/arena-claude-20261205`.
It is a **draft for team review**: nothing here has been submitted, published or sent to organisers or mentors.
Where any older file disagrees with the files listed below, the files below and their receipts take precedence.

## Canonical files

| What | File | Built by |
|---|---|---|
| Paper (5 pages, 4 figures) | [PhysioTrust_paper_draft.pdf](../final/jury/paper/PhysioTrust_paper_draft.pdf) | [build_paper.py](../final/jury/paper/build_paper.py) |
| Slide deck (12 content + 6 backup slides) | [PhysioTrust_jury_deck.pptx](../final/jury/slides/PhysioTrust_jury_deck.pptx) ([PDF](../final/jury/slides/PhysioTrust_jury_deck.pdf)) | [build_deck.py](../final/jury/slides/build_deck.py) |
| Offline demo (single HTML file) | [index.html](../final/jury/demo/index.html) | [build_demo.py](../final/jury/demo/build_demo.py), tests [test_demo.py](../final/jury/demo/test_demo.py) |
| Narration (10 min + 5 min Q&A) and live-demo sequence | [NARRATION_AND_DEMO.md](../final/jury/NARRATION_AND_DEMO.md) | hand-written |
| Every number, with its source key | [FIGURE_VALUES.json](../final/jury/figures/FIGURE_VALUES.json), inputs and hashes [SOURCES.json](../final/jury/figures/SOURCES.json) | [make_figures.py](../final/jury/figures/make_figures.py) |
| Claims registry (campaign, evidence class, population, endpoint, comparator, value, uncertainty, revision, receipt, scorer, horizon, limits) | [CLAIMS.json](CLAIMS.json) | hand-written, machine-checked |
| Release verifier (fail-closed) | [verify_release.py](verify_release.py), tests [test_verify_release.py](test_verify_release.py) | — |
| Release manifest | [RELEASE_MANIFEST.sha256](RELEASE_MANIFEST.sha256) | [make_release_manifest.py](make_release_manifest.py) |
| Build instructions, tool versions, status | [README_BUILD.md](../final/jury/paper/README_BUILD.md) | — |
| Evidence index (narrative, per experiment) | [EVIDENCE_INDEX.md](../ascent/jury/EVIDENCE_INDEX.md) | — |
| Criteria matrix, team briefing, AI provenance | [CRITERIA_MATRIX.md](../final/jury/CRITERIA_MATRIX.md), [TEAM_BRIEFING.md](../final/jury/TEAM_BRIEFING.md), [AI_PROVENANCE.md](../final/jury/AI_PROVENANCE.md) | — |
| Value-of-information mathematics | [VOI_MATH.md](../final/jury/voi/VOI_MATH.md), [voi.py](../final/jury/voi/voi.py), tests [test_voi.py](../final/jury/voi/test_voi.py) | — |

## How to verify the release

From the repository root:

```
python -B research/arena/challenger_a/release/verify_release.py
python -B research/arena/challenger_a/release/make_release_manifest.py --check
python -B -m unittest research/arena/challenger_a/release/test_verify_release.py research/arena/challenger_a/final/jury/demo/test_demo.py
```

The verifier exits non-zero on any failure, including any check it cannot carry out (for example, if PyMuPDF is
missing it cannot read the PDFs, and the release fails).

## Two kinds of files: sanitized jury-facing outputs vs immutable provenance

- **Sanitized, jury-facing (rebuilt, covered by `RELEASE_MANIFEST.sha256`):** everything under `final/jury/` and
  `release/`. These are generated from committed aggregates, can be regenerated at any time, and contain no
  participant-level data, no raw signals, no credentials and no unmasked job identifiers (team-key prefixes are shown
  as `<TEAM_KEY>`). Their hashes change on every rebuild because PDF/PPTX embed build times.
- **Immutable provenance (never rebuilt or edited):** organiser receipts and their checksums
  (`e24c/mounted/`, `e27c/mounted/` with `SHA256SUMS.txt`), strict-scorer outputs (`e27c/SCORE_E27C.json`,
  `e24c/mounted/SCORE_E24C.json`), trusted-provenance records, the frozen protocols `physiotrust/FREEZE_E*.md`, and
  the ledger `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`. `CLAIMS.json` points at these files and the verifier re-reads
  each value from them. Some older committed provenance files contain key-prefixed job identifiers; they are left
  unrewritten as history and are not part of the jury-facing set.

## Superseded (historical, kept for provenance)

| File or package | Status |
|---|---|
| [ascent/jury/DEMO/index.html](../ascent/jury/DEMO/index.html) | **Superseded** by the demo above; carries a SUPERSEDED banner; its E26C and E27C statuses are out of date |
| [ascent/jury/](../ascent/jury/EVIDENCE_INDEX.md) Markdown files | Earlier package; each carries a status note pointing here |
| [ascent/jury/MANIFEST.sha256](../ascent/jury/MANIFEST.sha256) | Covers the `ascent` package only; it does **not** cover `final/jury`. Use `RELEASE_MANIFEST.sha256` |

## Status at this release (6 December 2026)

- **E27C:** executed once on the organiser mount and strict-scored; both frozen labels exclude a 1-pt gain
  (`same_horizon_physiology_gain_excluded`, `temporal_order_gain_excluded`). Computed on CPU; no CUDA use is claimed.
  Organiser permission for this December run was asserted by the owner and has not been seen by the agents; whether
  December results are eligible for judging is **unverified**.
- **E28C (evidence-use policy):** executed once on the organiser mount (run 47589365513, 6 December 2026) and
  strict-scored (`e28c/SCORE_E28C.json`: scored, scientific). Label `value_use_gain_excluded`: a nested learned
  policy for when to use physiology changed decision loss by −0.0005 [−0.0020, +0.0009] against history alone
  (margin 0.005). An outcome-aware oracle choosing between the same two predictions reached +0.0079, so the margin
  was not excluded by construction; the oracle reads outcomes, so this is not power or a learnable policy. Safety
  label `value_use_noninferior_to_T` (population average within −0.005, not an individual safety guarantee);
  acquire label `value_acquire_gain_excluded`. Regret decomposition and referee witnesses:
  [E28C_CLOSURE.md](../e28c_closure/E28C_CLOSURE.md). Decision record
  [PART_M_DECISION_E28C.md](../e28c/PART_M_DECISION_E28C.md). Same exposed population and owner-asserted permission
  as E27C; CPU only.
- **E29C (reference-integrity witnesses):** synthetic interventions only, committed; 2 of 28 frozen predictions
  were not met and are reported as such ([E29C_REPORT.md](../e29c/E29C_REPORT.md)). Post-hoc explanation of both
  mismatches and a non-identifiability witness: [E29C_FAILURE_ANALYSIS.md](../e29c/E29C_FAILURE_ANALYSIS.md).
- **Reference-stability envelope (theorem):** for the zero, normal, huber and laplace EB rules, the exact range of
  the personal correction when up to b support clips are deleted, attained by specific deletions
  (`physiotrust/reference_stability.py`, 16 tests). It bounds deletions, not replacements, and cannot see a coherent
  shift.
- **E30C (reference-stability gate on real held sessions):** executed once on the organiser mount (run 47598211449,
  6 December 2026) on exactly the E19 held sessions (109 sessions, 4,195 queries; query-key parity confirmed) and
  strict-scored (`e30c/SCORE_E30C.json`: scored, scientific). Real support residuals were perturbed synthetically.
  - **Spike:** under a 4-unit spike on one support clip, the envelope gate reduced the harm against the operational
    rule by 0.0113 [0.0096, 0.0133] (label `gate_reduces_spike_harm`).
  - **Clean support:** it cost 0.0017 [0.0006, 0.0028], inside the 0.005 margin (`gate_clean_noninferior`).
  - **Always trimming one clip did better under the spike**, by 0.0064 [0.0044, 0.0084]
    (`gate_noninferiority_to_robust_not_shown`).
  - **Detection:** the gate flagged only 23% of spiked coordinates (falsification prediction F1 not met).
  - **Coherent changes:** it was blind to a coherent shift, as the theorem predicts, and harmful under a ×3 gain
    change.
  - **Personal calibration on clean support:** it beat the population prior by 0.0338 [0.0247, 0.0434]
    equal-modality normalised MAE (1.0117 → 0.9780).
  - Same exposed population and owner-asserted permission as E27C; CPU only; post-deadline research, not a hand-in
    result. Decision record: [PART_M_DECISION_E30C.md](../e30c/PART_M_DECISION_E30C.md).
- All populations are exposed: results are explanatory, not independent confirmations. No ranking against other
  teams is claimed.
