# Jury paper, figures, slides and demo: how to build them

Draft for team review. **Not submitted.** Nothing here was sent to organisers, mentors or any external service.
The authoritative entry point for the whole release is `research/arena/challenger_a/release/START_HERE.md`.

## Build (from `research/arena/challenger_a/final/jury/`)

```
python figures/make_figures.py      # committed JSON only -> fig1..fig4 (.png 300 dpi, .pdf, .svg), FIGURE_VALUES.json, SOURCES.json
python -B ../../leviathan/figures/make_key_figures.py   # -> figures/figK2_*, figK3_*, figK_paper_panel (paper Fig. 5)
python paper/build_paper.py         # FIGURE_VALUES.json -> HTML -> PDF (headless Edge) -> preview/page-N.png
python slides/build_deck.py         # FIGURE_VALUES.json -> PPTX (python-pptx) -> PDF (LibreOffice headless) -> preview/slide-NN.png
python -B demo/build_demo.py        # committed JSON only -> demo/index.html (single offline file)
```

Run them in that order, then refresh and check the release manifest and claims (from the repository root):

```
python -B research/arena/challenger_a/release/make_release_manifest.py
python -B research/arena/challenger_a/release/verify_release.py
```

Every number in the paper and the deck is formatted from `figures/FIGURE_VALUES.json`, which records the source file
and JSON key of each value. Backup slide B1 also reads the fold and bootstrap constants from
`physiotrust/e22_calibration.py` and `physiotrust/e24c_ordinal.py`. The demo reads its sources directly and embeds
each source's path and LF-normalised SHA-256. Fonts: figures use Noto Sans with a DejaVu Sans fallback for ≥ and ≤;
the paper uses Linux Libertine G and Noto Sans; the deck uses Cambria and Calibri.

## Hashes

- **Inputs:** `figures/SOURCES.json` records the SHA-256 of every input file at build time and whether it is tracked
  at HEAD. Optional inputs (`e27c/…`, `e28c/E28C_RESULTS_FOR_JURY.json`, `e29c/E29C_SUMMARY.json`) are marked
  `present: false` when absent, and the paper, deck and demo then say "not yet run".
- **Outputs:** `release/RELEASE_MANIFEST.sha256` (LF-normalised for text, raw bytes for binaries), checked by
  `make_release_manifest.py --check`. Hashes are no longer copied into this file, because copies go stale.
- The PDF and PPTX bytes embed build timestamps, so a rebuild changes their hashes even when content is unchanged.
  Compare `FIGURE_VALUES.json` and the rendered previews instead, then regenerate the manifest.

## Tool versions used for this build

| Tool | Version |
|---|---|
| Python (isolated venv) | 3.12.1 |
| matplotlib | 3.10.8 |
| numpy | 2.5.5 |
| python-pptx | 1.0.2 |
| PyMuPDF (`pymupdf.__version__` as reported) | 2.2 |
| Pillow | 13.0.0 |
| lxml (venv / system) | 6.2.1 / 6.0.2 |
| Microsoft Edge (headless PDF) | 158.0.4370.45 |
| LibreOffice (headless PDF) | 26.8.3.1 |

## Status at this build (5 December 2026; key figures added 6 December 2026)

- **Key figures (6 December 2026, post-deadline):** paper Figure 5 (`figK_paper_panel`: E30C modality gain, measured; budget guarantee, mathematical) and deck slide 10 (`figK3_bounded_personalization`: mathematical plus synthetic) and backup B8 (`figK2_modality_robustness`: measured). E32A is frozen and not run. All 5 paper pages and slides 10 and B8 were re-rendered and inspected; the paper stays at 5 pages.
- **E27C: executed once on the organiser mount and strict-scored** (`score_e27c/1`: scored, decision class
  scientific, no problems). Labels: `same_horizon_physiology_gain_excluded` (P vs T, full population) and
  `temporal_order_gain_excluded` (P vs O, both clips usable). The paper, deck slide 8, Fig. 3a and the demo show the
  contrasts from `e27c/E27C_RESULTS_FOR_JURY.json` and the decision accounting from the receipt
  `e27c/mounted/physiotrust_e27c_study.json` (aggregates only). Computation ran on CPU; no CUDA use is claimed.
- **E26C is infeasible:** 0 of 4,941 aligned trials last 12 s or more (`final/feasibility/DURATION_AUDIT_E26.json`).
- **E28C / E29C:** read only if their files exist; never typed by hand. At this build E28C was absent ("not yet run").
  E29C's summary was present but written by a parallel worker and not yet committed; rebuild after it is final.
- **Visual QA:** all 5 paper pages and slides 8 and 11 were re-rendered and inspected after this build's changes.
  Paper length is 5 pages (organiser guide: 2–5 pages plus at least two figures).
- **PPTX validator (diagnosed):** the earlier report that the skill's `validate.py` could not load its XML schemas
  did not reproduce. On the rebuilt deck, the current marketplace copy and all three cached copies of the skill's
  validator report "All validations PASSED" (56 parts schema-valid, 49 parts without a schema, content types,
  relationships and slide-layout checks passed), both under system Python 3.12.1 (lxml 6.0.2, defusedxml 0.7.1) and
  under the jury venv (lxml 6.2.1) with defusedxml added to the path. The jury venv itself lacks `defusedxml`, which
  makes the validator fail at import; the earlier failure was an environment problem, not a deck defect, and no deck
  change was needed for it. The deck has still not been opened in Microsoft PowerPoint.
- **Bibliography:** every reference [1]–[10] is now cited in the text. DOIs and arXiv IDs are checked for form by the
  release verifier; verification status of each entry is in `final/competitors/LITERATURE_VERIFIED.md` ([1], [3] and
  [4] are cited from knowledge and were not checked online). LTT (arXiv:2110.01052), RCPS (arXiv:2101.02703) and
  Geifman & El-Yaniv (arXiv:1705.08500) are not cited in this draft because no E28C result uses them yet and they are
  not in the verified-literature file.
- E14 is used only qualitatively. E19 Stage C has no confidence interval in the ledger and is labelled exploratory
  wherever it appears. The author list, order and speaking roles are for the team to decide.
