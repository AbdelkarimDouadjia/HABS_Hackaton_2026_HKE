# Jury paper, figures and slides — build manifest (Workstream C1)

Draft for team review, built 5 December 2026. **Not submitted.** Nothing here was sent to organisers, mentors or any
external service. Scope: `final/jury/figures/`, `final/jury/paper/`, `final/jury/slides/`.

## Build (from `research/arena/challenger_a/final/jury/`)

```
python figures/make_figures.py      # reads committed JSON only -> fig1..fig4 (.png 300 dpi, .pdf, .svg), FIGURE_VALUES.json, SOURCES.json
python paper/build_paper.py         # FIGURE_VALUES.json -> HTML -> PDF (headless Edge) -> preview/page-N.png
python slides/build_deck.py         # FIGURE_VALUES.json -> PPTX (python-pptx) -> PDF (LibreOffice headless) -> preview/slide-NN.png
```

Run them in that order. Every number in the paper and the deck is formatted from `figures/FIGURE_VALUES.json`, which
records the source file and JSON key of each value. Backup slide B1 also reads the fold and bootstrap constants from
`physiotrust/e22_calibration.py` and `physiotrust/e24c_ordinal.py`. Fonts: figures use Noto Sans with a DejaVu Sans
fallback for ≥ and ≤; the paper uses Linux Libertine G and Noto Sans; the deck uses Cambria and Calibri.

## Tool versions used for this build

| Tool | Version |
|---|---|
| Python (isolated venv) | 3.12.1 |
| matplotlib | 3.10.8 |
| numpy | 2.5.5 |
| python-pptx | 1.0.2 |
| PyMuPDF (`pymupdf.__version__` as reported) | 2.2 |
| Pillow | 13.0.0 |
| Microsoft Edge (headless PDF) | 158.0.4370.45 |
| LibreOffice (headless PDF) | 26.8.3.1 |

## Inputs (SHA-256 of the bytes read; recorded by make_figures.py)

| Key | Path | SHA-256 | Tracked at HEAD |
|---|---|---|---|
| `evidence` | `physiotrust/evidence.json` | `efdf35ab8b34f764daa3d44614a544742e8fa9a442692e99fbd72c2785c6a6f8` | True |
| `ledger_main` | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json` | `d2f26b41a94608a7d04448a404a7f9f03d9af190a9eb51577bced1efc3c57b2d` | True |
| `e22` | `research/arena/challenger_a/E22_RESULTS.json` | `adaeee5216fee09d6a4ed981806469e174bfaf940e3de92eea66ba13e04db8f1` | True |
| `e23c_L` | `research/arena/challenger_a/e23c/E23C_PART_L_RESULTS.json` | `49d789c285e8588ab5e3b38f436831a792f16be05164f9bc083b8284239b493b` | True |
| `e23c_M` | `research/arena/challenger_a/e23c/E23C_PART_M_RESULTS.json` | `a13726f0fd899cfe12db2df8a51cecfc501df273d0dc45f87a58650159c217b1` | True |
| `e24c_L` | `research/arena/challenger_a/e24c/E24C_PART_L_RESULTS.json` | `e052e0a72ae4db62ae09eda9c6623a43cf5f3c56b1c4fa3ca88e98a32a7cf120` | True |
| `e24c_M` | `research/arena/challenger_a/e24c/mounted/physiotrust_e24c_study.json` | `1f68f4970990a7af4e703355ce22594d9287a11d69e3450f3cc9fd73b6ea56c2` | True |
| `e24c_M_score` | `research/arena/challenger_a/e24c/mounted/SCORE_E24C.json` | `b878e0b2e74e7db12d63112b3e354061c981d692e86f47f797803c3a4a739213` | True |
| `e25c_L` | `research/arena/challenger_a/e25c/E25C_PART_L_RESULTS.json` | `8f3a2d109831f538b08f50e074143dce30646f7b64017f23ac05f9e57a00b80c` | True |
| `math` | `research/arena/challenger_a/ascent/math/DECISION_MATH_RESULTS.json` | `e46b5bb18bc3e39ae65162c9fc8293d59e58589b3eba079285f6567a540bf99f` | True |
| `duration` | `research/arena/challenger_a/final/feasibility/DURATION_AUDIT_E26.json` | `54baf802106fbe95437cc90aab8e5203a5b63262af258d83314bf5d0101b1f00` | True |
| `e27c` | `research/arena/challenger_a/e27c/E27C_RESULTS_FOR_JURY.json` | `absent (optional)` | None |

Code and protocol files read for text:

| Path | SHA-256 |
|---|---|
| `physiotrust/e22_calibration.py` | `7882cff488b3dd2e97b418dc7fa3088b560fe7f655b61e258d418c708d374fbd` |
| `physiotrust/e24c_ordinal.py` | `dfde78a943939c8fcd80e98d5e60cbad539f1cdf74cce589841ea0450724fd9c` |
| `physiotrust/FREEZE_E27C.md` | `bfe2b1b2e9eabf6f61523993ec6f583b5d518bfdf5ab918d860dcaabd6930aa4` |

## Outputs (SHA-256 at the time of writing)

| File | SHA-256 |
|---|---|
| `figures/fig1_measurement_assurance.pdf` | `d8244fae8cf060f788747ee0187f5ac06aa9d6ffab9d5a2ce38ababf76cea3ca` |
| `figures/fig1_measurement_assurance.png` | `d986bad6eed5019db6bf020bda7ba9bbceebb5ddebec2b22d3707be6b46ae32f` |
| `figures/fig1_measurement_assurance.svg` | `d25d40b6cd21c18db185bf2077eca66f6f57896f1b8ea444011f77ab5f31ab06` |
| `figures/fig2_individuality.pdf` | `edd9415cd66e7fae7e81845e6c51026de58cf005b393f1b8ecd22627ab0540b2` |
| `figures/fig2_individuality.png` | `8c937a01eafd461740110a3795a95ec7eb345876e1d3533210a09ca0ce43850c` |
| `figures/fig2_individuality.svg` | `af7a47450a7773e43bf6f0641a6d17ab0aae39395942d204dd2c01f88fc45da8` |
| `figures/fig3_incremental_value.pdf` | `a392d55d99199e45faca5bf6913e38e2071fedb0e48aff8ed189a2a001adcf8b` |
| `figures/fig3_incremental_value.png` | `bc1d22520a450b8ad1a1110563b95202530df958ddf010cbd3a44af318c53181` |
| `figures/fig3_incremental_value.svg` | `d18858fb29a80b897684ffef201192b65bc3c80f7dbeeb792dbca3905cb438fb` |
| `figures/fig4_evidence_sufficiency.pdf` | `230139463466ef092257195fcb0a9f7404d85d55f90028534252895cf217bf3a` |
| `figures/fig4_evidence_sufficiency.png` | `fdb124b1ccbb289ce0dc9348c9d49226cc1a877afd21384bf5da25f6a3763c42` |
| `figures/fig4_evidence_sufficiency.svg` | `5199e651a8f2103d4aa4d1795a1e68c56c084be877e7232a0c2ae54bf096b73f` |
| `figures/FIGURE_VALUES.json` | `c47257ff3d4833810462ad580bab8546fd67a69b53035503328187c06940ca36` |
| `figures/make_figures.py` | `22f2ef49c1cfedf9c85f67232f4a9c7f8d4d46559c26eae372aa18c39e7a1c7a` |
| `figures/SOURCES.json` | `1d5f93a14430fcc457cfc7bc252fef33490421d2dc6aec98455a3bd60472288f` |
| `paper/build_paper.py` | `97a0e91f054c14e50a3258d0477dcebfebdd267651d3000afd1c94101b835485` |
| `paper/PhysioTrust_paper_draft.html` | `6c863de32c186d15fc4900b874ec8dae01fe5b81d8bfb9d3c3e8adf8d6d7b0dd` |
| `paper/PhysioTrust_paper_draft.pdf` | `aec69e0e6c017ab04a491c080b9179d6b790360446c9957ed58c7627b8293fc3` |
| `paper/preview/page-1.png` | `d8a9601851b99431e04c3bc8a69e6930f3167ecc9eca10d586b25300b16ae92a` |
| `paper/preview/page-2.png` | `5846505e69dd38f3bd5c4dc62873eba88820e213b774b8abb7db0e968217bf2d` |
| `paper/preview/page-3.png` | `dd4de6d0566831e65480bd901a13d53c2d6ad9c0f62a817e8b30eb04157ac9d8` |
| `paper/preview/page-4.png` | `37232a5a6cbe8fccd8b982dfbcacf91e76b8fb3b8533d8cb439d4b48b5af6f53` |
| `paper/preview/page-5.png` | `4df8a51065a0d186208de78bc7105448e7f22bb74de8a04c51f56f3ef5c03de5` |
| `slides/build_deck.py` | `d8388cd4ba262bba98d77176661a8174382a6db215cab021883c24a6f8cba303` |
| `slides/PhysioTrust_jury_deck.pdf` | `8b47fd7328bfcb4f990041a7dee0a7adf6e8a425e9a296c433378b8707572b16` |
| `slides/PhysioTrust_jury_deck.pptx` | `1a74504805b9a70c41a01776d651dd03f8862d3f61bfc7fdb948419fdf98e3cb` |
| `slides/preview/slide-01.png` | `674464817045de375944f4c2951bb02f8942afd79ae7cc21e9b0e6a3c299e66c` |
| `slides/preview/slide-02.png` | `566500321af6aa91ffac2040929e178d7c99fcfb16f2586547e04baa03fe3630` |
| `slides/preview/slide-03.png` | `a14028cecea7571f15c5050c6f506e9e35acc31623d93fff27c5fac5a2354e0c` |
| `slides/preview/slide-04.png` | `e6eb29c8c0c896f953555f38a816506014f7c3fc48f39eb793d0d943d4bd4d1a` |
| `slides/preview/slide-05.png` | `d7b7e6e59f6d33fb2894b142e6f09d27bf292bd5e36e829fb823d1e7564a0601` |
| `slides/preview/slide-06.png` | `7a705d51e9153fe0d373407e2696ef0da690b74aac4afaa73f5114e7493af072` |
| `slides/preview/slide-07.png` | `8c24062910ad7faa5dc0323ee88e2621a4f219963526ea78cb2ec6b661bf4013` |
| `slides/preview/slide-08.png` | `8c162f149d6b43dfadad311730b628f46ae9cb5994e9a30accc2c28ec3132e90` |
| `slides/preview/slide-09.png` | `7f9cf935ae107c24f80bb32b4eb8e877f465f64ae560cc2242f518ddde3d10d2` |
| `slides/preview/slide-10.png` | `a0f9a57da23463a86a3c578210f0b5c06216b252e00b0d0f3142d268f1327446` |
| `slides/preview/slide-11.png` | `0d893738dde21625217382a5508492c5daf8ba822f1f149de3e93306926265a0` |
| `slides/preview/slide-12.png` | `e0cf0d28ce2479a4ddf11817bdcd26757adfc8da892c68d665438757ad9e1476` |
| `slides/preview/slide-13.png` | `1e476ba1a6994d85b34316197ec571fa47558a288dddb23f82b4182b00d33107` |
| `slides/preview/slide-14.png` | `d2e7afaccce83aca6f80d8d9300229628db2a1b619136593f3ac9c23795c586f` |
| `slides/preview/slide-15.png` | `6d4871e876ecea1b279acf8d09c09fe968a0cfb0e23806fa0155b04a750e4fb6` |
| `slides/preview/slide-16.png` | `d4dc6ad9b0c4d455d1c99dbce836ece7e039a1179ae89f45cd6828b43b22da9b` |
| `slides/preview/slide-17.png` | `bc4c39fb8ab829d41cd0b03f8e2749bd733011c806a33c05a170e78385fff15d` |

The PDF and PPTX bytes embed build timestamps, so rebuilt files will have different hashes even when their content
is the same. Compare `FIGURE_VALUES.json` and the rendered previews instead.

## Status and pending items

- **E27C: frozen, not executed.** Its protocol is `physiotrust/FREEZE_E27C.md` (commit 898ceeb). No E27C result
  exists, and none appears in the paper, the figures or the deck. If
  `research/arena/challenger_a/e27c/E27C_RESULTS_FOR_JURY.json` appears, rebuilding all three shows its label and
  contrasts as given. Otherwise every E27C element shows "frozen, not executed" / "pending".
- **E26C is infeasible:** 0 of 4,941 aligned trials last 12 s or more (`final/feasibility/DURATION_AUDIT_E26.json`).
- **Visual QA:** all 5 paper pages and all 17 slide previews (12 content slides, 5 backups) were rendered and
  inspected. Slide count is our choice, not an official requirement.
- **Not done:** the skill's `validate.py` could not load its XML schemas in this environment, so it reported the
  same schema-load error on every part, including untouched template parts. The deck opens in python-pptx and
  LibreOffice; it has not been opened in Microsoft PowerPoint.
- Bibliographic details in the paper still need to be cross-checked against
  `final/competitors/LITERATURE_VERIFIED.md`. The author list, order and speaking roles are for the team to decide.
- E14 is used only qualitatively. E19 Stage C has no confidence interval in the ledger, and is labelled exploratory
  wherever it appears.
