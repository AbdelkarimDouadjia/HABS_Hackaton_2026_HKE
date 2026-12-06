# Reproduce the jury evidence from committed aggregates

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

All commands run from the repository root (the worktree `F:/HABS_Competition_Sprint_2026/arena-claude`, branch
`research/arena-claude-20261205`). They read committed aggregate files only: no participant data and no network.

## Environment (queried 2026-12-05)

| Item | Value |
|---|---|
| Interpreter | `F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe` |
| Python | 3.12.1 |
| numpy | 2.4.6 |
| pandas | 3.0.1 |
| scipy | 1.17.1 |
| matplotlib | 3.10.8 |
| scikit-learn | 1.9.1 |
| OS | Windows 11; Git Bash for `sha256sum` |

The organizer runtime is a Python 3.11 container (secondary source: `DISPATCH_AUTHORIZATION_AUDIT.md` §4). Local
versions differ from it.

```bash
PY=F:/Hackathon_Habs/HABS_Hackaton_2026_HKE/.venv/Scripts/python.exe
```

## 1. Verify the organizer-mounted E24C Part M bundle

```bash
(cd research/arena/challenger_a/e24c/mounted && sha256sum -c SHA256SUMS.txt)
M=research/arena/challenger_a/e24c/mounted
$PY -B research/arena/challenger_a/e24c/p0_audit/verify_bundle_e24c.py $M
$PY -B -m physiotrust.verify.score_e24c $M/physiotrust_e24c_study.json --sums $M/SHA256SUMS.txt \
    --revision 82b8c49958431dd6eae731c77facd6dc1201f456 --provenance $M/TRUSTED_PROVENANCE_E24C.json
```

**Executed 2026-12-05 in this jury pass:**

- `sha256sum -c` reported both files OK.
- The bundle verifier returned `status: verified` with no problems. The actual scored population was 203 IDs, 252
  videos, 84 themes, 322 sessions and 202,996 pairs.
- The strict scorer **exited 0**. Its output was **identical** (dict equality) to the committed `SCORE_E24C.json`:
  status `scored`, label `physiology_ordering_meaningful_gain_excluded`, trusted provenance true.

## 2. Regenerate the figures

```bash
$PY -B research/arena/challenger_a/omega/make_omega_figure.py   # writes omega/OMEGA_figure.png
$PY -B research/arena/challenger_a/e24c/make_figure.py          # writes e24c/E24C_figure.png
```

**What was executed here:** both scripts were run on copies of their inputs in a scratch mirror, so the committed
PNGs were not overwritten. Both exited 0.

**Byte identity:** PNG bytes can differ across matplotlib versions. The aggregate inputs are the evidence, not the
PNG bytes.

**E23C figure:** no generator for `e23c/E23C_figure.png` was found in the tree. It is listed as an artifact only.

## 3. Re-run the E25C invariance and fixture tests (synthetic data, about 8 minutes)

```bash
$PY -B -m unittest research.arena.challenger_a.e25c.test_e25c -v
```

**Last recorded run:** 12 tests, OK, exit 0 (470.6 s; run by the main agent on code identical to `66a4ec8`).

**Not re-run in this jury pass.**

## 4. Real-data reruns (restricted inputs; owner environment only)

These need the organizer labels files, which are restricted and are not in Git.

**E25C Part L:** the exact command and input sha256 values are in `research/arena/challenger_a/e25c/RUN_PART_L_E25C.txt`
and in `E25C_PART_L_RESULTS.json` under `inputs_sha256`. The run took 3,543 s on local CPU.

**E24C Part L:** see `research/arena/challenger_a/e24c/RUN_PART_L.txt` and `research/arena/challenger_a/REPRODUCTION.md`.

**Mounted parts:** these require an organizer job. They are not reproducible locally. Use step 1 to verify the
receipts instead.

## 5. Open the evidence demonstration

Open `research/arena/challenger_a/ascent/jury/DEMO/index.html` in any modern browser.

- It is self-contained, with no network requests. All data is in `script#evidence`.
- It was checked on 2026-12-05 with headless Edge at 1280 px, served from a local loopback server: all 10 charts and
  5 provenance tables rendered.

## 6. Check the jury manifest

```bash
$PY -B research/arena/challenger_a/ascent/jury/make_manifest.py --check
```

**How the hashes are computed:**

- **Text files:** sha256 over **LF-normalised bytes** (CRLF → LF), so Windows checkouts verify.
- **Binary files** (`.png`, `.pdf`): sha256 over raw bytes.

To regenerate the manifest after an intentional change, run the same command without `--check`.
