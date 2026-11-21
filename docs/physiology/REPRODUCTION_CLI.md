# Reproduce the reserved C1 physiology study

Run these PowerShell commands from the isolated repository root with Python 3.12. Set `$Archive`, `$Development` and `$Labels` to your existing authorized local paths. Set `$Out` to a writable review directory. The runner reads inputs in place and emits aggregate JSON only.

```powershell
py -3.12 -m venv .venv-review
$Python = '.\.venv-review\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $Python -m pip install -r research/physiology/requirements.txt
& $Python -m pip check
& $Python -B -m unittest -v test_reference research.physiology.test_protocol
& $Python -B -m research.physiology smoke
& $Python -B -m research.physiology reproduce --mode statistics --archive $Archive --out "$Out/statistics.json"
& $Python -B -m research.physiology reproduce --mode predictions --archive $Archive --development $Development --labels $Labels --out "$Out/predictions.json"
& $Python -B -m research.physiology figures --result "$Out/predictions.json" --output-dir "$Out/figures"
```

The file `predictions.json` is an aggregate receipt for prediction reconstruction. Per-query predictions and losses stay in memory.

| Path | Required inputs and provenance |
| --- | --- |
| `--archive`, original independent confirmation | Both modes require `CONFIRMATION_FREEZE.json` for roles and pinned release, `TRAINED_MODEL_FREEZE.json` for the original fit and weights, `SCORING_COVERAGE.json` for original source/query keys and nuisance scales, `PRIMARY_TRIAL_ERRORS.csv` for feature-level parity, and `PAIRED_ESTIMATES.csv` for reported metrics. Predictions mode adds `CONFIRMATION_WINDOWS.csv`, `CONFIRMATION_FEATURES.csv` and `MEASUREMENT_PROOF.json`, the frozen window, feature and measurement records. |
| `--development`, original cross-session cache | Predictions mode requires `TRIAL_WINDOWS.csv` and `FEATURES.csv` from the same originally frozen development archive. The runner reconstructs the common fit only on the 1,219 designated Day 2 rows from 25 historical recorded IDs. |
| `--labels`, frozen release table | Predictions mode requires the exact archived `labels_train.csv` from the pinned release. Ratings are parsed only at frozen admitted keys. Conditioned physiology requires the observed ratings and original quality covariates. |

Expected normalized A/B/D MAEs are 1.261710 / 1.243343 / 1.210564. The locked feature error comparison uses absolute tolerance 1e−10, and paired metrics use 1e−12, both with zero relative tolerance. Exact digests are in `research/physiology/frozen.json`. A digest or roster mismatch stops the run. The prediction mode checks feature-level residual errors, exact query and support keys, frozen weights, and all overall/within-video bootstrap contrasts. Raw recordings and fresh extraction are outside this release rehearsal.

The existing `process(data_dir, out_dir)` continues to run its arousal development reference or explicitly described fixture mode. Its local scores and the physiology scores are research results.
