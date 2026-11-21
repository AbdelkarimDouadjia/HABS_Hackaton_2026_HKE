# Selective Calibration of Multimodal Physiological Profiles During Emotional-Video Viewing

HABS Neuro-AI Hackathon 2026 · Team 30 · Multimodal AI

**When does early EEG and peripheral physiology help predict later measured physiological properties?** Our reserved C1 study tests a conditional predictor of 12 physiological features from EEG, ECG, electrodermal activity, respiration and pupil diameter. It uses observed post-video ratings, event context and recording quality derived from the query window. The setting has access to those observations when estimating the physiological features.

| Frozen C1 comparison | Normalized physiological MAE |
| --- | ---: |
| Common response | 1.261710 |
| Full personalization | 1.243343 |
| Adaptive personalization | 1.210564 |

**2.64% lower error than full personalization** on 31 separately reserved recorded IDs and 1,088 matched later trials. The paired gain was +0.0328 [0.0081, 0.0672], with 20 improved, eight worse and three tied. The common reference is participant-balanced Ridge fit to eligible development observations. Full adds the chronological early-session residual profile with support shrinkage. Adaptive scales that correction by five development-frozen modality weights.

![Aggregate reserved C1 results](docs/physiology/figures/01_reserved_confirmation.png)

Development calibration improved physiological levels through 15 early clips on matched queries. Within-video changes were harder to improve, and the reserved adaptive-versus-common change interval includes zero. C1/C2 donor controls and literal frozen C1→C2 transfer are supporting development evidence. The latter uses early C2 physiology. Separate pre-video development comparisons favor full early calibration over common on held C1 development IDs (8 IDs, 298 queries) and in C2 transfer (24 IDs, 839 queries). Their gains concentrate in levels, and additional adaptive gains remain uncertain. The C3 matched-donor interval includes zero. Sensor fit, quality, stimulus composition and recording conditions remain confounded. No independent gain in self-reported arousal or valence was demonstrated.

## Run locally

Use the authorized HABS release and derived archives where applicable. The smoke test and [offline aggregate demo](docs/physiology/OFFLINE_DEMO_REVIEW.html) require no HABS inputs.

```powershell
py -3.12 -m venv .venv-review
$Python = '.\.venv-review\Scripts\python.exe'
& $Python -m pip install -r research/physiology/requirements.txt
& $Python -B -m unittest -v test_reference research.physiology.test_protocol
& $Python -B -m research.physiology smoke
& $Python -B -m research.physiology reproduce --mode statistics --archive $Archive --out "$Out/statistics.json"
& $Python -B -m research.physiology reproduce --mode predictions --archive $Archive --development $Development --labels $Labels --out "$Out/predictions.json"
& $Python -B -m research.physiology figures --result "$Out/predictions.json" --output-dir "$Out/figures"
```

Set `$Archive`, `$Development`, `$Labels` and `$Out` to explicit local paths. [Required files and reproducibility levels](docs/physiology/REPRODUCTION_CLI.md) · [Paper](docs/physiology/SCIENTIFIC_PAPER_FINAL_REVIEW.pdf) · [Data documentation](DATASET.md) · [Pre-video development scope](docs/physiology/PRE_VIDEO_DEVELOPMENT.md) · [Expected aggregate receipt](docs/physiology/VERIFIED_AGGREGATE_RECEIPT.json)

## Existing arousal reference

The repository’s original `process(data_dir, out_dir)` remains the development arousal replay or explicit target-free fixture. Run its preserved interface with `python process.py --data <authorized-data-root> --out <fresh-directory>`. The development replay uses the original frozen study configuration and data requirements. The organizer template and Team 30 arousal test contract remain separate from the new physiology command. Neither local score is an official organizer result.

The HABS recordings and identifiable derivatives are governed by [organizer access terms](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion). The physiology command produces aggregate JSON and cohort-level plots.
