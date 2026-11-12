# Team 30: physiology beyond stimulus context

We ask whether physiological information adds arousal-prediction value beyond stimulus category and theme under held-participant-ID and held-video evaluation.

The retained method is **context-only**: the existing shrunk category median plus participant-balanced Ridge20 theme correction. Its fixed, repeatedly reused C4 development screen has **357 trials across eight IDs**, with participant-average MAE **2.230577**. It is not an official competition score or independent confirmation. None of the selected physiological extensions established a reliable upgrade.

## Runnable entrypoint

`process(data_dir: Path, out_dir: Path)` now runs this verified reference instead of the template's resting-alpha example. With the released dataset root, it reproduces only the fixed, already-observed development protocol. It reads `labels_train.csv`, `markers.csv`, and the 32 approved development metadata files under `PREPROCESSED/`. Source hashes, cohort/day, exact trial coverage and the frozen score are checked. Other/protected participants' outcomes are never numerically converted or fitted.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_reference
python process.py --data /data --out /tmp/team30-results
# The organizer CLI calls the identical entrypoint:
habs run --data /data --out /tmp/team30-cli-results
```

Use a fresh output directory. The local fixture test is synthetic, target-free at inference and needs no dataset access. Full replay needs authorized access to the matching release. No trained-model download or GPU is necessary. Runtime dependencies are pinned in `requirements.txt`; the implementation is preserved in `frozen_reference.py`, with a separated fit/infer adapter in `reference_model.py`.

## Inputs, outputs and permission boundary

The organizer contract keeps whatever the project writes under `out_dir`; no separate official prediction-table schema was supplied. Our **project research artifact** `predictions.csv` contains exactly `participant_id,day,start_marker,video,prediction`. It has no targets, demographics or self-reports. `summary.json` contains aggregate development metrics and explicitly sets `official_score` to null. The research brief and pitch are also copied into `out_dir` when present.

`research_protocol.json` contains only fixed development split keys and source fingerprints, not biological values, demographics or individual ratings. Those identifiers are protocol bookkeeping, not a claim of verified unique-human independence. No recordings or participant-derived prediction/target tables are added to the repository.

Official unseen-participant category/theme permission remains **unverified**. Hidden response ratings and `final_emotion_label` must never manufacture those inputs. This release is a runnable research submission, not a claim of an organizer-approved hidden-test inference contract. Missing or changed required inputs raise an error; no new constant fallback is invented. Unknown/missing theme values in an otherwise authorized inference table use the existing category-prior fallback. Continuous predictions retain the existing 1..9 clipping without rounding.

For an authorized local integration fixture, `team30_run.json` under `data_dir` explicitly selects mode `authorized_fixture_inference`, names `training_file` and `query_file`, and lists `authorized_training_ids`. This is a **project-internal test interface**, not an inferred organizer schema. Training CSV has the four trial keys plus `intended_emotion,pre_theme,rating_arousal`. Query CSV has only the keys plus `intended_emotion,pre_theme`; any outcome or extra annotation is rejected. Training/query IDs and videos must be disjoint. `fit_reference` and `infer_reference` are also available as separate Python functions.

## Evidence and limitations

| Selected system on the same eight-ID screen | Participant-average MAE |
|---|---:|
| Retained reference | **2.230577** |
| LAD-L1 theme correction | 2.241557 |
| Anchored MAE stack | 2.230577 |
| Cross-modal temporal geometry | 2.230958 |
| Ordinary physiological correction | 2.259601 |
| Matched-contrast correction | 2.244772 |

The final auxiliary held-pair contrast metric improved from **3.0201 to 2.9844**, while absolute arousal MAE worsened. The active GSR conversion trace was correct: all 18 EDA features replayed across 1,427 trials, with maximum error below 5e-16. These findings justify retaining the reference; they do not prove physiology is inherently uninformative.

Repeated development reuse, unresolved aliases, limited cross-cohort transfer, scalar signal artifacts and reconstructed pupil timing constrain interpretation. Personal-calibration studies used different query protocols and are not pooled into this zero-rating benchmark. We do not claim the initial 14.2% calibration headline as a confirmed general gain.

The reviewed brief, pitch and execution evidence live under `docs/`. The submission receipt records the exact published SHA and actual platform status. A Git push, a local replay, an optional GPU run and a jury hand-in are different events; none is silently reported as another.

## Organizer mechanism

The registered repository remains `ElodieFl/HABS_Hackaton_2026_HKE`, branch `main`. The existing HABS workflow and registered identity are retained. Organizer instructions describe **Actions -> HABS -> Run workflow** as the optional platform run. Dataset access and setup are described in [DATASET.md](DATASET.md) and the existing [workflow](.github/workflows/submit.yml). No separate final-jury portal or receipt format was supplied.

## Verified implementation revision

Python **3.12**, with the exact pinned environment in `requirements.txt`. The implementation and reviewed brief are frozen in commit [`98c0604aee7ad56a4b2036e6102e1d5c5b6196ae`](https://github.com/ElodieFl/HABS_Hackaton_2026_HKE/commit/98c0604aee7ad56a4b2036e6102e1d5c5b6196ae). The final delivery commit may add this documentation line; its runtime source files are identical. `docs/VALIDATION.json` records the clean-environment, target-free fixture and full 357-query packaging checks. Extended exploratory studies remain in the preserved local research archive; this package reproduces the retained reference.
