# PhysioTrust: pre-video physiological prediction that says how far to trust itself

**What it answers:** for a new person in a HABS-style session, the engine predicts how their EEG, ECG, EDA and
respiration will respond to later clips. It uses only what is available before those clips: their first few
calibration clips, their resting recording and the stimulus context. With each prediction it returns:

- conformal-style intervals;
- a reliability score and a caution flag;
- a statement of which information and evidence support the output.

It never uses eye-tracking data. Inputs that contain any eye field are rejected.

## What executes, and what is only illustrative

| Part | Status |
|---|---|
| Point predictor | **Executes.** The published M18 code (`research/h100` at `56bb131`), run through a generated eye-free fork (`method/`). The fork differs from the published code only by the edit list in `tools/vendor_method.py`; a test regenerates it byte for byte. |
| Reliability (intervals, score, flag) | **Executes.** `reliability.py`; at budget 5 it equals the published H100 reliability code (tested). |
| Equality with M18 on real data | **Measured:** bit-for-bit on local C2 with eye columns removed (E1, `docs/RESULTS_E1_E2.md`). |
| Which outputs each budget may return | `capabilities.json`, generated from measured results by a rule frozen before the run (`tools/capability_matrix.py`). |
| Studio and API data | **Synthetic.** The server fits the real engine at startup on an invented cohort (`synthetic.py`). No HABS participant data, model weights or per-participant results ship with this package. |
| Research results shown in the studio | Aggregates from `evidence.json`. Every value is extracted by `tools/build_evidence.py` from a receipt whose sha256 is recorded. |

## Supported configurations

| Nominal support slots | Point prediction | Intervals | Caution flag | Evidence |
|---|---|---|---|---|
| 0 | yes | one-size | no | local C2, exploratory |
| 1, 3, 10 | yes | personal | yes | local C2, exploratory (32 IDs) |
| 5 | yes | personal | yes | Intervals and ranking: H100 pre-registered replication (109 IDs, exposed, pooled). Flag threshold: local C2 |

**Not supported, and refused or never claimed:**

- eye-tracking inputs;
- participant identifiers;
- queries inside the calibration window (order ≤ 10);
- query clips that carry targets;
- days other than the Day-2 session protocol;
- emotion, attention or memory scores;
- arbitrary videos or advertisements;
- clinical measurements.

**Inputs:**

- `cohort` must be one present in the training data.
- Unseen videos or themes are accepted with a warning.
- The published evaluation also reads a legacy `rest_amplitude` column as a fallback for respiratory rest; the request
  format uses `rest_resp_log_amplitude` only.

**About the intervals:** they are *empirically calibrated, cross-fitted, participant-cluster conformal-style* intervals.
Coverage is marginal and per coordinate. They carry no exact distribution-free guarantee
(`docs/CONFORMAL_ASSUMPTIONS_AUDIT.md`; leakage routes in `docs/LEAKAGE_LESSONS.md`).

## Run it

From the repository root, using the team's Python environment (numpy, pandas, scipy, scikit-learn, threadpoolctl; no
web framework needed):

```powershell
python -m physiotrust.server --port 8765
```

Then open http://127.0.0.1:8765/. The engine is fitted on synthetic data in about 25–35 s.

```powershell
python -m unittest discover -s physiotrust/tests -t .
```

```powershell
python -m physiotrust.tools.vendor_method --check
```

```powershell
python -m physiotrust.tools.bench --people 40
```

**From Python:**

```python
from physiotrust import engine, synthetic
eng = engine.Engine(); eng.fit(training_table)          # four-modality table, no eye columns
out = eng.predict(synthetic.request_from(synthetic.cohort(1, seed=9, id_prefix="x"), "x000", budget=5))
```

## API (local only)

| Route | Returns |
|---|---|
| `GET /api/health` | Fit report, timings, code fingerprint |
| `GET /api/capabilities` | Capability matrix and input schema |
| `GET /api/evidence` | Evidence registry |
| `GET /api/demo` | Synthetic requests and failure cases |
| `POST /api/predict` | Prediction. Refusals return HTTP 422 with a stable `error` code |

**Response fields** (`POST /api/predict`):

| Field | Meaning |
|---|---|
| `queries[].coordinates.<target>` | `prediction`, `interval80` and `interval90` (when the budget supports intervals), `normalized_residual`, `support_observations` |
| `budget` | Nominal slots, usable support clips, observations per target |
| `reliability` | `score` (mean 90% half-width), `calibration_percentile`, `flag` (`typical` or `caution`) where supported; otherwise a reason |
| `warnings` | Accepted but unvalidated conditions (missing rest, missing slots, unseen video or theme, repeats) |
| `passport` | The Reliability Passport (below) |
| `provenance` | Point predictor, engine code sha256, fit report |

## Reliability Passport

Every prediction carries `passport` (`physiotrust.passport/1`), a machine-readable record of what the output rests on.

**What it contains:**

- **Model and protocol:** model version and source revision, protocol, inputs and usable support.
- **Intervals:** the interval type, with a statement of what coverage means.
- **Evidence status:** one entry per capability, from a fixed vocabulary (`EVIDENCE_STATUS` in `engine.py`):
  - measured on H100 with the eye-free raw pipeline (E3–E5);
  - evaluated on H100, eye-free, but the personal gain not resolved (budget 3);
  - evaluated for two held-out cohorts only (shared stimuli);
  - measured on H100 with the historical extraction (superseded where eye-free evidence exists);
  - reported on H100 but not gated;
  - measured on local C2;
  - tested on synthetic data only;
  - synthetic demonstration;
  - not evaluated;
  - unsupported.
- **Evidence IDs:** links into `evidence.json`.
- **Instance:** the reference population this instance was fitted on.
- **Limitations and conditions:** fixed limitations, plus this request's unvalidated conditions.

**Rules the tests enforce** (`test_engine.py`):

- **No inherited status.** An output never inherits a status from another protocol or another budget.
  - Each budget's interval and caution-flag statuses come from that budget's own eye-free H100 rules (E4). At
    budget 3 the personal-interval gain is "not resolved".
  - The caution threshold is measured on pooled H100 sessions, not under cohort shift, and the passport says so.
  - A new cohort is "evaluated, limited" only at budgets 0 and 5, the budgets E5 judged; otherwise it is "not
    evaluated". The engine still refuses cohorts it was not trained on.
  - Choosing who needs more calibration is "unsupported".
- **No correctness claims.** The passport states no probability that a prediction is correct. Interval coverage is
  described as empirical, marginal and per coordinate.

## Eye-free raw pathway (`raw/`)

`raw/` reads HABS BDF recordings without ever accessing an eye-tracking channel.

**How it is built:**

- **Generated fork:** it is generated from the historical extractor by `tools/vendor_raw.py`, using count-checked
  edits that remove the pupil and gaze code.
- **Hand-written guard:** `raw/guard.py` reduces record maps to the EEG, ECG, GSR and Resp streams. It wraps every
  BDF reader so that any per-channel access outside them raises an error, and counts the attempt.

**What the tests show** (`test_raw.py`):

- On synthetic recordings that carry pupil, gaze and optical-axis channels, the fork's non-eye features equal the
  historical extractor's.
- The output is identical with or without eye channels in the files.
- A read spy sees no eye-channel read by the fork. The same spy does see the historical extractor's reads, which
  confirms that the spy works.

**How EEG is read:** channel by channel through the same guard. MNE is not used, because its BDF reader converts
every channel of a record, eye channels included, before it selects EEG.

**Numerical effect:** EEG features differ from the historical MNE path by at most about 3e-13 on synthetic
recordings. All other features are identical.

**Stated limits:**

- The BDF header of every channel is parsed when a file is opened, and the guard reads labels to recognize eye
  channels.
- Buffered file I/O below the API can hold bytes of neighbouring channels, which this code never interprets.

```powershell
python -m physiotrust.tools.vendor_raw --check
```

## Cloud study E3–E5 (run once on H100, 2026-11-25)

Run `45691026926`, organizer job `20261125T200319-2db263`, commit `787e845`. These are exposed populations, not an
independent holdout. Every value is in `evidence.json` (`H100-EYEFREE-E3/E4/E5`).

- **E3, identical:** with no eye channel read, the raw-recording pipeline reproduces the historical M18 reliability
  result on the same 109 people and 4,195 clips. The largest difference is 5e-14.
- **E4, inconclusive:** at one slot the personal intervals beat one-size intervals (95% interval above 0). Point
  accuracy was not shown equivalent within ±0.01; the 90% interval runs from −0.0107 to +0.0026.
- **E5:** held-out cohorts 2 and 3 did not under-cover by more than 5 points, and showed a personal interval gain.
  Cohort 2's lower bound, 0.012, only just excludes 0. Cohorts 4 and 5 had no evaluable Day-2 sessions, and the
  stimuli were shared with training.

**Scoring note:** the frozen scorer first refused the receipt, because the code fingerprint was built in a
platform-dependent file order. All per-file hashes were identical, and the result was scored after a Linux-equivalent
provenance check. The ordering is now platform-independent (`cloud.code_manifest`).

**Capability matrix:**

```powershell
python -m physiotrust.tools.capability_matrix --results <E1/E2 receipt> --eyefree <scored E3–E5 decision> --check
```

The `h100_eyefree` blocks are mapped from the frozen C, P and F rules.

- **What they change:** passport statuses, capability reasons and evidence IDs. The engine fingerprint changes with
  them.
- **What they do not change:** the returned interval type, the flag and every number.

## Cloud package

`cloud.py` is the eye-free H100 study frozen in `FREEZE_E3_E5.md`:

- **E3:** clean raw execution and exact parity with the historical reliability node.
- **E4:** reliability before accuracy at one calibration slot.
- **E5:** leave-one-cohort-out.

`score_cloud.py` refuses malformed, incomplete or non-finite receipts before applying the frozen rules.

**Fixture mode** runs the whole path on a synthetic release, from raw BDF to the scorer:

```powershell
python -m physiotrust.cloud --data <synthetic release> --out <fresh folder>
```

**Organizer mount:** the mounted run enters through `process.py`. Dispatch requires the owner's explicit approval.
