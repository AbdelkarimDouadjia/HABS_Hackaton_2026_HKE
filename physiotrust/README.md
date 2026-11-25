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
| Equality with M18 on real data | **Measured:** bit-for-bit on local C2 with eye columns removed (E1, `RESEARCH_EVIDENCE/physiotrust/RESULTS.md`). |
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
(`RESEARCH_EVIDENCE/physiotrust/CONFORMAL_ASSUMPTIONS_AUDIT.md`).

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
