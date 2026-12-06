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
| 0 | yes | one-size | no | Eye-free H100 E4 (109 IDs, exposed, pooled): one-size intervals calibrated (C pass); local C2 exploratory (32 IDs) |
| 1 | yes | personal | yes | Eye-free H100 E4 (109 IDs, exposed, pooled): intervals, ranking, and caution flag measured (C/P/F pass; E4 one-slot point-equivalence inconclusive); local C2 exploratory (32 IDs) |
| 3 | yes | personal | yes | Eye-free H100 E4 (109 IDs, exposed, pooled): intervals calibrated (C pass), personal-vs-one-size gain not resolved (P fail), ranking and caution flag measured (F pass); local C2 exploratory (32 IDs) |
| 5 | yes | personal | yes | Eye-free H100 E3–E5 (109 IDs, exposed, pooled; LOCO cohorts 2 & 3, shared stimuli): intervals, ranking, and caution flag measured (C/P/F pass); historical H100 replication (`REL-H100-B5`); local C2 exploratory (32 IDs) |
| 10 | yes | personal | yes | Eye-free H100 E4 (109 IDs, exposed, pooled): intervals, ranking, and caution flag measured (C/P/F pass); local C2 exploratory (32 IDs) |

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

From the repository root, using the team's Python environment (`numpy`, `pandas`, `scipy`, `scikit-learn`, `threadpoolctl`,
plus `pyedflib` for `raw/` and cloud packages; no web framework needed):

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
python -m physiotrust.tools.reproduce
```

```powershell
python -m physiotrust.tools.bench --people 40
```

**From Python:**

```python
from physiotrust import engine, gateway, synthetic
eng = engine.Engine(); eng.fit(training_table)          # four-modality table, no eye columns
req = synthetic.request_from(synthetic.cohort(1, seed=9, id_prefix="x"), "x000", budget=5)
out = eng.predict(req)
decision = gateway.EvidenceGateway(eng).decide(req)     # physiotrust.decision/1 verdict + bound evidence
```

## API (local only)

| Route | Returns |
|---|---|
| `GET /api/health` | Fit report, timings, code fingerprint |
| `GET /api/capabilities` | Capability matrix and input schema |
| `GET /api/evidence` | Evidence registry |
| `GET /api/demo` | Synthetic requests and failure cases |
| `GET /nexus` | PhysioTrust Nexus: the redesigned experience (`studio/nexus.html`) on the same endpoints. Offline it explains expected behaviour and never shows model values; connected, every value comes from the synthetic engine. `GET /` keeps the original Studio as the fallback |
| `GET /api/modes` | Forecast modes (`modes.py`) with their evidence class, limits (calibration integrity, aggregate-only assurance), and an end-to-end demonstration on one synthetic session |
| `POST /api/mode` | `{"mode", "budget"?, "missing_modality"?}` run on the synthetic demonstration session. Unsupported modes (`sequential_preonset`) return HTTP 422 `MODE_NOT_SUPPORTED` with their evidence; unknown modes `MODE_UNKNOWN` |
| `POST /api/predict` | Prediction. Refusals return HTTP 422 with a stable `error` code |
| `POST /api/decide` | Evidence-to-Decision Gateway (`EvidenceGateway`, schema `physiotrust.decision/1`). Accepts a prediction request or `{"request": ..., "policy": ...}`; returns `RETAIN`, `FLAG_CAUTION`, `EXPLORATORY`, or `REFUSE` (HTTP 422) with bound `evidence.json` citations |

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
  - unverified configuration (overrides frozen evaluated protocol; HABS evidence statuses do not apply);
  - degraded calibration (cap hits, scale fallbacks, non-finite multipliers, or degenerate calibration scores; not scientifically validated);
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
- **Configuration and calibration integrity** (`test_hardening_and_gateway.py`): overriding the frozen engine
  configuration strips inherited HABS evidence claims (`unverified_configuration`), degraded calibration is flagged
  explicitly (`degraded_calibration`), `fit()` is transactional, and fit-time provenance is immutable.

## Evidence-to-Decision Gateway (`gateway.py`)

`EvidenceGateway` wraps a fitted `Engine` and emits a deterministic `physiotrust.decision/1` envelope (`POST /api/decide`
or `gateway.EvidenceGateway(eng).decide(request, policy=...)`) with one of four verdicts:

- **`RETAIN`**: frozen configuration, healthy calibration, non-synthetic instance, resolved eye-free H100 support for
  intervals and flag, and session reliability within the policy threshold.
- **`FLAG_CAUTION`**: applicability gates pass, but the session reliability percentile exceeds the policy caution
  threshold (default 75th percentile) or unvalidated input warnings (missing rest, unseen stimulus, missing support)
  are present.
- **`EXPLORATORY`**: prediction is returned, but applicability is incomplete (e.g., synthetic demonstration instance,
  budget 0 without flag support, budget 3 where personal interval gain is unresolved, or non-frozen configuration /
  degraded calibration when explicitly permitted by policy).
- **`REFUSE`** (HTTP 422): invalid/eye-bearing input, strict policy violation, or unsupported research action. In
  particular, `action="guided_acquisition"` is refused with `UNSUPPORTED_RESEARCH_ACTION` citing
  `NEG-GUIDED-ACQUISITION` and `REL-H100-DECISION`, and out-of-scope applications (emotion, attention, memory,
  advertising, clinical decisions) are refused with `OUT_OF_SCOPE_APPLICATION`.

`EvidenceGateway.select_batch(requests, retention_rate=0.5)` implements fixed-budget selective retention
(`physiotrust.batch_selection/1`), ranking eligible sessions by pre-query reliability score without ever retaining
refused or unscorable requests.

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
python -m physiotrust.tools.capability_matrix --results <E1/E2 receipt> --eyefree <scored E3–E5 decision> --campaigns <scored E6–E7 decision> <scored E8 decision> --check
```

The `h100_eyefree` and `day1_eyefree` blocks are mapped from the frozen C, P and F rules of E4 (Day 2) and E6a (Day 1).
`h100_eyefree_transfer.day1` records the E6b cohort transfer, and `repeat_visit` records E8.

- **What they change:** passport statuses, capability reasons and evidence IDs. The engine fingerprint changes with
  them.
- **What they do not change:** the returned interval type, the flag and every number.

## Campaigns E6–E7 and E8 on HABS (2026-11-26 and 2026-11-28)

**Runs** (aggregate receipts; exposed populations, ninth and tenth looks; CPU on the HABS runner):

- **E6–E7:** run `45882971119`, job `20261126T192220-9a9e41`, commit `6d3db43`.
- **E8:** run `46179945928`, job `20261128T191320-c0b17c`, commit `e9d6239`.

Each was scored by its frozen scorer at the dispatched commit. The registry IDs are `HABS-E6A-DAY1`,
`HABS-E6B-DAY1-LOCO`, `HABS-E6C-DAY1-HELD-THEME`, `HABS-E7-MODALITY` and `HABS-E8-CROSSDAY`.

**E6a, Day 1 (188 people):**

- **Frozen label:** `no_reliability_gain`: the one-slot interval gain is not resolved.
- **Accuracy:** one slot lowered point error by more than 0.01. This is descriptive; no superiority test was frozen.
- **Rules by budget:** intervals are calibrated at every budget. Personal intervals pass from budget 3 and the
  caution flag from budget 1. At budget 5 the interval gain is +6.5%.

**E6b, Day-1 new cohort:**

- **Transfer:** cohorts 2 and 4 transfer.
- **Cohort 3:** the personal gain is not resolved.
- **Cohort 5 (14 people):** one-size intervals under-cover (0.706 at 80% at cold start; 0.844 at 90% at budget
  5).

Both frozen aggregates are therefore false, and the passport names cohort 5 as an unvalidated condition.

**E6c, Day 1, new person and held-out theme:** the interval gain is +6.4%.

**E7, which signal carries reliability:**

- **Interval gain, at five slots:** ECG and respiration on both days; EDA on Day 1 only; EEG never. At one slot,
  Day 1 confirms none and Day 2 confirms ECG only.
- **Ranking:** every modality ranks errors at five slots.
- **Not interpretable:** one-slot EDA readings, which have no usable support.

**E8, a returning person:** recalibrate each session.

- **Primary:** adding an earlier visit to today's rest gave no practically relevant gain. The primary label is not
  resolved: −0.011, 95% [−0.027, +0.002].
- **At five clips:** it was worse (secondary): −0.009, 95% [−0.018, −0.0005].
- **Earlier visit alone, shrunk:** it recovers about a third of the five-clip gain.
- **Day 3 (25 people):** all labels are not resolved, in the same direction.

**In the passport:**

- **Earlier-visit calibration:** `earlier_visit_calibration` is `not_supported_eyefree_habs`. The engine does not
  offer it.
- **Day-1 statuses:** they use the `_habs` vocabulary, since E6–E8 ran on the HABS runner's CPU.

**Rescoring:** each receipt can be rescored only from a worktree at its dispatched commit, `6d3db43` for E6–E7 and
`e9d6239` for E8. Later commits change the code fingerprint, and the scorers then refuse by design.

## Campaign E10 on HABS (2026-11-28): synthetic degradation of calibration inputs

**Run:** `46197330913`, job `20261128T223517-407728`, commit `b670df3`. It ran on CPU on the HABS runner, and this
was the eleventh look at the data. The registry ID is `HABS-E10-DEGRADATION`.

**What was perturbed:** only the calibration clips and rest features. Query outcomes, the model and the calibration
were never changed.

- **Unchanged inputs:** they replay the published budget-5 result. This is a regression check, not independent
  confirmation.
- **Noise on every calibration clip (primary):** not resolved. Personal intervals became conservative (90% coverage
  0.939) and lost their interval-score advantage. One-size intervals stayed at 0.904.
- **One modality removed:** pooled coverage stays calibrated, but the removed modality's own intervals under-cover
  (EEG 0.837, respiration 0.805 at 90%).
- **Respiration gain doubled at calibration:** respiration coverage falls to 0.655, and the personal reliability
  score does not react (the raw score does).

**In the passport:** both blind spots are unvalidated conditions. One appears when a modality has no usable support
in the request. The other, the sensor gain change, is stated at every budget unless the caller declares stable acquisition (see the
assurance contract).

## Campaign E13 on HABS (2026-11-29): gain identifiability and assurance for the information supplied

**Run:** `46208198025`, job `20261129T005023-865aa8`, commit `d74a5aa`. It ran on CPU on the HABS runner, and this
was the twelfth look at the data. The registry ID is `HABS-E13-IDENTIFIABILITY`.

**Gain identifiability, measured on 20 real recordings re-extracted at gains 0.5–2:**

- **Invariant:** only the two ECG timing targets and the respiration late/early amplitude ratio.
- **Exact law:** respiration amplitude follows log1p(g·expm1(v)) exactly.
- **EDA:** grossly gain-sensitive.
- **EEG:** the relative band powers and power change are gain-dependent in a tail of trials, through the absolute
  artifact gates (mechanism inferred by elimination).

**Construction checks (prior art: missingness-aware conformal):**

- **Modality-aware fallback:** intervals calibrated for the information actually supplied restore a dropped
  modality's own coverage (EEG 0.837 → 0.911, ECG 0.891 → 0.912, respiration 0.805 → 0.915; EDA was not
  under-covered), with no natural
  cost (non-inferior, not a gain). The engine applies it only on request (`assurance.mode: "e13_maf"`, see
  the assurance contract below); the default stays the frozen rule.
- **Declared gain range [0.5, 2]:** it keeps respiration-amplitude coverage ≥ 0.938 at every tested gain. Without it,
  coverage is 0.40–0.45 at gains 0.5 and 2 and 0.78–0.82 at 0.71 and 1.41. The cost applies in every session: that
  target's interval width grows about 2.1× (fixed by construction), and the pooled interval score rises 2.3%.

**Limits:** gains and drops are synthetic. Part A is an existence finding on 20 recordings, and how often the EEG
tail occurs is unknown. Part B covers Day-2 cohorts 2 and 3 only. The full list of caveats is in the registry claim.

**In the passport:** at every positive budget, a gain-change condition names the gain-exposed targets.

## Campaign E14 on HABS (2026-11-29): why the EEG targets change under sensor gain

**Run:** `46258451066`, job `20261129T114223-7fadbc`, commit `ce9c285`, on CPU. This was the thirteenth look at the
data, and it is a measurement study, not a model comparison. The registry ID is `HABS-E14-EEG-GAIN-MECHANISM`.

**Sample:** 4,959 trial windows in all 322 recordings, synthetic gains and corruptions on real EEG.

- **Mechanism:** in the trial-window EEG feature function, with the original quality mask held fixed, the four EEG
  targets do not move under gain (≤ 5e-15), and every trial that changed had a changed mask. The cause is the
  absolute gates, mostly the 150 µV peak-to-peak gate. This verifies a derivation on the real pipeline; the rest
  function was not instrumented.
- **Prevalence:** a gain change by a factor of √2 either way alters at least one EEG target beyond 0.05 in 20–30% of
  trials and in 77–92% of recordings (about 15 sampled trials per recording); at a gain of 2, in 48% of trials. The
  near-gate dose-response is expected by construction.
- **Scale-free gate:** it is exactly gain-invariant and catches a 4× noisy channel far better (net detection 0.82
  vs 0.135). But it changes features at natural gain in 62.5% of trials (cause not attributed), and it passed the
  offset rule by only 0.0002. Some whole-block extreme epochs pass it. It is not applied.
- **Downstream:** with about one early clip in three gained (a diluted scenario), EEG interval coverage moved by
  ≤ 0.0008. Dilution and robustness cannot be separated.

**In the passport:** EEG targets name the measured cause in `target_applicability`.

## Campaign E15 on HABS (2026-11-29): what remains of individual response

**Run:** `46267914835`, job `20261129T133221-c8d523`, commit `d2104e3`, on CPU. This was the fourteenth look at the
data; it is explanatory, not prospective prediction. The registry ID is `HABS-E15-INDIVIDUAL-PERSISTENCE`.

**Sample:** 14,590 first-exposure trials, 203 recorded IDs, 92–94 people with Day 1 and Day 2.

- **Person-stable signal (H1):** after removing the video effect and centering within cohort × day, 8 of 10 targets
  correlate from Day 1 to Day 2 (ρ 0.27–0.76) beyond a within-cohort wrong-donor null. The two exceptions are EDA
  late change and the respiration ratio. The signal includes stable measurement properties of the person.
- **Session-specific part:** within-session reliability is higher for 7 of the 8 targets (up to 0.98), so part of
  single-session individuality does not carry to another day. The matched shares differ from the unmatched ones; see
  the registry claim.
- **Reported experience (H3, retrospective):** removing a linear, pooled effect of each trial's own arousal and
  valence keeps about 99–100% of the cross-day correlation. People were not matched on experience.
- **Limits:** only cohorts 2 and 3 contribute. A crossover playlist and person-stable data quality were not
  controlled.
- **Not resolved:** whether gain-exposed targets are more session-specific (H2, unstable under the frozen rule), and
  discrete versus continuous structure (H4 not run; a code-level sample-size gate not stated in the protocol).

## Campaign E16 on HABS (2026-11-29): what a finite-sample guarantee costs, and joint coverage

**Run:** `46278657569`, job `20261129T153030-317d33`, commit `a285275`, on CPU. This was the fifteenth look at the
data. The registry ID is `HABS-E16-SPLIT-CONFORMAL`.

**Sample:** Day 2, 109 sessions, 4,195 matched queries. The calibration split holds 51 IDs per fold, of whom
about 27 are expected to have a Day-2 session (not recorded).

- **Guarantee (H1):** a proper participant split with one query per calibration ID carries the split-conformal
  finite-sample guarantee under ID exchangeability. At about 27 Day-2 calibration IDs per fold, it covers 0.908 at 90%,
  and its interval score is +22.8% [+13.1, +36.3] over the incumbent cross-fitted intervals (0.912).
  - **Where the cost comes from:** the same split with a pooled quantile costs +4.4%, and most of the extra width is
    in EDA rise. So the cost belongs to this construction at this size, not to validity itself.
  - **The incumbent:** it stays the operating choice. Its coverage is near-nominal and slightly conservative on this
    exposed population, and its wording stays "empirically calibrated, conformal-style (cross-fitted)".
- **Joint coverage (H2):** marginal 90% intervals cover all evaluated coordinates of a query together only about half
  the time (guaranteed construction 0.503; incumbent 0.523).
  - **Max-score joint interval:** 0.887 [0.867, 0.905] at 1.6× the width of the guaranteed per-coordinate intervals.
    The frozen target is not met, and at 80% it falls to 0.748.
  - **Bonferroni:** infeasible at this calibration size.

**In the passport:** for frozen-configuration instances, the limitations state the joint coverage measured on HABS
(not measured for the instance). The engine applies neither construction.

## Campaign E17 on HABS (2026-11-29): does the result depend on the organizer's preprocessing?

**Run:** `46295256806`, job `20261129T182720-ca623d`, commit `7ec0fd9`, on CPU. This was the sixteenth look at the
data. The registry ID is `HABS-E17-INFORMATION-TIME`.

- **Our extraction is trial-window-local:** in 20 sampled recordings per tier, zeroing every emotion-video sample
  from the first query onward left all 190 calibration rows bit-identical, while 100% of query rows changed.
- **PREPROCESSED-specific processing is not needed for the E13 Day-2 budget-5 endpoint (cohorts 2–3):**
  - **From the organizer-labelled `CURATED` files:** 323 of 324 recordings; their processing changes our EEG
    features (r 0.66–0.86, against r ≥ 0.986 for the other targets).
  - **Same result:** 90% coverage of 0.912 vs 0.913, and a five-clip personalization gain of 4.8% vs 4.6%
    (difference +0.2 points [−0.8, +1.2]; at most about 17% smaller) on 109 IDs.
- **Limits:** the E3–E5 hand-in headline was not re-tested; upstream steps are not shown to be causal; leaks shared
  by both tiers are not excluded; containment is at trial-window level. Passports cite E17 at budget 5 only.

## Campaign E18 on HABS (2026-11-29, APEX): is individual reactivity reproducible beyond stable levels?

**Run:** `46312191656`, job `20261129T212720-360859`, commit `e7ffb22`, on CPU. This was the seventeenth look at the
data; it is explanatory. The registry ID is `HABS-E18-INDIVIDUAL-REACTIVITY`.

**Why this estimand:** in this design no person sees the same video on two days, and every playlist is unique, so
person × video effects are not identifiable. E18 instead measures a person's reactivity: the within-session slope of
a target on a video's arousal, as rated by other participants. Day 1 and Day 2 use different videos.

- **Population reactivity is non-zero, conditional on this video set,** for 5 targets: EDA rise +0.010 per SD of
  arousal, respiration log-amplitude −0.028, EEG `clean_2_2_relative` −0.008, EDA late change +0.008 and respiration late/early ratio +0.012.
- **Single-session slope estimates are too unreliable to serve as trait measures.**
  - **The frozen test:** 8 of 10 targets fail it, and ρ ≥ 0.35 is excluded for 5; whether latent reactivity is
    stable is not determined.
  - **The two formal passes (post hoc reading):** `rr_mad` is not separable from heavy-tailed slope noise, and its
    pathway flag is a p-threshold artefact. `clean_2_2_relative` is a reproducible within-session EEG slope whose
    source (arousal reactivity, theme affinity or gain) is not identified.
- **Observed level estimates are more reproducible than slope estimates** (+0.39 [+0.30, +0.51]), as expected.
- **Measurement vs response:** a synthetic counterexample shows that a person-persistent gain alone yields
  reproducible slopes. Only gain-invariant targets, or standardized slopes under a noise-variance assumption, are
  free of it.

## Assurance contract (`physiotrust.assurance/1`)

Every prediction now carries an `assurance` block, and the gateway gives a verdict per target. A request may add:

```json
"assurance": {"mode": "e13_maf", "acquisition": "declared_gain_range", "gain_range": [0.5, 2.0]}
```

`mode` is `frozen` (default) or `e13_maf`. `acquisition` is `unspecified` (default), `stable`, `unknown` or
`declared_gain_range`.

- **Default:** omitting the block gives predictions, intervals and ranking numerically identical to `db83850`. This
  is pinned by a golden test. The response only gains the additive `assurance` and `target_applicability` blocks,
  and the E13 condition now also appears at budget 0.
- **`e13_maf`:** applies the E13 modality-aware fallback at positive budgets.
  - A coordinate whose modality has no support gets the budget-0 personal interval if its rest input is usable, and
    the population interval otherwise.
  - Its half-widths are tested bit-identical to the frozen `campaign_e13.halves`, and point predictions never change.
  - Validation is an E13 construction check at budget 5 on synthetic drops; the other budgets are untested.
- **Target applicability:** for each target, the information the prediction rests on (`calibration_support`,
  `rest_prior` or `population_only`), its E13 gain class, how a gain change can enter, and a status.
- **Budget 0 is not acquisition-invariant:**
  - Personal calibration absorbs a session gain that stays constant from calibration to query.
  - Without support, the prediction is anchored on the training population. This session's own acquisition scale
    then enters every gain-exposed target, partly through rest priors that are themselves exposed.
  - So the E13 condition is stated at every budget, unless the caller declares stable acquisition.
- **`declared_gain_range`:** the range is the query's gain relative to the calibration clips at positive budgets,
  and relative to the training population at budget 0.
  - **What it widens:** only respiration amplitude, by log(r) with r = max(high, 1/low). This is the bound of its
    measured exact law, |log1p(g·x) − log1p(x)| ≤ |log g|.
  - **Limits of the bound:** it assumes the rest-prior slope is ≤ 1 per unit of gain shift (E13 measured 0.90–0.93).
    It is `envelope_applied` only on the route E13 H2 tested (fallback mode, budget 5); elsewhere it is
    `envelope_untested_route` (EXPLORATORY).
  - **Other exposed targets:** they have no measured law and are marked `unsupported_no_known_gain_law`.
- **Interval status:** whenever the fallback or the envelope changes a served width, the passport's interval status
  becomes `construction_checked_e13`. It is no longer the H100-evaluated rule, so the gateway gives EXPLORATORY.
- **Gateway:** `target_decisions` gives each target the session verdict, made stricter by its acquisition status.
  - Unidentifiable levels become EXPLORATORY, or REFUSE with `refuse_unidentifiable_targets`. REFUSE withholds that
    coordinate from the returned prediction. The top-level `verdict` is the session verdict; target decisions are
    binding per coordinate.
  - Every default decision now carries the reason `acquisition_stability_assumed_not_declared`; declare
    `acquisition: "stable"` when that is known.
  - Gain-invariant targets keep the session verdict.

## Hand-in route

`process.py` sends the organizer mount (`/data`) to the frozen E3–E5 study (`physiotrust.cloud.process`), the study
behind the headline claims. Score its output with `python -m physiotrust.score_cloud`.

- **Last executed:** at `787e845`.
- **A fresh run:** it would be a new exposed look and needs owner approval.
- **Parity:** its E3 parity against the pinned historical targets is scored, not assumed.
- **Output:** the route writes study JSON, not `predictions.csv`. Check the organizer's hand-in instructions before
  relying on it.

The other campaigns stay in their own modules: E6–E7 (`campaign_e6_e7.py`), E8 (`campaign_e8.py`), E10
(`campaign_e10.py`), E13 (`campaign_e13.py`), E14 (`campaign_e14.py`), E15 (`campaign_e15.py`), E16 (`campaign_e16.py`), E17 (`campaign_e17.py`) and E18 (`campaign_e18.py`). Their receipts
can be rescored only from
a worktree at their dispatched commits: `6d3db43`, `e9d6239`, `b670df3`, `d74a5aa`, `ce9c285` and `d2104e3` (E15, code-identical to `953b56d`) `a285275` (E16, code-identical to `88b8123`) `7ec0fd9` (E17, code-identical to `4b51953`) and `e7ffb22` (E18, code-identical to `16b213c`).

## Cloud packages

**Completed E3–E5 study** (`cloud.py`, frozen in `FREEZE_E3_E5.md`, scored by `score_cloud.py`):

- **E3:** clean raw execution and exact parity with the historical reliability node.
- **E4:** reliability before accuracy at one calibration slot.
- **E5:** leave-one-cohort-out on Day-2 sessions.

`score_cloud.py` refuses malformed, incomplete or non-finite receipts before applying the frozen rules.

**Completed full-dataset campaign E6–E7** (`campaign_e6_e7.py`, frozen in `FREEZE_E6_E7.md`, scored by `score_e6_e7.py`; run once at `6d3db43`):

- **Stage A:** complete Cohort × Day coverage and missingness audit across all authorized non-C1 days (Days 1–3) and
  cohorts (Cohorts 2–5).
- **E6 (Day-1 strictly separated):** Day-1 held-ID budget curve (0/1/3/5/10) and one-slot contrast (`E6a`), Day-1
  4-cohort Leave-One-Cohort-Out covering previously unscorable Cohorts 4 and 5 (`E6b`), and Day-1 held-theme
  double-unseen check (`E6c`).
- **E7 (modality reliability mechanism):** proper 90% interval-score decomposition, usable support rate, error ranking,
  and heteroscedasticity across EEG, ECG, EDA, and Respiration with Holm-Bonferroni multiplicity control, evaluated
  separately on clean Day-2 and Day-1 sessions (never pooled).
- Executes its four analysis stages (`E6a_E7_day1`, `E6b_day1_loco`, `E6c_day1_held_theme`, `E7_day2`) concurrently in
  bounded single-threaded worker processes; `score_e6_e7.py` enforces fail-closed provenance and eye-violation checks.

**Fixture mode** runs the whole path on a synthetic release, from raw BDF to the scorer:

```powershell
python -m physiotrust.cloud --data <synthetic release> --out <fresh folder>
python -m physiotrust.campaign_e6_e7 --data <synthetic release> --out <fresh folder>
python -m physiotrust.campaign_e8 --data <synthetic release> --out <fresh folder>
python -m physiotrust.campaign_e10 --data <synthetic release> --out <fresh folder>
```

**Organizer mount:** the mounted run enters E3–E5 through `process.py` (the hand-in route). Routing it to another
campaign, and any dispatch, require separate explicit owner approvals.
