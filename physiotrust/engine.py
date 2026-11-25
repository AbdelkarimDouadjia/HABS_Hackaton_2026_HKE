"""PhysioTrust engine: eye-free M18 pre-video physiological prediction with calibrated pre-query reliability.

Fit on a four-modality training table (EEG, ECG, EDA, respiration targets; context; optional rest features), then
predict the 10 normalized physiological coordinates of a new person's later clips from that session's own earlier
clips ("support") and resting recording, with conformal intervals and a reliability flag where the evidence supports
them (capabilities.json, generated from measured results by a frozen rule).

The point predictor is the published M18 path (research/h100 at 56bb131) run through the generated eye-free fork in
physiotrust/method/. No eye-tracking column is accepted anywhere: inputs that contain one are rejected, not ignored.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import reliability as rel
from .method import calibration as cal
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .method.median_baseline import common_median, select_alphas

HERE = Path(__file__).resolve().parent
TASK = "pre_video"
TARGETS = list(cal.OUTCOMES)
MODALITY = {c: m for m, cols in cal.TARGETS.items() for c in cols}
REST = list(rr.REST_FEATURE_COLS)
CLIP_FIELDS = ("order", "video", "theme", "category", "start_s", "end_s", "duration", "exposure")
REQUIRED_TRAINING = ("participant_id", "day", "cohort", *CLIP_FIELDS)
ROW_COLUMNS = [*REQUIRED_TRAINING, *TARGETS, *REST]
EYE = re.compile(r"(?i)pupil|gaze|(^|_)eye(_|$)|eyetrack")
IDENTIFIER = re.compile(r"(?i)participant|subject|^pid$|^id$|name|email")
REQUEST_PID = "__request__"
MIN_TRAINING_IDS = 12
MAX_QUERIES = 200
CALIBRATION_FOLDS = 3
CAUTION_QUANTILE = 0.75
SOURCE_REVISION = "56bb131de33c37333dcd06d8b7e744f26ee4aa65"
# Fixed vocabulary of evidence statuses carried by every Reliability Passport (see passport()).
EVIDENCE_STATUS = {
    "historical_pipeline_h100": ("measured on H100 under a pre-registered protocol with the historical extraction, which "
                                 "also read eye streams (exposed population); used only where no eye-free H100 evidence "
                                 "exists"),
    "reported_not_gated_h100": "reported on H100 with the historical extraction, not decided by a pre-registered rule",
    "measured_eyefree_h100": ("measured on H100 with the eye-free raw pipeline under a pre-registered rule (E3-E5; exposed "
                              "population, not independent confirmation)"),
    "not_resolved_eyefree_h100": ("evaluated on H100 with the eye-free raw pipeline; intervals stayed calibrated but the "
                                  "pre-registered personal-versus-one-size gain was not resolved (95% interval includes 0)"),
    "evaluated_limited_eyefree_h100": ("evaluated on H100 for two held-out cohorts with stimuli shared with training (E5); "
                                       "the engine still accepts only cohorts present in its training data"),
    "locally_tested_exposed": ("measured on local C2 features from the historical extraction, eye columns removed "
                               "before the engine (pre-registered, exposed, exploratory)"),
    "tested_on_synthetic_data": "verified by tests on synthetic recordings only; no HABS measurement",
    "synthetic_demonstration_only": "this fitted instance was trained on synthetic data: its numbers illustrate the method",
    "not_evaluated": "never evaluated; the output is not validated for this condition",
    "unsupported": "refused by the engine",
}


class EngineError(ValueError):
    """A structured, user-facing refusal: `code` is stable and machine-readable."""

    def __init__(self, code: str, message: str, details=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.details = code, message, details

    def as_dict(self):
        return {"error": self.code, "message": self.message, **({"details": self.details} if self.details else {})}


def config() -> dict:
    cfg = json.loads((HERE / "method" / "protocol.json").read_text(encoding="utf-8"))
    return cfg | sm.protocol()


def capabilities() -> dict:
    return json.loads((HERE / "capabilities.json").read_text(encoding="utf-8"))


def code_fingerprint() -> str:
    """sha256 over the engine and fork sources (sorted paths), reported with every prediction."""
    h = hashlib.sha256()
    for p in sorted([*HERE.glob("*.py"), *HERE.glob("method/*.py"), *HERE.glob("method/*.json"), HERE / "capabilities.json"]):
        h.update(p.relative_to(HERE).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------- input validation
def eye_columns(columns) -> list[str]:
    return [str(c) for c in columns if EYE.search(str(c))]


def strip_eye(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """For legacy feature tables only: drop every eye-tracking column before the engine ever sees the table."""
    bad = eye_columns(frame.columns)
    return frame.drop(columns=bad), len(bad)


def validate_training(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise EngineError("INVALID_TRAINING_TABLE", "training data must be a non-empty table")
    if eye := eye_columns(frame.columns):
        raise EngineError("EYE_DATA_REJECTED", "eye-tracking columns are not accepted (organizer restriction)",
                          {"columns": eye[:20], "count": len(eye)})
    missing = [c for c in (*REQUIRED_TRAINING, *TARGETS) if c not in frame.columns]
    if missing:
        raise EngineError("MISSING_COLUMNS", "required training columns are absent", {"columns": missing})
    numeric = [*TARGETS, "day", "order", "exposure", "duration", "start_s", "end_s",
               *[c for c in REST if c in frame.columns]]
    bad_type = [c for c in numeric if not pd.api.types.is_numeric_dtype(frame[c])]
    if bad_type:
        raise EngineError("NON_NUMERIC_COLUMNS", "these columns must be numeric", {"columns": bad_type})
    values = frame[TARGETS].to_numpy(float)
    if np.isinf(values).any():
        raise EngineError("NON_FINITE_TARGETS", "targets must be finite or missing (NaN), never infinite")
    if frame.participant_id.isna().any() or frame[["day", "order", "start_s", "end_s"]].isna().any().any():
        raise EngineError("MISSING_KEYS", "participant_id, day, order, start_s and end_s must be present on every row")
    if (frame.end_s <= frame.start_s).any():
        raise EngineError("INVALID_CHRONOLOGY", "every clip must end after it starts")
    n_ids = frame.participant_id.nunique()
    if n_ids < MIN_TRAINING_IDS:
        raise EngineError("INSUFFICIENT_TRAINING", f"at least {MIN_TRAINING_IDS} training participants are needed",
                          {"participants": int(n_ids)})
    out = frame.copy()
    for c in REST:
        if c not in out.columns:
            out[c] = np.nan
    return out


def _clip_rows(clips, kind, rest, cohort):
    rows = []
    for i, clip in enumerate(clips):
        if not isinstance(clip, dict):
            raise EngineError("INVALID_CLIP", f"{kind}[{i}] must be an object")
        if eye := eye_columns([*clip, *(clip.get("observed") or {})]):
            raise EngineError("EYE_DATA_REJECTED", "eye-tracking fields are not accepted", {"fields": eye})
        miss = [f for f in CLIP_FIELDS if clip.get(f) is None]
        if miss:
            raise EngineError("MISSING_CLIP_FIELDS", f"{kind}[{i}] lacks required fields", {"fields": miss})
        row = {"participant_id": REQUEST_PID, "day": 2, "cohort": cohort, **{f: clip[f] for f in CLIP_FIELDS}}
        try:
            for f in ("order", "start_s", "end_s", "duration", "exposure"):
                row[f] = float(row[f])
            for f in ("video", "theme", "category"):
                row[f] = str(row[f])
        except (TypeError, ValueError):
            raise EngineError("INVALID_CLIP", f"{kind}[{i}] has a non-numeric timing or order field") from None
        observed = clip.get("observed") or {}
        if not isinstance(observed, dict):
            raise EngineError("INVALID_CLIP", f"{kind}[{i}].observed must be an object of target values")
        if kind == "queries" and observed:
            raise EngineError("QUERY_TARGETS_GIVEN", "query clips must not carry measured targets (pre-video task)")
        unknown = sorted(set(observed) - set(TARGETS))
        if unknown:
            raise EngineError("UNKNOWN_TARGETS", "unknown target names in support clip", {"targets": unknown})
        for t in TARGETS:
            v = observed.get(t)
            if v is not None and not (isinstance(v, (int, float)) and np.isfinite(v)):
                raise EngineError("INVALID_TARGET_VALUE", f"{kind}[{i}].{t} must be a finite number or null")
            row[t] = np.nan if v is None else float(v)
        row.update({c: rest.get(c, np.nan) for c in REST})
        rows.append(row)
    return rows


def parse_request(request: dict) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Build (support, queries, budget) from a JSON-style request. Rejects anything outside the validated protocol."""
    if not isinstance(request, dict):
        raise EngineError("INVALID_REQUEST", "request must be a JSON object")
    if eye := eye_columns([*request, *(request.get("rest") or {})]):
        raise EngineError("EYE_DATA_REJECTED", "eye-tracking fields are not accepted", {"fields": eye})
    if ident := [k for k in request if IDENTIFIER.search(k)]:
        raise EngineError("IDENTIFIER_REJECTED", "requests must not contain participant identifiers", {"fields": ident})
    budget = request.get("budget")
    if type(budget) is not int or budget not in rel.BUDGETS:
        raise EngineError("UNSUPPORTED_BUDGET", f"budget must be one of {list(rel.BUDGETS)} nominal support slots",
                          {"budget": budget})
    if request.get("day", 2) != 2:
        raise EngineError("UNSUPPORTED_CONFIGURATION", "only the validated Day-2 session protocol is supported")
    rest = request.get("rest") or {}
    if not isinstance(rest, dict):
        raise EngineError("INVALID_REQUEST", "rest must be an object of resting feature values")
    unknown = sorted(set(rest) - set(REST))
    if unknown:
        raise EngineError("UNKNOWN_REST_FEATURES", "unknown rest feature names", {"features": unknown})
    bad = [k for k, v in rest.items() if v is not None and not (isinstance(v, (int, float)) and np.isfinite(v))]
    if bad:
        raise EngineError("INVALID_REST_VALUE", "rest features must be finite numbers or null", {"features": bad})
    rest = {k: (np.nan if v is None else float(v)) for k, v in rest.items()}
    cohort = str(request.get("cohort", ""))
    support, queries = request.get("support") or [], request.get("queries") or []
    if not isinstance(support, list) or not isinstance(queries, list):
        raise EngineError("INVALID_REQUEST", "support and queries must be lists")
    if not queries:
        raise EngineError("NO_QUERIES", "at least one query clip is required")
    if len(queries) > MAX_QUERIES:
        raise EngineError("TOO_MANY_QUERIES", f"at most {MAX_QUERIES} query clips per request")
    rows_s, rows_q = _clip_rows(support, "support", rest, cohort), _clip_rows(queries, "queries", rest, cohort)
    allrows = pd.DataFrame(rows_s + rows_q, columns=ROW_COLUMNS)  # one typed table, also when support is empty
    s, q = allrows.iloc[:len(rows_s)].copy(), allrows.iloc[len(rows_s):].copy()
    if allrows.order.duplicated().any():
        raise EngineError("DUPLICATE_ORDER", "clip order values must be unique within the session")
    if (allrows.end_s <= allrows.start_s).any():
        raise EngineError("INVALID_CHRONOLOGY", "every clip must end after it starts")
    srt = allrows.sort_values("order")
    if (srt.start_s.to_numpy()[1:] < srt.end_s.to_numpy()[:-1]).any():
        raise EngineError("INVALID_CHRONOLOGY", "clips overlap or are out of order in time")
    if len(s) and (s.order > 10).any():
        raise EngineError("SUPPORT_OUTSIDE_CALIBRATION_WINDOW", "support clips must have order <= 10")
    if (q.order <= 10).any():
        raise EngineError("QUERY_OUTSIDE_VALIDATED_RANGE", "queries must be later clips (order > 10), as validated")
    if len(s) and (q.start_s < s.end_s.max()).any():
        raise EngineError("QUERY_BEFORE_SUPPORT_END", "queries must start after the last support clip ends")
    if (q.exposure != 1).any():
        raise EngineError("QUERY_REPEAT_EXPOSURE", "queries must be first exposures, as validated")
    if len(s) and q.video.isin(s.video).any():
        raise EngineError("QUERY_VIDEO_IN_SUPPORT", "a query video already appears in the support clips")
    return s, q, budget


# ---------------------------------------------------------------- fitted population model (exact M18 path)
class Population:
    """M18 fitted on training rows: per-coordinate median-baseline penalties chosen on the (non-eye) training rows,
    out-of-fold M13 rest calibrators and robust EB rules. Mirrors reliability_intervals.fit_m18 line for line."""

    def __init__(self, pool: pd.DataFrame, cfg: dict):
        if len(pool) < 30 or pool.participant_id.nunique() < 2:
            raise EngineError("INSUFFICIENT_TRAINING", "too few training rows")
        self.pool, self.cfg = pool, cfg
        stim = pd.Series(True, index=pool.index)
        alpha_s, _ = select_alphas(pool, cfg)
        alpha_ne, _ = select_alphas(pool, cfg, outcomes=sm.NON_EYE_OUTCOMES)
        self.alpha = np.where(np.isnan(alpha_ne), alpha_s, alpha_ne)
        self.baseline = partial(common_median, alphas=self.alpha)
        self.scale = sm.scale_for(pool)
        self.rest_m, self.rules, _, _ = rr.train_m13_calibrators(
            pool, stim, cfg, TASK, True, self.scale, self.baseline,
            folds_fn=sm.folds, predictions_fn=sm.predictions, sessions_fn=sm.sessions, eb_penalty_fn=sm.eb_penalty)

    def residualize(self, held: pd.DataFrame):
        """(normalized residual, baseline prediction in target units) for held rows of new participants."""
        if set(self.pool.participant_id) & set(held.participant_id):
            raise EngineError("ID_LEAKAGE", "a held participant also appears in the training data")
        y, fit_scale, _ = self.baseline(self.pool, held, self.cfg, TASK, True)
        base = y * fit_scale
        residual = pd.DataFrame((held[TARGETS].to_numpy(float) - base) / self.scale, columns=TARGETS, index=held.index)
        return residual, base


def _session_core(pop, support, q, residual, budgets):
    prior = rr.predict_rest(pop.rest_m, {rc: rr.rest_value_from(q, rc) for rc in REST})
    shift = {k: rr.apply_eb(support, residual, k, prior, pop.rules) for k in budgets}
    diag = {k: rel.diagnostics(support, residual, prior, pop.rules, k) for k in budgets}
    return prior, shift, diag


def evaluation_records(pop: Population, test: pd.DataFrame, budgets=rel.BUDGETS):
    """Held sessions with known query targets (evaluation only): errors and diagnostics at every budget."""
    residual, _ = pop.residualize(test)
    stim = pd.Series(True, index=test.index)
    out = []
    for support, q in sm.sessions(test, stim, stim, True):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        _, shift, diag = _session_core(pop, support, q, residual, budgets)
        base = residual.loc[q.index].to_numpy(dtype=float)
        out.append({"pid": str(q.participant_id.iloc[0]), "index": q.index.to_numpy(),
                    "err": {k: np.abs(base - shift[k]) for k in budgets},
                    "loo": {k: diag[k][0] for k in budgets}, "raw": {k: diag[k][1] for k in budgets},
                    "usable_support": {k: int(len(diag[k][0])) for k in budgets}})
    return out


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, cfg: dict | None = None):
        self.cfg = config() | (cfg or {})
        self.population = None
        self.calibration = None
        self.fit_report = None
        self.reference = "caller-supplied training table"

    def fit(self, frame: pd.DataFrame) -> dict:
        frame = validate_training(frame)
        self.population = Population(frame, self.cfg)
        folds = sm.folds(frame, CALIBRATION_FOLDS, "reliability-cal", self.cfg["seed"])
        cal_recs = []
        for f in sorted(folds.unique()):
            cal_recs += evaluation_records(Population(frame[folds != f], self.cfg), frame[folds == f])
        if len({r["pid"] for r in cal_recs}) < 5:
            raise EngineError("INSUFFICIENT_CALIBRATION", "fewer than 5 calibration participants have usable sessions")
        self.calibration = {k: rel.calibrate(cal_recs, k) for k in rel.BUDGETS}
        self.fit_report = {"training_rows": int(len(frame)), "training_participants": int(frame.participant_id.nunique()),
                           "calibration_sessions": len(cal_recs),
                           "calibration_participants": len({r["pid"] for r in cal_recs}),
                           "conformal_cap_hits": {str(k): int(c["caps"]) for k, c in self.calibration.items()},
                           "scale_fallbacks": {str(k): int(c["fallbacks"]) for k, c in self.calibration.items()},
                           "rest_calibrated_coordinates": sorted(TARGETS[j] for j in self.population.rest_m)}
        return self.fit_report

    def _require_fit(self):
        if self.population is None:
            raise EngineError("NOT_FITTED", "the engine has not been fitted")

    def predict(self, request: dict) -> dict:
        self._require_fit()
        support, queries, k = parse_request(request)
        cohorts = sorted(self.population.pool.cohort.astype(str).unique())
        if str(request.get("cohort", "")) not in cohorts:
            raise EngineError("UNKNOWN_COHORT", "cohort must be one present in the training data (validated setting)",
                              {"training_cohorts": cohorts})
        cap = capabilities()["budgets"][str(k)]
        repeats = int(support.exposure.ne(1).sum())
        support = support[support.exposure.eq(1)]  # as sm.sessions: only first exposures calibrate
        rows = pd.concat([support, queries])
        residual, base = self.population.residualize(rows)
        residual.loc[queries.index] = np.nan  # query targets are unknown by construction
        prior, shift, diag = _session_core(self.population, support, queries, residual, (k,))
        c = self.calibration[k]
        loo, raw = diag[k]
        sigma = rel.scales(loo, raw, c["tau"], c["tau_raw"])
        arm = cap["intervals"]
        warnings = [f"{repeats} repeated-exposure support clip(s) ignored (only first exposures calibrate)"] if repeats else []
        if arm not in ("personal", "global"):
            warnings.append(f"intervals unavailable at budget {k}: {cap['reason']}")
        usable = support[support.order.le(k)]
        n_obs = {t: int(usable[t].notna().sum()) for t in TARGETS}
        if k and len(usable) == 0:
            warnings.append(f"no support clip falls in nominal slots 1..{k}: prediction uses population and rest only")
        rest_used = sorted({spec for spec in REST if np.isfinite(rr.rest_value_from(queries, spec))})
        rest_coords = sorted(TARGETS[j] for j in self.population.rest_m)
        if not rest_used:
            warnings.append("no resting features given: rest priors are zero (population level)")
        seen_v, seen_t = set(self.population.pool.video), set(self.population.pool.theme)
        if new_v := sorted(set(queries.video) - seen_v):
            warnings.append(f"{len(new_v)} query video(s) never seen in training: their stimulus effect comes from "
                            "theme, category and order only. Budget-5 intervals stayed calibrated for new themes on "
                            "H100 (double-unseen), other budgets are untested for unseen stimuli")
        if new_t := sorted(set(queries.theme) - seen_t):
            warnings.append(f"{len(new_t)} query theme(s) never seen in training")
        out_q = []
        bq = base[len(support):]
        for i, (idx, qrow) in enumerate(queries.iterrows()):
            coords = {}
            for j, t in enumerate(TARGETS):
                center_z = float(shift[k][j])
                pred = float(bq[i, j] + self.population.scale[j] * center_z)
                item = {"modality": MODALITY[t], "prediction": _num(pred), "normalized_residual": _num(center_z),
                        "support_observations": n_obs[t]}
                if arm in ("personal", "global"):
                    for lv in rel.LEVELS:
                        w = float(c["mult"][(arm, lv)][j] * sigma[arm][j])
                        item[f"interval{int(lv * 100)}"] = [_num(pred - self.population.scale[j] * w),
                                                            _num(pred + self.population.scale[j] * w)]
                coords[t] = item
            out_q.append({"order": int(qrow.order), "video": qrow.video, "coordinates": coords})
        reliability = {"available": bool(cap["flag"])}
        if cap["flag"]:
            s = rel.score(c["mult"], sigma)
            cs = c["calibration_scores"]
            reliability |= {"score": s, "calibration_percentile": float(100 * np.mean(cs <= s)),
                            "caution_threshold": float(np.quantile(cs, CAUTION_QUANTILE)),
                            "flag": "caution" if s > np.quantile(cs, CAUTION_QUANTILE) else "typical",
                            "meaning": "score = mean 90% half-width (normalized units); 'caution' = above the 75th "
                                       "percentile of calibration sessions. It ranks sessions; it is not a probability."}
        else:
            reliability["reason"] = cap["reason"]
        return {
            "status": "ok", "task": "pre-video prediction of 10 normalized physiological coordinates (no eye data)",
            "budget": {"nominal_slots": k, "usable_support_clips": int(len(usable)), "observations_by_target": n_obs},
            "rest": {"features_given": rest_used, "rest_calibrated_targets": rest_coords},
            "interval_type": arm, "levels": [int(lv * 100) for lv in rel.LEVELS], "queries": out_q,
            "reliability": reliability, "warnings": warnings, "capability": cap,
            "provenance": {"point_predictor": "M18 (eye-free fork of research/h100 at 56bb131)",
                           "engine_code_sha256": code_fingerprint(), "fit": self.fit_report},
            "passport": passport(k, cap, n_obs, int(len(usable)), rest_used, bool(new_v or new_t), warnings,
                                 self.reference, self.fit_report),
            "units": "prediction and intervals are in each target's feature units; normalized_residual is the "
                     "personal offset in population-scale units. Research coordinates, not clinical measurements."}


def _status(evidence_ids) -> str:
    if any(e.startswith("REL-H100") or e.startswith("PRED-") for e in evidence_ids):
        return "historical_pipeline_h100"
    return "locally_tested_exposed" if any(e.startswith("REL-C2") for e in evidence_ids) else "not_evaluated"


def passport(k, cap, n_obs, usable, rest_used, unseen_stimulus, warnings, reference, fit_report) -> dict:
    """Reliability Passport: what this prediction is, what it rests on, and what it is not. Machine-readable.

    Evidence statuses describe the *method* as measured on HABS data (aggregate receipts, evidence.json); the
    `instance` block says what this particular fitted engine was trained on. Neither is a guarantee of correctness:
    interval coverage is an empirical, marginal, per-coordinate property of evaluated populations.
    """
    by_modality = {m: int(sum(n_obs[t] for t in TARGETS if MODALITY[t] == m)) for m in sorted(set(MODALITY.values()))}
    intervals = cap["intervals"]
    h = cap.get("h100_eyefree")
    if h:  # the eye-free pipeline's own H100 evidence (E3-E5) replaces the historical-pipeline statuses
        rank = {"measured": "measured_eyefree_h100", "not_resolved": "not_resolved_eyefree_h100"}.get(h["ranking_and_flag"],
                                                                                                         "unsupported")
        allc = capabilities()
        status = {
            "point_prediction": "measured_eyefree_h100",
            "intervals": ("unsupported" if intervals not in ("personal", "global") else
                          {"measured": "measured_eyefree_h100", "not_resolved": "not_resolved_eyefree_h100"}.get(
                              h["intervals"], "unsupported")),
            "session_ranking": rank if cap["flag"] else "unsupported",
            "caution_threshold_75th_percentile": rank if cap["flag"] else "unsupported",
            "unseen_stimulus": ("reported_not_gated_h100" if k == 5 else "not_evaluated") if unseen_stimulus else None,
            # E5 judged budgets 0 and 5 only
            "new_cohort": ("evaluated_limited_eyefree_h100" if "h100_eyefree_transfer" in allc and k in (0, 5)
                           else "not_evaluated"),
            "eye_free_raw_extraction": ("measured_eyefree_h100" if allc.get("eyefree_parity", {}).get("E3") == "identical"
                                        else "tested_on_synthetic_data"),
            "additional_calibration_targeting": "unsupported",
        }
    else:
        status = None
    status = status or {
        "point_prediction": "historical_pipeline_h100" if k == 5 else _status(cap["evidence"]),
        "intervals": (_status(cap["evidence"]) if intervals in ("personal", "global") else "unsupported"),
        "session_ranking": ("historical_pipeline_h100" if k == 5 else _status(cap["evidence"])) if cap["flag"] else "unsupported",
        "caution_threshold_75th_percentile": "locally_tested_exposed" if cap["flag"] else "unsupported",
        "unseen_stimulus": ("reported_not_gated_h100" if k == 5 else "not_evaluated") if unseen_stimulus else None,
        "new_cohort": "not_evaluated",
        "eye_free_raw_extraction": "tested_on_synthetic_data",
        "additional_calibration_targeting": "unsupported",
    }
    synthetic = str(reference).startswith("synthetic")
    return {
        "schema": "physiotrust.passport/1",
        "model": {"point_predictor": "M18, eye-free fork", "source_revision": SOURCE_REVISION,
                  "engine_code_sha256": code_fingerprint()},
        "protocol": {"task": TASK, "session": "Day-2 session protocol", "support": "first exposures with order <= budget",
                     "queries": "later clips (order > 10), first exposures, after the support window",
                     "evaluated_budgets": list(rel.BUDGETS), "interval_levels": [int(lv * 100) for lv in rel.LEVELS]},
        "inputs": {"modalities": ["EEG", "ECG", "EDA", "Respiration"], "eye_data": "rejected",
                   "rest_features_given": rest_used, "nominal_budget": k, "usable_support_clips": usable,
                   "support_observations_by_modality": by_modality},
        "outputs": {"intervals": intervals,
                    "interval_meaning": ("empirical marginal coverage per coordinate on the evaluated populations; "
                                         "not a probability that this prediction is correct"),
                    "reliability_score": ("mean 90% half-width; ranks sessions; not a probability" if cap["flag"]
                                          else None)},
        "evidence_status": {key: value for key, value in status.items() if value is not None},
        "evidence_ids": list(cap["evidence"]) + list((h or {}).get("evidence", [])),
        "status_vocabulary": EVIDENCE_STATUS,
        "instance": {"reference_population": reference,
                     "status": "synthetic_demonstration_only" if synthetic else "fitted_by_caller",
                     "training_participants": (fit_report or {}).get("training_participants")},
        "limitations": ["exposed development populations only; no independent holdout",
                        "coverage is marginal (per coordinate, pooled over sessions), not conditional on this session",
                        "nominal calibration slots are not acquisition time",
                        "research coordinates, not clinical measurements; no emotion, attention or memory output"],
        "unvalidated_conditions": list(warnings) + (
            ["the caution threshold was measured on pooled H100 sessions, not under cohort shift"]
            if status.get("caution_threshold_75th_percentile") == "measured_eyefree_h100" else []),
    }


def _num(x):
    return float(x) if np.isfinite(x) else None
