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
ALLOWED_CLIP_KEYS = frozenset((*CLIP_FIELDS, "observed"))
REQUEST_FIELDS = frozenset(("budget", "day", "cohort", "rest", "support", "queries", "assurance"))
INSTANCE_KINDS = frozenset(("caller_supplied", "synthetic_demonstration"))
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
    "construction_checked_e13": ("the served interval rule differs from the H100-evaluated one (E13 fallback or "
                                 "declared gain envelope): checked by construction on synthetic perturbations at "
                                 "budget 5, exposed population; not an H100 evaluation of this rule"),
    "historical_pipeline_h100": ("measured on H100 under a pre-registered protocol with the historical extraction, which "
                                 "also read eye streams (exposed population); used only where no eye-free H100 evidence "
                                 "exists"),
    "reported_not_gated_h100": "reported on H100 with the historical extraction, not decided by a pre-registered rule",
    "measured_eyefree_h100": ("measured on H100 with the eye-free raw pipeline under a pre-registered rule (E3-E5; exposed "
                              "population, not independent confirmation)"),
    "not_resolved_eyefree_h100": ("evaluated on H100 with the eye-free raw pipeline; intervals stayed calibrated but the "
                                  "pre-registered personal-versus-one-size gain was not resolved (95% interval includes 0)"),
    "evaluated_limited_eyefree_h100": ("evaluated on HABS for held-out cohorts with stimuli shared with training (Day 2: "
                                       "cohorts 2-3, E5; Day 1: cohorts 2-5, E6b, where calibration did not transfer to "
                                       "every cohort); the engine still accepts only cohorts present in its training data"),
    "measured_eyefree_habs": ("measured on the HABS runner (CPU; no GPU use claimed) with the eye-free raw pipeline "
                              "under a pre-registered rule (E6a, Day 1; exposed population, not independent confirmation)"),
    "not_resolved_eyefree_habs": ("evaluated on the HABS runner (CPU) with the eye-free raw pipeline (E6a, Day 1); "
                                  "intervals stayed calibrated but the pre-registered personal gain was not resolved"),
    "not_supported_eyefree_habs": ("evaluated on the HABS runner (CPU) with the eye-free raw pipeline under a "
                                   "pre-registered rule and not supported (E8; exposed population); the engine does not "
                                   "offer it"),
    "locally_tested_exposed": ("measured on local C2 features from the historical extraction, eye columns removed "
                               "before the engine (pre-registered, exposed, exploratory)"),
    "tested_on_synthetic_data": "verified by tests on synthetic recordings only; no HABS measurement",
    "synthetic_demonstration_only": "this fitted instance was trained on synthetic data: its numbers illustrate the method",
    "unverified_configuration": ("engine configuration overrides the frozen evaluated protocol; HABS method evidence "
                                 "statuses do not apply to this output"),
    "degraded_calibration": ("this fitted instance encountered calibration cap hits, scale fallbacks, non-finite "
                             "multipliers, or degenerate calibration scores; computational output is not scientifically "
                             "validated"),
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


def _degradation_warnings(by_modality: dict, k: int, applicability: dict | None = None,
                          fallback_applied: bool = False) -> list:
    """Unvalidated conditions from E10 (synthetic perturbations, positive budgets) and E13 (synthetic gains on real
    recordings, every budget: without support the prediction is anchored on the training population's acquisition)."""
    deg = capabilities().get("degradation") or {}
    gi = capabilities().get("gain_identifiability")
    out = []
    if gi and applicability:
        open_ = sorted(t for t, a in applicability.items()
                       if a["status"] in ("assumes_stable_acquisition", "absolute_level_not_identifiable",
                                          "unsupported_no_known_gain_law"))
        if open_:
            invariant = ", ".join(sorted(t for t, c in gi["classes"].items() if c == "invariant"))
            out.append(f"a sensor gain change can alter these targets, and in the worst case the supplied data cannot "
                       f"tell it from a genuine individual difference (E13 measured the changes on 20 real recordings at "
                       f"synthetic gains 0.5-2): {', '.join(open_)}; gain-invariant on these recordings: {invariant}; "
                       f"see target_applicability for the route at this budget")
    if k <= 0 or not (deg or gi):
        return out
    out += [] if not deg else [f"no usable support for {m} at this budget: its intervals may under-cover (in E10, removing a modality's "
           f"calibration clips made its own intervals under-cover for EEG and respiration; not observed for ECG or EDA)"
           for m, n in sorted(by_modality.items()) if n == 0]
    if deg.get("H3_resp_gain") == "under_covers":
        out.append("a respiration-belt gain change (synthetic x2) between calibration and use was not detected by the "
                   "personal reliability score and broke respiration intervals (E10); other sensors untested")
    if gi:
        if any(n == 0 for n in by_modality.values()) and not fallback_applied:
            out.append("in an E13 construction check on synthetic drops, intervals calibrated for the information actually "
                       "supplied restored coverage for a modality without support; it is not applied to this request "
                       "(request assurance mode 'e13_maf' to apply it)")
    return out


# ---------------------------------------------------------------- assurance contract (SINGULARITY S1)
ASSURANCE_MODES = ("frozen", "e13_maf")
ACQUISITION_DECLARATIONS = ("unspecified", "stable", "unknown", "declared_gain_range")
ASSURANCE_KEYS = frozenset(("mode", "acquisition", "gain_range"))
RESP_AMP = "resp_log_amplitude"  # the one exposed target with a measured exact gain law (E13: log1p(g*expm1(v)))
# the rest feature feeding each rest prior was measured directly in E13 only for respiration amplitude
REST_CLASS_MEASURED = frozenset(("rest_resp_log_amplitude",))


def parse_assurance(request: dict) -> dict:
    """Optional `assurance` block: interval mode and the caller's acquisition declaration. Default = frozen behaviour."""
    raw = request.get("assurance")
    if raw is None:
        return {"mode": "frozen", "acquisition": "unspecified", "gain_range": None}
    if not isinstance(raw, dict) or set(raw) - ASSURANCE_KEYS:
        raise EngineError("INVALID_ASSURANCE", f"assurance must be an object with keys among {sorted(ASSURANCE_KEYS)}")
    mode, acq = raw.get("mode", "frozen"), raw.get("acquisition", "unspecified")
    if mode not in ASSURANCE_MODES:
        raise EngineError("INVALID_ASSURANCE", f"assurance.mode must be one of {list(ASSURANCE_MODES)}")
    if acq not in ACQUISITION_DECLARATIONS:
        raise EngineError("INVALID_ASSURANCE", f"assurance.acquisition must be one of {list(ACQUISITION_DECLARATIONS)}")
    gr = raw.get("gain_range")
    if acq == "declared_gain_range":
        ok = (isinstance(gr, list) and len(gr) == 2 and all(_is_finite_number(v) for v in gr)
              and 0 < float(gr[0]) < 1 < float(gr[1]))
        if not ok:
            raise EngineError("INVALID_ASSURANCE", "declared_gain_range needs gain_range [low, high] with 0 < low < 1 < high")
        gr = (float(gr[0]), float(gr[1]))
    elif gr is not None:
        raise EngineError("INVALID_ASSURANCE", "gain_range is only allowed with acquisition 'declared_gain_range'")
    return {"mode": mode, "acquisition": acq, "gain_range": gr}


def target_applicability(k: int, by_modality: dict, rest_used, rest_m: dict, assurance: dict) -> dict:
    """Per target: which information the prediction rests on, how acquisition gain can enter it, and what follows.

    For a log-additive target (respiration amplitude) a session gain that stays constant from calibration to query is
    an offset, which the robust EB step partly absorbs. For gain-sensitive targets the effect is not a constant offset
    (EEG: a tail of trials through the quality mask; EDA: nonlinear), so calibration does not remove it. Without
    support the prediction is anchored on the training population, so budget 0 is not acquisition-invariant. Classes
    come from E13 (20 real recordings, synthetic gains 0.5-2)."""
    gi = capabilities().get("gain_identifiability") or {}
    classes = gi.get("classes", {})
    acq, gr = assurance["acquisition"], assurance["gain_range"]
    eeg_mech = capabilities().get("eeg_gain_mechanism")
    used = set(rest_used)
    out = {}
    for j, t in enumerate(TARGETS):
        cls = classes.get(t, "not_measured")
        support = k > 0 and by_modality.get(MODALITY[t], 0) > 0
        feat = rest_m[j][4] if j in rest_m else None
        rest = feat is not None and feat in used
        info = "calibration_support" if support else ("rest_prior" if rest else "population_only")
        if cls == "invariant":
            route, status = "none on the tested gain range [0.5, 2]", "supported"
        else:
            if support and cls == "log_additive":
                route = ("a gain change between the calibration clips and the query; a constant session gain is an "
                         "offset that calibration partly absorbs")
            elif support:
                route = ("a gain change between the calibration clips and the query, and this session's acquisition "
                         "scale relative to the training population (the effect is not a constant offset, so "
                         "calibration does not remove it)")
            elif rest:
                route = ("this session's acquisition scale relative to the training population, partly absorbed by a "
                         "rest prior that is itself gain-exposed, and any change between rest and query")
            else:
                route = "this session's acquisition scale relative to the training population"
            if acq == "stable":
                status = "supported_under_declared_stability"
            elif acq == "unknown":
                status = "absolute_level_not_identifiable"
            elif acq == "declared_gain_range":
                status = "envelope_applied" if t == RESP_AMP else "unsupported_no_known_gain_law"
            else:
                status = "assumes_stable_acquisition"
        item = {"information": info, "gain_class": cls, "gain_route": route, "status": status}
        if MODALITY[t] == "EEG" and eeg_mech and cls != "invariant":
            item["gain_mechanism"] = eeg_mech["cause"] + " (E14, synthetic gains on real windows)"
        if rest:
            item["rest_feature"] = feat
            item["rest_feature_gain_class"] = ("measured_log_additive" if feat in REST_CLASS_MEASURED
                                               else f"inferred_from_target:{cls}")
        if status == "envelope_applied":
            item["envelope_gain_ratio"] = max(gr[1], 1.0 / gr[0])
        out[t] = item
    return out


def maf_halfwidths(c_k: dict, c_0: dict, mult_pop: dict, sig_k: dict, sig_0: dict, modality_support: dict,
                   rest_ok: list, level: float):
    """E13 modality-aware fallback (campaign_e13.halves, FREEZE_E13 A1): per coordinate, the budget-k personal
    half-width if its modality has support; else the budget-0 personal half-width if it has no rest prior spec or its
    rest feature is present; else the population |residual| quantile. Returns (half-widths, level used: 0/1/2)."""
    h = c_k["mult"][("personal", level)] * sig_k["personal"]
    used = np.zeros(len(TARGETS), dtype=int)
    for j, t in enumerate(TARGETS):
        if modality_support[MODALITY[t]] > 0:
            continue
        if rest_ok[j]:
            h[j], used[j] = c_0["mult"][("personal", level)][j] * sig_0["personal"][j], 1
        else:
            h[j], used[j] = mult_pop[level][j], 2
    return h, used


def population_multipliers(cal_recs: list) -> tuple[dict, np.ndarray]:
    """Population-interval quantiles of |population residual| (participant-cluster), as E13 fit_fold; cap hits are
    kept per target so that only coordinates actually served by the population route can be degraded."""
    out, caps = {}, np.zeros(len(TARGETS), dtype=int)
    for level in rel.LEVELS:
        m = np.full(len(TARGETS), np.nan)
        for j in range(len(TARGETS)):
            m[j], cap = rel.ri.cluster_quantile([r["err_pop"][:, j] for r in cal_recs], level)
            caps[j] += int(cap)
        out[level] = m
    return out, caps


def _day1_failed() -> list:
    return list(capabilities().get("h100_eyefree_transfer", {}).get("day1", {}).get("calibration_failed_cohorts", []))


def code_fingerprint() -> str:
    """sha256 over the engine and fork sources (POSIX-sorted paths), reported with every prediction."""
    h = hashlib.sha256()
    paths = sorted([*HERE.glob("*.py"), *HERE.glob("method/*.py"), *HERE.glob("method/*.json"), HERE / "capabilities.json"],
                   key=lambda p: p.relative_to(HERE).as_posix())
    for p in paths:
        h.update(p.relative_to(HERE).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def _cfg_equal(a, b) -> bool:
    """Strict structural equality for protocol values (prevents Python bool==int coercion, e.g. True == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_cfg_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_cfg_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def config_overrides(cfg: dict) -> dict:
    """Keys in `cfg` that differ from (or are missing from) the frozen evaluated protocol."""
    frozen = config()
    overrides = {k: v for k, v in cfg.items() if k not in frozen or not _cfg_equal(frozen[k], v)}
    for k in frozen:
        if k not in cfg:
            overrides[k] = "<missing>"
    return overrides


# ---------------------------------------------------------------- input validation
def eye_columns(columns) -> list[str]:
    return [str(c) for c in columns if EYE.search(str(c))]


def _nested_keys(obj, prefix: str = "") -> list[tuple[str, str]]:
    """Collect every (leaf_key, dotted_path) inside nested dicts/lists so forbidden keys cannot hide in nested structures."""
    found: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            path = f"{prefix}.{ks}" if prefix else ks
            found.append((ks, path))
            found.extend(_nested_keys(v, path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_nested_keys(item, f"{prefix}[{i}]"))
    return found


def _is_finite_number(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float, np.integer, np.floating)) and bool(np.isfinite(float(v)))


def _exact_positive_int(v) -> int | None:
    if not _is_finite_number(v):
        return None
    fv = float(v)
    if not fv.is_integer() or fv < 1:
        return None
    return int(fv)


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
    bad_type = [c for c in numeric if not pd.api.types.is_numeric_dtype(frame[c]) or pd.api.types.is_bool_dtype(frame[c])]
    if bad_type:
        raise EngineError("NON_NUMERIC_COLUMNS", "these columns must be numeric", {"columns": bad_type})
    values = frame[TARGETS].to_numpy(float)
    if np.isinf(values).any():
        raise EngineError("NON_FINITE_TARGETS", "targets must be finite or missing (NaN), never infinite")
    rest_present = [c for c in REST if c in frame.columns]
    if rest_present and np.isinf(frame[rest_present].to_numpy(float)).any():
        raise EngineError("NON_FINITE_REST", "rest features must be finite or missing (NaN), never infinite")
    if frame.participant_id.isna().any() or frame[["day", "order", "start_s", "end_s", "duration", "exposure"]].isna().any().any():
        raise EngineError("MISSING_KEYS", "participant_id, day, order, start_s, end_s, duration and exposure must be present on every row")
    if frame.cohort.isna().any() or frame.cohort.astype(str).str.strip().eq("").any():
        raise EngineError("INVALID_COHORT", "cohort must be a non-empty value on every training row")
    timing = frame[["day", "order", "start_s", "end_s", "duration", "exposure"]].to_numpy(float)
    if not np.isfinite(timing).all():
        raise EngineError("NON_FINITE_TIMING", "day, order, start_s, end_s, duration and exposure must be finite")
    day_vals = frame.day.to_numpy(float)
    if (day_vals < 1).any() or not np.all(np.equal(np.mod(day_vals, 1), 0)):
        raise EngineError("INVALID_DAY", "day values must be positive integers")
    if (frame.end_s <= frame.start_s).any():
        raise EngineError("INVALID_CHRONOLOGY", "every clip must end after it starts")
    if (frame.duration <= 0).any():
        raise EngineError("INVALID_DURATION", "every clip duration must be strictly positive")
    ord_vals = frame.order.to_numpy(float)
    exp_vals = frame.exposure.to_numpy(float)
    if (ord_vals < 1).any() or not np.all(np.equal(np.mod(ord_vals, 1), 0)):
        raise EngineError("INVALID_ORDER", "clip order values must be positive integers")
    if (exp_vals < 1).any() or not np.all(np.equal(np.mod(exp_vals, 1), 0)):
        raise EngineError("INVALID_EXPOSURE", "clip exposure values must be positive integers")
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
        extra = sorted(set(clip) - ALLOWED_CLIP_KEYS)
        if extra:
            raise EngineError("UNEXPECTED_FIELDS", f"{kind}[{i}] contains unexpected fields", {"fields": extra})
        miss = [f for f in CLIP_FIELDS if clip.get(f) is None]
        if miss:
            raise EngineError("MISSING_CLIP_FIELDS", f"{kind}[{i}] lacks required fields", {"fields": miss})
        row = {"participant_id": REQUEST_PID, "day": 2, "cohort": cohort}
        order = _exact_positive_int(clip["order"])
        if order is None:
            raise EngineError("INVALID_ORDER", f"{kind}[{i}].order must be a positive integer")
        exposure = _exact_positive_int(clip["exposure"])
        if exposure is None:
            raise EngineError("INVALID_EXPOSURE", f"{kind}[{i}].exposure must be a positive integer")
        row["order"], row["exposure"] = float(order), float(exposure)
        for f in ("start_s", "end_s", "duration"):
            if not _is_finite_number(clip[f]):
                raise EngineError("NON_FINITE_TIMING", f"{kind}[{i}].{f} must be a finite number")
            row[f] = float(clip[f])
        if row["start_s"] < 0:
            raise EngineError("INVALID_CHRONOLOGY", f"{kind}[{i}].start_s must be non-negative")
        if row["duration"] <= 0:
            raise EngineError("INVALID_DURATION", f"{kind}[{i}].duration must be strictly positive")
        for f in ("video", "theme", "category"):
            val = clip[f]
            if not isinstance(val, str) or not val.strip():
                raise EngineError("INVALID_CLIP", f"{kind}[{i}].{f} must be a non-empty string")
            row[f] = val
        observed = clip.get("observed")
        if observed is None:
            observed = {}
        if not isinstance(observed, dict):
            raise EngineError("INVALID_CLIP", f"{kind}[{i}].observed must be an object of target values")
        if kind == "queries" and observed:
            raise EngineError("QUERY_TARGETS_GIVEN", "query clips must not carry measured targets (pre-video task)")
        unknown = sorted(set(observed) - set(TARGETS))
        if unknown:
            raise EngineError("UNKNOWN_TARGETS", "unknown target names in support clip", {"targets": unknown})
        for t in TARGETS:
            v = observed.get(t)
            if v is not None and not _is_finite_number(v):
                raise EngineError("INVALID_TARGET_VALUE", f"{kind}[{i}].{t} must be a finite number or null")
            row[t] = np.nan if v is None else float(v)
        row.update({c: rest.get(c, np.nan) for c in REST})
        rows.append(row)
    return rows


def parse_request(request: dict) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Build (support, queries, budget) from a JSON-style request. Rejects anything outside the validated protocol."""
    if not isinstance(request, dict):
        raise EngineError("INVALID_REQUEST", "request must be a JSON object")
    all_keys = _nested_keys(request)
    if eye := [path for leaf, path in all_keys if EYE.search(leaf)]:
        raise EngineError("EYE_DATA_REJECTED", "eye-tracking fields are not accepted", {"fields": eye[:20]})
    if ident := [path for leaf, path in all_keys if IDENTIFIER.search(leaf)]:
        raise EngineError("IDENTIFIER_REJECTED", "requests must not contain participant identifiers", {"fields": ident[:20]})
    extra_top = sorted(set(request) - REQUEST_FIELDS)
    if extra_top:
        raise EngineError("UNEXPECTED_FIELDS", "request contains unexpected top-level fields", {"fields": extra_top})
    budget = request.get("budget")
    if type(budget) is not int or budget not in rel.BUDGETS:
        raise EngineError("UNSUPPORTED_BUDGET", f"budget must be one of {list(rel.BUDGETS)} nominal support slots",
                          {"budget": budget})
    day = request.get("day", 2)
    if type(day) is not int or day != 2:
        raise EngineError("UNSUPPORTED_CONFIGURATION", "only the validated Day-2 session protocol is supported")
    rest = request.get("rest")
    if rest is None:
        rest = {}
    if not isinstance(rest, dict):
        raise EngineError("INVALID_REQUEST", "rest must be an object of resting feature values")
    unknown = sorted(set(rest) - set(REST))
    if unknown:
        raise EngineError("UNKNOWN_REST_FEATURES", "unknown rest feature names", {"features": unknown})
    bad = [k for k, v in rest.items() if v is not None and not _is_finite_number(v)]
    if bad:
        raise EngineError("INVALID_REST_VALUE", "rest features must be finite numbers or null", {"features": bad})
    rest = {k: (np.nan if v is None else float(v)) for k, v in rest.items()}
    raw_cohort = request.get("cohort", "")
    if not isinstance(raw_cohort, str) or not raw_cohort.strip():
        raise EngineError("INVALID_COHORT", "cohort must be a non-empty string")
    cohort = raw_cohort
    support = [] if request.get("support") is None else request["support"]
    queries = [] if request.get("queries") is None else request["queries"]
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
    if (len(s) and s.duplicated(subset=["video", "exposure"]).any()) or q.duplicated(subset=["video", "exposure"]).any():
        raise EngineError("DUPLICATE_OBSERVATION", "duplicate (video, exposure) observations are not allowed in one session")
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
                    "usable_support": {k: int(len(diag[k][0])) for k in budgets},
                    "err_pop": np.abs(base)})
    return out


# ---------------------------------------------------------------- engine
def _training_summary_digest(frame: pd.DataFrame) -> str:
    """Aggregate-only digest of training table shape, cohorts, and target moments (never hashes participant IDs)."""
    payload = {
        "rows": int(len(frame)),
        "participants": int(frame.participant_id.nunique()),
        "cohorts": sorted(frame.cohort.astype(str).unique()),
        "days": sorted(int(d) for d in frame.day.unique()),
        "target_means": [None if not np.isfinite(m) else round(float(m), 8)
                         for m in frame[TARGETS].mean(skipna=True).to_numpy(float)],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class Engine:
    def __init__(self, cfg: dict | None = None):
        self.cfg = config() | (cfg or {})
        self.population = None
        self.calibration = None
        self.fit_report = None
        self._instance_origin: str | None = None
        self._fit_cfg_overrides: dict = {}
        self.reference = "caller-supplied training table"

    def fit(self, frame: pd.DataFrame, *, instance_kind: str = "caller_supplied",
            reference_label: str | None = None) -> dict:
        if instance_kind not in INSTANCE_KINDS:
            raise EngineError("INVALID_INSTANCE_KIND", f"instance_kind must be one of {sorted(INSTANCE_KINDS)}")
        validated = validate_training(frame)
        # Transactional installation: build every artifact locally before replacing any instance state.
        overrides = config_overrides(self.cfg)
        pop = Population(validated, self.cfg)
        folds = sm.folds(validated, CALIBRATION_FOLDS, "reliability-cal", self.cfg["seed"])
        cal_recs = []
        for f in sorted(folds.unique()):
            cal_recs += evaluation_records(Population(validated[folds != f], self.cfg), validated[folds == f])
        if len({r["pid"] for r in cal_recs}) < 5:
            raise EngineError("INSUFFICIENT_CALIBRATION", "fewer than 5 calibration participants have usable sessions")
        calibration = {k: rel.calibrate(cal_recs, k) for k in rel.BUDGETS}
        population_mult, population_caps = population_multipliers(cal_recs)
        fit_report = {
            "training_rows": int(len(validated)),
            "training_participants": int(validated.participant_id.nunique()),
            "calibration_sessions": len(cal_recs),
            "calibration_participants": len({r["pid"] for r in cal_recs}),
            "conformal_cap_hits": {str(k): int(c["caps"]) for k, c in calibration.items()},
            "scale_fallbacks": {str(k): int(c["fallbacks"]) for k, c in calibration.items()},
            "calibration_health": {str(k): dict(c["health"]) for k, c in calibration.items()},
            "rest_calibrated_coordinates": sorted(TARGETS[j] for j in pop.rest_m),
            "config_matches_frozen": len(overrides) == 0,
            "config_overrides": sorted(overrides),
            "instance_origin": instance_kind,
            "training_summary_sha256": _training_summary_digest(validated),
        }
        self.population = pop
        self.calibration = calibration
        self.population_mult, self.population_caps = population_mult, population_caps
        self.fit_report = fit_report
        self._instance_origin = instance_kind
        self._fit_cfg_overrides = dict(overrides)
        if reference_label is not None:
            self.reference = str(reference_label)
        return self.fit_report

    def _require_fit(self):
        if self.population is None or self.calibration is None or self.fit_report is None:
            raise EngineError("NOT_FITTED", "the engine has not been fitted")

    def predict(self, request: dict) -> dict:
        self._require_fit()
        support, queries, k = parse_request(request)
        assurance = parse_assurance(request)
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
        cal_health = c.get("health") or {
            "conformal_cap_hits": int(c["caps"]),
            "scale_fallbacks": int(c["fallbacks"]),
            "nonfinite_multipliers": 0,
            "finite_calibration_scores": int(np.isfinite(c["calibration_scores"]).sum()),
            "score_spread": float(np.nanstd(c["calibration_scores"])) if np.isfinite(c["calibration_scores"]).any() else 0.0,
            "intervals_healthy": bool(c["caps"] == 0 and c["fallbacks"] == 0),
            "ranking_healthy": bool(c["caps"] == 0 and c["fallbacks"] == 0),
            "healthy": bool(c["caps"] == 0 and c["fallbacks"] == 0),
        }
        loo, raw = diag[k]
        sigma = rel.scales(loo, raw, c["tau"], c["tau_raw"])
        arm = cap["intervals"]
        warnings = [f"{repeats} repeated-exposure support clip(s) ignored (only first exposures calibrate)"] if repeats else []
        live_overrides = sorted(set(self._fit_cfg_overrides) | set(config_overrides(self.cfg)))
        cfg_frozen = len(live_overrides) == 0
        if not cfg_frozen:
            warnings.append(f"engine configuration overrides frozen protocol ({', '.join(live_overrides)}): "
                            "HABS evidence statuses do not apply")
        if arm not in ("personal", "global"):
            warnings.append(f"intervals unavailable at budget {k}: {cap['reason']}")
        intervals_degraded = not bool(cal_health["intervals_healthy"])
        if intervals_degraded and arm in ("personal", "global"):
            fb_count = cal_health.get("relevant_scale_fallbacks", cal_health["scale_fallbacks"])
            warnings.append(f"calibration degraded at budget {k} "
                            f"(caps={cal_health['conformal_cap_hits']}, fallbacks={fb_count}, "
                            f"nonfinite_multipliers={cal_health['nonfinite_multipliers']}): "
                            "intervals are computational only, not scientifically validated")
        usable = support[support.order.le(k)]
        usable_with_obs = usable[usable[TARGETS].notna().any(axis=1)]
        usable_clips = int(len(usable_with_obs))
        n_obs = {t: int(usable[t].notna().sum()) for t in TARGETS}
        if k and usable_clips == 0:
            if len(usable) == 0:
                warnings.append(f"no support clip falls in nominal slots 1..{k}: prediction uses population and rest only")
            else:
                warnings.append(f"support clip(s) in nominal slots 1..{k} carry zero finite target observations: "
                                "prediction uses population and rest only")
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
        by_modality = {m: int(sum(n_obs[t] for t in TARGETS if MODALITY[t] == m)) for m in sorted(set(MODALITY.values()))}
        applicability = target_applicability(k, by_modality, rest_used, self.population.rest_m, assurance)
        half = {}
        rule = {t: (f"{arm}_budget_{k}" if arm in ("personal", "global") else "none") for t in TARGETS}
        if arm in ("personal", "global"):
            for lv in rel.LEVELS:
                half[lv] = c["mult"][(arm, lv)] * sigma[arm]
        maf_applied = assurance["mode"] == "e13_maf" and arm == "personal" and k > 0
        if assurance["mode"] == "e13_maf" and not maf_applied:
            warnings.append(f"assurance mode e13_maf needs personal intervals at a positive budget; budget {k} serves "
                            f"the frozen {arm} rule")
        if maf_applied:
            c0 = self.calibration[0]
            loo0, raw0 = rel.diagnostics(support, residual, prior, self.population.rules, 0)
            sig0 = rel.scales(loo0, raw0, c0["tau"], c0["tau_raw"])
            rest_ok = [(t not in rr.FULL_REST_SPECS) or bool(np.isfinite(rr.rest_value_from(queries, rr.FULL_REST_SPECS[t])))
                       for t in TARGETS]
            for lv in rel.LEVELS:
                half[lv], used = maf_halfwidths(c, c0, self.population_mult, sigma, sig0, by_modality, rest_ok, lv)
            rule = {t: ("personal_budget_%d" % k, "personal_budget_0", "population")[int(u)] for t, u in zip(TARGETS, used)}
            fallback_changed = bool((used > 0).any())
            if (used == 1).any() and not bool((self.calibration[0].get("health") or {}).get("intervals_healthy", True)):
                intervals_degraded = True
                warnings.append("budget-0 calibration is degraded and serves fallback coordinate(s)")
            pop_caps = int(np.asarray(self.population_caps)[used == 2].sum())
            if pop_caps:
                intervals_degraded = True
                warnings.append(f"population fallback intervals hit {pop_caps} conformal cap(s)")
        else:
            fallback_changed = False
        envelope = bool(half) and assurance["acquisition"] == "declared_gain_range"
        if envelope:
            j = TARGETS.index(RESP_AMP)
            r = applicability[RESP_AMP]["envelope_gain_ratio"]
            for lv in half:
                half[lv] = half[lv].copy()
                half[lv][j] += np.log(r) / self.population.scale[j]
            if not (maf_applied and k == 5):  # E13 H2 tested the envelope on the budget-5 fallback only
                applicability[RESP_AMP]["status"] = "envelope_untested_route"
        elif assurance["acquisition"] == "declared_gain_range":
            applicability[RESP_AMP]["status"] = "envelope_untested_route"
        rule_changed = fallback_changed or envelope
        out_q = []
        bq = base[len(support):]
        nonfinite_interval_served = False
        for i, (idx, qrow) in enumerate(queries.iterrows()):
            coords = {}
            for j, t in enumerate(TARGETS):
                center_z = float(shift[k][j])
                pred = float(bq[i, j] + self.population.scale[j] * center_z)
                item = {"modality": MODALITY[t], "prediction": _num(pred), "normalized_residual": _num(center_z),
                        "support_observations": n_obs[t]}
                if half:
                    for lv in rel.LEVELS:
                        w = float(half[lv][j])
                        lo, hi = _num(pred - self.population.scale[j] * w), _num(pred + self.population.scale[j] * w)
                        if lo is None or hi is None:
                            nonfinite_interval_served = True
                            item[f"interval{int(lv * 100)}"] = None
                        else:
                            item[f"interval{int(lv * 100)}"] = [lo, hi]
                coords[t] = item
            out_q.append({"order": int(qrow.order), "video": qrow.video, "coordinates": coords})
        if nonfinite_interval_served:
            intervals_degraded = True
            warnings.append("one or more interval half-widths were non-finite and were withheld as null")
        ranking_degraded = False
        reliability = {"available": bool(cap["flag"])}
        if cap["flag"]:
            s = rel.score(c["mult"], sigma)
            cs = np.asarray(c["calibration_scores"], dtype=float)
            finite_cs = cs[np.isfinite(cs)]
            if intervals_degraded or not bool(cal_health.get("ranking_healthy", True)):
                ranking_degraded = True
                reliability = {"available": False, "reason": "degraded_calibration",
                               "finite_calibration_scores": int(finite_cs.size)}
                warnings.append(f"reliability score/flag suppressed at budget {k}: calibration is degraded")
            elif not np.isfinite(s) or finite_cs.size < 5 or float(np.std(finite_cs)) <= 1e-12:
                ranking_degraded = True
                reliability = {"available": False, "reason": "degenerate_calibration_scores",
                               "finite_calibration_scores": int(finite_cs.size)}
                warnings.append(f"reliability score/flag suppressed at budget {k}: degenerate or non-finite calibration scores")
            else:
                thr = float(np.quantile(finite_cs, CAUTION_QUANTILE))
                reliability |= {"score": float(s), "calibration_percentile": float(100 * np.mean(finite_cs <= s)),
                                "caution_threshold": thr,
                                "flag": "caution" if s > thr else "typical",
                                "meaning": "score = mean 90% half-width (normalized units); 'caution' = above the 75th "
                                           "percentile of calibration sessions. It ranks sessions; it is not a probability."}
        else:
            reliability["reason"] = cap["reason"]
        return {
            "status": "ok", "task": "pre-video prediction of 10 normalized physiological coordinates (no eye data)",
            "budget": {"nominal_slots": k, "usable_support_clips": usable_clips, "observations_by_target": n_obs},
            "rest": {"features_given": rest_used, "rest_calibrated_targets": rest_coords},
            "interval_type": arm, "levels": [int(lv * 100) for lv in rel.LEVELS], "queries": out_q,
            "assurance": {"contract": "physiotrust.assurance/1", "mode": assurance["mode"],
                          "fallback_applied": bool(maf_applied),
                          "acquisition": assurance["acquisition"],
                          "gain_range": list(assurance["gain_range"]) if assurance["gain_range"] else None,
                          "interval_rule_by_target": rule, "target_applicability": applicability,
                          "validation": ("E13 construction checks (Day 2, budget 5, synthetic drops and gains, "
                                         "exposed population); other budgets and routes untested" if rule_changed else
                                         "frozen intervals (E3-E5)")},
            "reliability": reliability, "warnings": warnings, "capability": cap,
            "provenance": {"point_predictor": "M18 (eye-free fork of research/h100 at 56bb131)",
                           "engine_code_sha256": code_fingerprint(), "fit": self.fit_report,
                           "config_matches_frozen": cfg_frozen, "config_overrides": live_overrides,
                           "instance_origin": self._instance_origin},
            "passport": passport(k, cap, n_obs, usable_clips, rest_used, bool(new_v or new_t), warnings,
                                 self.reference, self.fit_report, config_matches_frozen=cfg_frozen,
                                 config_overrides_list=live_overrides, instance_origin=self._instance_origin,
                                 intervals_degraded=intervals_degraded, ranking_degraded=ranking_degraded,
                                 applicability=applicability, fallback_applied=maf_applied,
                                 rule_changed=rule_changed),
            "units": "prediction and intervals are in each target's feature units; normalized_residual is the "
                     "personal offset in population-scale units. Research coordinates, not clinical measurements."}


def _status(evidence_ids) -> str:
    if any(e.startswith("REL-H100") or e.startswith("PRED-") for e in evidence_ids):
        return "historical_pipeline_h100"
    return "locally_tested_exposed" if any(e.startswith("REL-C2") for e in evidence_ids) else "not_evaluated"


def passport(k, cap, n_obs, usable, rest_used, unseen_stimulus, warnings, reference, fit_report, *,
             config_matches_frozen: bool = True, config_overrides_list: list[str] | None = None,
             instance_origin: str | None = None, intervals_degraded: bool = False,
             ranking_degraded: bool = False, applicability: dict | None = None,
             fallback_applied: bool = False, rule_changed: bool = False) -> dict:
    """Reliability Passport: what this prediction is, what it rests on, and what it is not. Machine-readable.

    Evidence statuses describe the *method* as measured on HABS data (aggregate receipts, evidence.json) ONLY when the
    engine runs the frozen evaluated configuration and healthy calibration; the `instance` block says what this
    particular fitted engine was trained on. Neither is a guarantee of correctness: interval coverage is an empirical,
    marginal, per-coordinate property of evaluated populations.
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
        d1 = cap.get("day1_eyefree")
        if d1:  # Day-1 evidence (E6a): reported next to the Day-2 statuses that govern the outputs
            m = {"measured": "measured_eyefree_habs", "not_resolved": "not_resolved_eyefree_habs"}
            status["day1_intervals"] = m.get(d1["intervals"], "unsupported")
            status["day1_session_ranking"] = (None if d1["ranking_and_flag"] is None
                                              else m.get(d1["ranking_and_flag"], "unsupported"))
        rv = allc.get("repeat_visit")
        if rv:  # E8: whether an earlier visit improves today's calibration
            status["earlier_visit_calibration"] = ("not_supported_eyefree_habs" if rv["earlier_visit_prior"] == "not_supported"
                                                   else "measured_eyefree_habs")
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
    evidence_ids = list(cap["evidence"]) + list((h or {}).get("evidence", []))
    for block in ("degradation", "gain_identifiability", "eeg_gain_mechanism", "individual_persistence",
                  "interval_validity", "information_time", "individual_reactivity"):
        if block == "information_time" and k != 5:
            continue  # E17 tested the Day-2 budget-5 endpoint only
        if capabilities().get(block):
            evidence_ids += list(capabilities()[block]["evidence"])
    # decided before any configuration override rewrites new_cohort, so the warning survives it
    cohort_warning = bool(status.get("new_cohort") == "evaluated_limited_eyefree_h100" and _day1_failed())
    overrides_out = list(config_overrides_list or [])
    if not config_matches_frozen:
        for key in ("point_prediction", "intervals", "session_ranking", "caution_threshold_75th_percentile",
                    "unseen_stimulus", "new_cohort", "day1_intervals", "day1_session_ranking",
                    "earlier_visit_calibration"):
            if status.get(key) not in (None, "unsupported"):
                status[key] = "unverified_configuration"
        evidence_ids = []
    else:
        if rule_changed:  # served widths differ from the H100-evaluated rule
            for key in ("intervals", "day1_intervals"):
                if status.get(key) not in (None, "unsupported"):
                    status[key] = "construction_checked_e13"
        if intervals_degraded and status.get("intervals") not in (None, "unsupported"):
            status["intervals"] = "degraded_calibration"
        if (ranking_degraded or intervals_degraded):
            for key in ("session_ranking", "caution_threshold_75th_percentile", "day1_session_ranking"):
                if status.get(key) not in (None, "unsupported"):
                    status[key] = "degraded_calibration"
        if intervals_degraded and status.get("day1_intervals") not in (None, "unsupported"):
            status["day1_intervals"] = "degraded_calibration"
    # Instance provenance is governed by fit-time origin, never by a caller-mutable string prefix.
    if instance_origin is None:
        origin = "synthetic_demonstration" if str(reference).startswith("synthetic") else "caller_supplied"
    else:
        origin = instance_origin
    synthetic = origin == "synthetic_demonstration"
    return {
        "schema": "physiotrust.passport/1",
        "model": {"point_predictor": "M18, eye-free fork", "source_revision": SOURCE_REVISION,
                  "engine_code_sha256": code_fingerprint(),
                  "config_matches_frozen": bool(config_matches_frozen),
                  "config_overrides": overrides_out},
        "protocol": {"task": TASK, "session": "Day-2 session protocol", "support": "first exposures with order <= budget",
                     "queries": "later clips (order > 10), first exposures, after the support window",
                     "evaluated_budgets": list(rel.BUDGETS), "interval_levels": [int(lv * 100) for lv in rel.LEVELS]},
        "inputs": {"modalities": ["EEG", "ECG", "EDA", "Respiration"], "eye_data": "rejected",
                   "rest_features_given": rest_used, "nominal_budget": k, "usable_support_clips": usable,
                   "support_observations_by_modality": by_modality},
        "outputs": {"intervals": intervals,
                    "interval_meaning": ("empirical marginal coverage per coordinate on the evaluated populations; "
                                         "not a probability that this prediction is correct"),
                    "reliability_score": ("mean 90% half-width; ranks sessions; not a probability"
                                          if (cap["flag"] and not ranking_degraded) else None)},
        "evidence_status": {key: value for key, value in status.items() if value is not None},
        "evidence_ids": evidence_ids,
        "status_vocabulary": EVIDENCE_STATUS,
        "instance": {"origin": origin,
                     "caller_label": str(reference),
                     "reference_population": reference,
                     "status": "synthetic_demonstration_only" if synthetic else "fitted_by_caller",
                     "trained_on_habs": False,
                     "training_participants": (fit_report or {}).get("training_participants"),
                     "training_summary_sha256": (fit_report or {}).get("training_summary_sha256")},
        "limitations": ["exposed development populations only; no independent holdout",
                        "coverage is marginal (per coordinate, pooled over sessions), not conditional on this session"
                        + (f"; on HABS Day 2 (cohorts 2-3, budget 5, frozen configuration) all coordinates of one "
                           f"query were covered together only "
                           f"{capabilities()['interval_validity']['joint_all_coordinates_90']:.0%} of the time at 90% "
                           f"(E16); not measured for this instance"
                           if capabilities().get("interval_validity") and config_matches_frozen else ""),
                        "nominal calibration slots are not acquisition time",
                        "research coordinates, not clinical measurements; no emotion, attention or memory output"],
        "unvalidated_conditions": list(warnings) + (
            ["the caution threshold was measured on pooled H100 sessions, not under cohort shift"]
            if status.get("caution_threshold_75th_percentile") == "measured_eyefree_h100" else []) + (
            [f"under cohort shift on Day 1, one-size intervals were not calibrated within 5 points (at cold start and "
             f"at budget 5) in cohort(s) {', '.join(_day1_failed())} (E6b); intervals for a new cohort may under-cover"]
            if cohort_warning else []) + _degradation_warnings(by_modality, k, applicability, fallback_applied),
        "target_applicability": {t: a["status"] for t, a in (applicability or {}).items()},
    }


def _num(x):
    return float(x) if np.isfinite(x) else None
