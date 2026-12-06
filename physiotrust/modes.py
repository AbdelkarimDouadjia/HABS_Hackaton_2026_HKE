"""Forecasting modes the Studio may show, each with its evidence class, and a working demonstration on synthetic input.

This is the single source of truth for `evidence_modes()`: the research adapter
(research/arena/challenger_a/omega_predict/predictor.py) returns a copy of MODES.

Every number below is an aggregate over sessions. None of it is a guarantee for one session, and the demonstration
(`demonstrate`) runs the real engine on SYNTHETIC sessions only: its numbers illustrate mechanics, not accuracy.
"""
from __future__ import annotations

import copy

from . import engine as E
from . import synthetic

DYN = "research/arena/challenger_a/physio_dynamics"
DAY1 = ("exploratory development evidence: local Day-1 sessions of 100 non-C1 participants (cohorts 2 and 4), "
        "participant-disjoint nested cross-validation, equal-modality normalised MAE, participant bootstrap 95% CI. "
        "Day 1 and Day 2 involve different sessions and populations, so this is not a replication of Day-2 results")

MODES = {
    "rest_aware_prior": {
        "title": "Rest-aware prior (no calibration clips, budget 0)",
        "status": "supported",
        "engine_budget": 0,
        "what_it_uses": "the training population's stimulus baseline plus this session's resting-state features",
        "measured": "the budget-0 rest-aware prior had 7.9% [6.3, 9.8] higher error than M18 with 5 calibration clips",
        "evidence": DAY1,
        "source": f"{DYN}/DYNAMICS_RESULTS.json (sha256 de0b2191...)",
        "caveat": ("this is the fitted rest-aware prior, not a pure population reference; a session without a "
                   "resting recording gets the population baseline (68 of the 100 Day-1 sessions had no rest pair)"),
    },
    "personal_calibration": {
        "title": "Personal calibration (M18, budgets 1, 3, 5, 10)",
        "status": "supported (incumbent M18)",
        "engine_budget": [1, 3, 5, 10],
        "what_it_uses": "the rest-aware prior plus residuals of this session's own calibration clips (order <= budget)",
        "measured": ("against M18 with 5 clips, 1 clip had 4.5% and 3 clips 1.3% higher error; the budget-0 "
                     "rest-aware prior had 3.3% [2.1, 4.5] higher error than 1 clip, so a single clip is not replaced "
                     "by the prior"),
        "evidence": DAY1,
        "source": f"{DYN}/DYNAMICS_RESULTS.json (sha256 de0b2191...)",
        "acquisition": ("collecting more than the planned clips has not been shown to help a given session: "
                        "uncertainty did not identify who gains from extra clips (NEG-GUIDED-ACQUISITION), and adding "
                        "pre-onset windows to every clip did not improve forecasts (sequential_preonset below)"),
    },
    "missing_measurement": {
        "title": "Missing measurement (a modality without usable calibration)",
        "status": "supported as fallback only",
        "behaviour": ("a modality without usable support falls back to its budget-0 prior (rest-aware where a resting "
                      "feature exists for the target, population baseline otherwise); other modalities do not fill it "
                      "in, and each prediction reports its information source (assurance.target_applicability). The "
                      "rest prior applies only when the session supplies that resting feature. The fallback is exact "
                      "for the point forecast only: intervals stay on the frozen rule unless the request asks for "
                      "assurance mode 'e13_maf'"),
        "measured": ("OMEGA masked regime: cross-modal gain exactly 0 by construction (lambda_b = 1.0 with 16 "
                     "sessions), which is not a test of whether cross-modal information exists. On Day-1 sessions a joint-covariance "
                     "model (J1, 5 clips) had 1.2% [0.4, 2.1] higher error than M18. The covariance became estimable "
                     "there, unlike on the smaller C2 cohort, but day, population and size all differ, so the change "
                     "is not attributed to sample size alone"),
        "evidence": DAY1,
        "source": f"{DYN}/DYNAMICS_RESULTS.json; omega_predict/OMEGA_DECISION_DOSSIER.md",
        "caveat": ("in E10 (synthetic removal of a modality's calibration clips), that modality's own 90% "
                   "intervals fell to 0.837 for EEG and 0.805 for respiration (0.85 was a descriptive reading, not a "
                   "frozen rule); the E13 fallback ('e13_maf') restores coverage in construction checks only"),
    },
    "sequential_preonset": {
        "title": "Sequential pre-onset physiology (6 s before each clip)",
        "status": "unsupported: not promoted",
        "refusal_code": "MODE_NOT_SUPPORTED",
        "measured": ("frozen arm A2 had 5.3% [4.2, 6.5] higher error than M18 with 5 clips (decision "
                     "dev_gain_excluded). A post-hoc slope-only diagnostic gave 0.20% [0.09, 0.31] lower error, "
                     "mostly frontal theta and respiration amplitude (per-coordinate attribution without intervals); "
                     "it had no shuffle control, so no trial-specific signal is confirmed"),
        "evidence": DAY1 + "; the Day-1 cache was already exposed, so later diagnostics are exploratory",
        "source": f"{DYN}/DYNAMICS_RESULTS.json, {DYN}/SLOPE_DIAG.json, {DYN}/MEDIAN_DIAG.json",
        "median_regression_diagnostic": (
            "training-side check with fully isolated inner fits (300 inner-validation entries, 100 participants): a "
            "participant-weighted conditional-median model with pre-onset features had 0.41% [0.18, 0.66] lower error "
            "than M18 with 5 clips and 0.38 points less than its within-session shuffle control; static median "
            "corrections gave about 0. That is below the predeclared 1% and 0.5-point thresholds, so the direction is "
            "closed for this submission (MEDIAN_DIAG.json, label 'closed')"),
    },
}

LIMITS = {
    "calibration_integrity": {
        "status": "limitation: no integrity-aware policy is offered",
        "points": [
            "E14 (synthetic gains on real trial windows): EEG targets lose gain invariance only through the absolute "
            "quality mask (mostly the 150 uV peak-to-peak gate); a sqrt(2) gain change alters at least one EEG target beyond 0.05 in 20-30% of trials.",
            "E10: a synthetic respiration-belt gain change (x2) between calibration and use dropped respiration 90% coverage to "
            "0.655, and the personal reliability score did not react.",
            "E29C and E30C used synthetic perturbations (E30C: synthetic spikes on real Day-2 residuals). They are "
            "not natural artifacts and do not establish how often natural artifacts occur "
            "(research/arena/challenger_a/e29c/E29C_SUMMARY.json; physiotrust/FREEZE_E30C.md, "
            "research/arena/challenger_a/e30c/E30C_RESULTS_FOR_JURY.json).",
        ],
        "integrity_diagnostic": (
            "MEDIAN_DIAG.json: a quality gate (treat a support clip's modality as missing when its quality is in "
            "(0, 0.8)) altered 6 of 5,211 support entries (0.12%), so natural integrity variation is insufficient to "
            "evaluate it; the simple robust reference (drop the most extreme support value) had 0.67% [0.34, 1.00] "
            "higher error than M18 on these mostly clean sessions. All 607 annotated artefact markers in the local "
            "Day-1 recordings lie outside the video clips (200 before the first clip, 407 between clips; 0 of 949 "
            "calibration windows; INTEGRITY_FEASIBILITY.json), so they give no natural calibration-contamination "
            "signal"),
    },
    "historical_assurance": {
        "status": "aggregate only: never transferred to an individual session",
        "points": [
            "E16 (109 Day-2 sessions, 4,195 queries, exposed population): the incumbent 90% intervals covered 0.912 "
            "of query coordinates on average.",
            "The same intervals covered all coordinates of a query together only 52% of the time.",
            "Coverage is a frequency over historical sessions. It does not say that this session's interval contains "
            "its value with 90% probability.",
        ],
        "source": "physiotrust/evidence.json claim HABS-E16-SPLIT-CONFORMAL",
    },
}


class ModeRefused(Exception):
    def __init__(self, code: str, message: str, evidence: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.evidence = code, message, evidence

    def as_dict(self):
        return {"error": self.code, "message": self.message, "evidence": self.evidence}


def evidence_modes() -> dict:
    return copy.deepcopy(MODES)


def request_for(base: dict, mode: str, budget: int | None = None, missing_modality: str | None = None) -> dict:
    """Engine request for a supported mode; unsupported or unknown modes are refused before the engine is called."""
    if mode not in MODES:
        raise ModeRefused("MODE_UNKNOWN", f"unknown mode; supported: {[m for m in MODES if m != 'sequential_preonset']}")
    if MODES[mode]["status"].startswith("unsupported"):
        raise ModeRefused(MODES[mode]["refusal_code"], f"{MODES[mode]['title']} is not offered: it was not promoted",
                          {k: MODES[mode][k] for k in ("measured", "evidence", "source")})
    req = copy.deepcopy(base)
    if mode == "rest_aware_prior":
        req["budget"] = 0
    elif mode == "personal_calibration":
        if type(budget) is not int or budget not in MODES[mode]["engine_budget"]:
            raise ModeRefused("UNSUPPORTED_BUDGET", f"budget must be one of {MODES[mode]['engine_budget']}")
        req["budget"] = budget
    elif mode == "missing_measurement":
        if missing_modality not in ("EEG", "ECG", "EDA", "Respiration"):
            raise ModeRefused("UNKNOWN_MODALITY", "missing_modality must be EEG, ECG, EDA or Respiration")
        if budget is not None and (type(budget) is not int or budget not in (1, 3, 5, 10)):
            raise ModeRefused("UNSUPPORTED_BUDGET", "budget must be one of [1, 3, 5, 10]")
        req["budget"] = 5 if budget is None else budget
        for clip in req["support"]:
            for t in clip["observed"]:
                if E.MODALITY[t] == missing_modality:
                    clip["observed"][t] = None
    return req


def summarise(out: dict) -> dict:
    """Per-target view of one engine answer: first query's prediction, 90% width, support count, information used."""
    q = out["queries"][0]
    app = out["assurance"]["target_applicability"]
    rows = {}
    for t, c in q["coordinates"].items():
        lo, hi = c.get("interval90") or (None, None)
        rows[t] = {"modality": c["modality"], "prediction": c.get("prediction"),
                   "width90": None if lo is None or hi is None else hi - lo,
                   "support_observations": c["support_observations"], "information": app[t]["information"]}
    return {"budget": out["budget"]["nominal_slots"], "usable_support_clips": out["budget"]["usable_support_clips"],
            "query_order": q["order"], "targets": rows, "warnings": out["warnings"],
            "reliability_flag": out["reliability"].get("flag")}


def demonstrate(engine, seed: int) -> dict:
    """End-to-end example on one synthetic session (never HABS data): the prior, budgets 1/3/5, a missing modality,
    and the refusal of the unsupported mode. All values come from real engine calls."""
    people = synthetic.cohort(n_people=4, seed=seed + 1, id_prefix="demo")
    base = synthetic.request_from(people, sorted(people.participant_id.unique())[0], 5)
    runs = {"rest_aware_prior": summarise(engine.predict(request_for(base, "rest_aware_prior")))}
    for b in (1, 3, 5):
        runs[f"personal_calibration_{b}"] = summarise(engine.predict(request_for(base, "personal_calibration", b)))
    runs["missing_EDA"] = summarise(engine.predict(request_for(base, "missing_measurement", missing_modality="EDA")))
    try:
        request_for(base, "sequential_preonset")
        refusal = None
    except ModeRefused as err:
        refusal = err.as_dict()
    prior, miss = runs["rest_aware_prior"]["targets"], runs["missing_EDA"]["targets"]
    eda = [t for t, r in miss.items() if r["modality"] == "EDA"]
    return {"input": "synthetic session 'Synthetic person A' (physiotrust/synthetic.py); query targets withheld",
            "note": "numbers illustrate the mechanics on synthetic data; they are not accuracy evidence",
            "runs": runs, "refusal": refusal,
            "missing_EDA_check": {"targets": eda,
                                  "information": sorted({miss[t]["information"] for t in eda}),
                                  "max_abs_difference_from_prior": max(
                                      (abs(miss[t]["prediction"] - prior[t]["prediction"]) for t in eda
                                       if miss[t]["prediction"] is not None and prior[t]["prediction"] is not None),
                                      default=None)}}
