"""Reusable predictor interface for the PhysioTrust Intelligent Experiment Designer (OMEGA deliverable 10).

The designer needs three things from a forecaster:
  1. a point forecast of the session's physiological coordinates for upcoming clips (pre-video),
  2. the information contract it relies on, so the designer never feeds it future or test-population data,
  3. what one more calibration clip is worth, so acquisition can be planned.

`M18Predictor` is a thin adapter over the incumbent `physiotrust.engine.Engine` (M18, eye-free). It adds no model.
OMEGA-P1 found no joint/cross-modal correction that beats M18 (Phase A NO-GO), so M18 stays the predictor.

The `calibration_value()` table is taken from OMEGA_P1_RESULTS.json Phase A. That is an exposed development cohort
(local C2), so the table is exploratory planning input and not a validated guarantee.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from physiotrust import engine as E  # noqa: E402

INFORMATION_CONTRACT = {
    "allowed_at_forecast_time": [
        "population baseline fitted on training participants (stimulus context incl. video identity)",
        "the session's resting-state features (M13 rest prior)",
        "residuals of the session's own support clips with order <= k (k = calibration budget)",
    ],
    "never": [
        "query-clip targets or query-window quality", "clips later than the forecast point",
        "held or test participants' statistics (no test-population normalisation)",
        "crowd responses that would not exist at forecast time", "eye-tracking streams",
    ],
    "target": "physiological measurements (EEG, ECG, EDA, respiration summaries); not subjective emotion",
}


@runtime_checkable
class ForecastPredictor(Protocol):
    def fit(self, frame) -> dict: ...
    def predict(self, request: dict) -> dict: ...
    def information_contract(self) -> dict: ...
    def evidence_modes(self) -> dict: ...
    def calibration_value(self) -> dict: ...


class M18Predictor:
    """Incumbent M18 behind the designer-facing protocol."""

    def __init__(self, cfg: dict | None = None, results: Path = HERE / "OMEGA_P1_RESULTS.json"):
        self.engine = E.Engine(cfg)
        self._results = results

    def fit(self, frame) -> dict:
        return self.engine.fit(frame)

    def predict(self, request: dict) -> dict:
        return self.engine.predict(request)

    def information_contract(self) -> dict:
        return INFORMATION_CONTRACT

    def evidence_modes(self) -> dict:
        """What the Studio may show for each forecasting mode, with its evidence class (PHYSIO-DYNAMICS, 2026-12-06).

        Measured numbers come from physio_dynamics/DYNAMICS_RESULTS.json and SLOPE_DIAG.json. They are exploratory
        development evidence: local day-1 sessions, 100 non-C1 participants, participant-disjoint nested CV,
        equal-modality normalised MAE.
        """
        return {
            "population": {"status": "supported", "engine_budget": 0,
                           "measured": "POP is 7.9% [6.3, 9.8] worse than M18 at 5 calibration clips"},
            "personal_calibration": {"status": "supported (incumbent M18)", "engine_budget": [1, 3, 5, 10],
                                     "measured": "against M18@5: M18@1 -4.5%, M18@3 -1.3%; M18@1 beats POP by "
                                                 "3.3% [2.1, 4.5], so no one-slot fallback to POP"},
            "missing_measurement": {"status": "supported as fallback only",
                                    "behaviour": "a modality without support falls back to its population/rest "
                                                 "prior; other modalities do not fill it in",
                                    "measured": "OMEGA masked regime: no cross-modal transfer (gain 0). At 75 "
                                                "training sessions the joint covariance is estimable (lambda_b "
                                                "0.57-0.87) but J1@5 is 1.2% [0.4, 2.1] worse than M18@5"},
            "sequential_preonset": {"status": "unsupported: not promoted",
                                    "measured": "frozen arm A2 -5.3% (dev_gain_excluded). Post-hoc slope-only "
                                                "diagnostic (unconfirmed) +0.20% [0.09, 0.31], mostly frontal theta "
                                                "and respiration amplitude; needs its own freeze and a fresh "
                                                "population"},
        }

    def calibration_value(self) -> dict:
        """Equal-modality normalised MAE by calibration budget (OMEGA-P1 Phase A, exposed C2, exploratory)."""
        if not self._results.is_file():
            return {"available": False}
        a = json.loads(self._results.read_text(encoding="utf-8"))["A"]
        h = a["headroom"]
        return {"available": True, "evidence": "exploratory: local exposed cohort-2, training-only cross-fits",
                "mae_by_budget": h["budget_curve"],
                "oracle_constant_floor": a["clean"]["population_mean"]["ORACLE_CONST"],
                "share_of_error_removable_by_any_session_constant": h["H_const"],
                "gain_from_5_to_10_clips": h["H_budget_5_to_10"]}
