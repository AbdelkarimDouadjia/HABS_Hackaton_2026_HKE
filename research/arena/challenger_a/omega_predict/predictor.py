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
from physiotrust import modes as M  # noqa: E402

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
        """What the Studio may show for each forecasting mode, with its evidence class.

        Single source of truth: physiotrust/modes.py (served by the Studio at /api/modes). Numbers are aggregate,
        exploratory development evidence from local Day-1 sessions; see that module for sources and caveats."""
        return M.evidence_modes()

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
