"""CONVERGENCE: integrated evidence planner (research interface; opt-in; outside the production fingerprint).

Each call returns an explicit record:

- estimand;
- evidence_class (catalog | synthetic | math | habs_receipt);
- status;
- computed quantities;
- reasons;
- provenance.

There is no aggregate trust score. Real catalog inputs and synthetic illustrations are labelled.
"""
from __future__ import annotations

import math

import numpy as np

from physiotrust.design import assignment_graph as AG, identifiability as ID
from physiotrust.interfaces import query_scope as QS


def _record(estimand, evidence_class, status, quantities=None, reasons=None, provenance=None):
    return QS.strict({"estimand": estimand, "evidence_class": evidence_class, "status": status,
                      "quantities": quantities or {}, "reasons": reasons or [], "provenance": provenance or {}})


def contrast(model: dict, sigma2: float, theme: str, i: int, j: int, target_se: float | None = None) -> dict:
    """Within-theme pair contrast under the additive participant x theme model (real catalog when model is real)."""
    m = model[theme]
    k = len(m["videos"])
    e = np.zeros(k); e[i], e[j] = 1.0, -1.0
    comp = next(c for c in m["components"] if i in c)
    if j not in comp:
        return _record("mu_i - mu_j (within-participant contrast)", "catalog", "not_identified",
                       reasons=["clips lie in different components of the co-rating graph"],
                       quantities={"recommendation": f"add one participant block containing clips {i} and {j}"})
    r = float(e @ m["Lp"] @ e)
    se = math.sqrt(sigma2 * r)
    q = {"effective_resistance": r, "se": se, "estimate": float(e @ m["mu_block"])}
    reasons = ["homoscedastic block model; sigma² estimated from residuals", "assignment not randomized (MNAR caveat)"]
    if target_se is not None:
        q["meets_target_se"] = se <= target_se
    return _record("mu_i - mu_j (within-participant contrast)", "catalog", "identified_finite_precision", q, reasons)


def disconnected_demo() -> dict:
    """Synthetic illustration: a theme whose co-rating graph has two components."""
    L = AG.theme_laplacian([[0, 1], [0, 1], [2]], 3)
    comps = AG.components(L)
    e = np.array([1.0, 0.0, -1.0])
    before = "not_identified" if len(comps) > 1 else "identified"
    L1 = L + AG.theme_laplacian([[0, 2]], 3)
    after = float(e @ np.linalg.pinv(L1) @ e)
    return _record("mu_0 - mu_2", "synthetic", before,
                   {"components": comps, "resistance_after_one_added_block_0_2": after},
                   ["no participant rated clip 2 with clips 0 or 1",
                    "one added participant block {0,2} identifies the contrast; precision then needs a noise scale"],
                   {"note": "synthetic: every real HABS within-theme graph is connected (CONVERGENCE audit)"})


def design_certificate(f, n: int = 50, alpha: float = 0.05) -> dict:
    """Participant-clustered directional lower information bound, computed from the provided ratings frame
    (verdict.directional_certificate)."""
    from physiotrust.design import verdict as V
    c = V.directional_certificate(f, n=n, alpha=alpha)
    best = max(c["least_squares"]["lower_info_bound"], c["irls_optimized"]["lower_info_bound"])
    return _record("I(S) >= max(0, h^T Y - r_alpha(h))^2 for the panel-A-selected design", "catalog", c["status"],
                   {"lower_info_bound": best, "least_squares": c["least_squares"], "irls": c["irls_optimized"],
                    "validation_participants": c["validation_participants"]}, c["assumptions"])


RECEIPT = "F:/HABS_Competition_Sprint_2026/RESEARCH_EVIDENCE/physiotrust/ascension/DECISION_E3_E5_LINUX_EQUIVALENT.json"


def _find_number(obj, target, tol=5e-7):
    if isinstance(obj, dict):
        for k, v in obj.items():
            r = _find_number(v, target, tol)
            if r is not None:
                return [k] + r
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            r = _find_number(v, target, tol)
            if r is not None:
                return [i] + r
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and abs(obj - target) < tol:
        return []
    return None


def prediction_identification(receipt: str = RECEIPT, expected: float = 0.931744) -> dict:
    """A measured prediction loaded from its receipt (never a silent constant), with biology not identified."""
    import json
    from pathlib import Path
    ident = ID.identification({"sessions_per_person": 2, "gain_reference": False, "repeated_videos": False,
                               "within_theme_share": 0.039, "noise_scale_persistent": None})
    p = Path(receipt)
    if not p.is_file():
        return _record("operational physiological prediction (M18, E3-E5)", "habs_receipt", "receipt_unavailable",
                       reasons=[f"receipt not found: {receipt}"])
    path = _find_number(json.loads(p.read_text(encoding="utf-8")), expected)
    if path is None:
        return _record("operational physiological prediction (M18, E3-E5)", "habs_receipt", "receipt_value_not_found",
                       reasons=[f"{expected} not present in the receipt"])
    return _record("operational available-coordinate physiological prediction (M18, E3-E5)", "habs_receipt",
                   "prediction_measured_biology_not_identified",
                   {"normalized_mae_from_receipt": expected, "receipt_path_in_json": path,
                    "biological_identification": {k: v[0] for k, v in ident.items()}},
                   ["personalization is a level offset; persistent levels are not response traits",
                    "reactivity vs gain needs a gain reference"], {"receipt": receipt})


def unbounded_interval_demo() -> dict:
    c = {"prediction": 0.4, "interval90": [float("-inf"), float("inf")]}
    st = QS.coordinate_state(c)
    return _record("90% predictive interval", "synthetic", st,
                   {"usable_finite_interval": False, "numerical_error": False, "served": QS._json_safe(c)},
                   ["a valid conformal statement can be unbounded when calibration mass is insufficient"])


def selective_risk_feasibility(m_participants: int, beta: float, loss_bound: float = 1.0) -> dict:
    """Nonvacuity only: conformal risk control over participant bags can return a non-trivial threshold only if
    B / (m + 1) <= beta. This is NOT certification of an operational policy's risk, retention or conditional error."""
    if not (0 < beta < loss_bound):
        raise ValueError("beta must lie in (0, loss_bound)")
    m_min = math.ceil(loss_bound / beta) - 1
    ok = m_participants >= m_min
    return _record("expected unconditional bounded loss <= beta (CRC, participant bags)", "math",
                   "nonvacuous_certificate_possible" if ok else "vacuous_calibration_too_small",
                   {"m": m_participants, "beta": beta, "loss_bound": loss_bound, "minimum_m_for_nonvacuity": m_min},
                   ["nonvacuity is not achieved certification; conditional error among retained outputs, retention and "
                    "whole-session guarantees are separate statuses",
                    "a fixed-policy 95% intersection-union test needs at least 29 participants for best-case nonvacuity (Neon; "
                    "not independently verified)"] + ([] if ok else [f"need at least {m_min} participants; have {m_participants}"]))
