"""Descriptive worst-condition regret and break-even analysis of the E30C receipt (post hoc, aggregates only).

Everything here is computed from the committed E30C receipt (`e30c/mounted/physiotrust_e30c_study.json`, sha256
pinned below). It is DESCRIPTIVE: the arms, the conditions and the receipt already exist, and nothing here is used to
select a method that is then evaluated on the same sessions. No interval is attached to any quantity here, because
the receipt holds no per-session values (by design) and a post hoc maximum has no valid simple interval anyway.

Definitions (R_e(a) = participant-balanced equal-modality MAE of arm a in condition e, as in the receipt):
    regret_e(a)        = R_e(a) - min_b R_e(b)           (b over the seven E30C arms)
    max_regret(a)      = max_e regret_e(a)
    worst_mae(a)       = max_e R_e(a)
    break-even p*(a,b) = c / (c + g), c = R_b(CLEAN) - R_a(CLEAN) > 0, g = R_a(X) - R_b(X) > 0
                         (the corruption prevalence above which the robust arm b has lower mixture risk than a)
    recovery_degradation(a) = (deg_PERSONAL - deg_a) / deg_PERSONAL, deg_a = R_SPIKE(a) - R_CLEAN(a)
    recovery_loss(a)        = (R_SPIKE(PERSONAL) - R_SPIKE(a)) / deg_PERSONAL
Aggregate mixture bound: for a deterministic convex combination theta_w = sum_a w_a theta_a on identical keys and
masks, R_e(theta_w) <= sum_a w_a R_e(a) (triangle inequality). The LP below minimises the worst-condition regret of
that UPPER BOUND; the true deterministic mixture can only be better, and is not computable from aggregates.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent / "e30c" / "mounted" / "physiotrust_e30c_study.json"
RECEIPT_SHA256 = "db9e12e5d1c6015426e1be4818359920b1594b25982fee472aec569d845c2ea9"
OUT = HERE / "E30C_REGRET_ANALYSIS.json"
CONDITIONS = ("CLEAN", "SPIKE", "SHIFT", "SCALE3")
CORRUPTIONS = ("SPIKE", "SHIFT", "SCALE3")
MARGIN = 0.005
PAIRS = (("PERSONAL", "GATE_TRIM", "SPIKE"), ("PERSONAL", "TRIM1", "SPIKE"), ("GATE_TRIM", "TRIM1", "SPIKE"),
         ("PERSONAL", "FIXED_SHRINK", "SPIKE"), ("PERSONAL", "FIXED_SHRINK", "SHIFT"),
         ("PERSONAL", "FIXED_SHRINK", "SCALE3"), ("PERSONAL", "POP", "SHIFT"), ("PERSONAL", "POP", "SCALE3"),
         ("FIXED_SHRINK", "POP", "SHIFT"), ("FIXED_SHRINK", "POP", "SCALE3"))


def load(path: Path = RECEIPT, expect_sha: str | None = RECEIPT_SHA256) -> dict:
    b = path.read_bytes()
    if expect_sha is not None and hashlib.sha256(b).hexdigest() != expect_sha:
        raise ValueError("E30C receipt hash mismatch")
    return json.loads(b)


def break_even(Ra_clean: float, Rb_clean: float, Ra_x: float, Rb_x: float) -> dict:
    """p* for a (clean-better) vs b (corruption-better). Returns status 'dominance' when no crossing exists."""
    c, g = Rb_clean - Ra_clean, Ra_x - Rb_x
    if c > 0 and g > 0:
        return {"c": c, "g": g, "p_star": c / (c + g), "status": "crossing"}
    if c <= 0 and g >= 0:
        return {"c": c, "g": g, "p_star": 0.0, "status": "b_weakly_dominates"}
    return {"c": c, "g": g, "p_star": None, "status": "a_weakly_dominates" if c >= 0 and g <= 0 else "no_crossing"}


def minimax_regret_weights(R: np.ndarray, ref: np.ndarray, clean_row: int | None = None,
                           clean_cap: float | None = None) -> tuple[np.ndarray, float]:
    """min_w max_e (R w)_e - ref_e  s.t. w in simplex [, (R w)_clean <= clean_cap]. R: conditions x arms. Exact LP."""
    from scipy.optimize import linprog  # noqa: PLC0415
    E, A = R.shape
    c = np.r_[np.zeros(A), 1.0]
    A_ub = np.c_[R, -np.ones(E)]
    b_ub = ref.copy()
    if clean_cap is not None:
        A_ub = np.r_[A_ub, np.r_[R[clean_row], 0.0][None, :]]
        b_ub = np.r_[b_ub, clean_cap]
    A_eq = np.r_[np.ones(A), 0.0][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=[(0, None)] * A + [(None, None)],
                  method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:A], float(res.x[A])


def analyse(receipt: dict) -> dict:
    a = receipt["E30C"]["analysis"]
    mae = a["mae_equal_modality"]
    arms = list(mae["CLEAN"])
    R = np.array([[mae[e][x] for x in arms] for e in CONDITIONS])
    best = R.min(axis=1)
    reg = R - best[:, None]
    table = {x: {"mae": {e: R[i, k] for i, e in enumerate(CONDITIONS)},
                 "regret": {e: reg[i, k] for i, e in enumerate(CONDITIONS)},
                 "max_regret": float(reg[:, k].max()), "argmax_regret": CONDITIONS[int(reg[:, k].argmax())],
                 "worst_mae": float(R[:, k].max()), "argmax_mae": CONDITIONS[int(R[:, k].argmax())]}
             for k, x in enumerate(arms)}
    ranking = sorted(arms, key=lambda x: table[x]["max_regret"])
    i = {x: k for k, x in enumerate(arms)}
    deg = a["degradation"]["SPIKE"]
    dp = deg["PERSONAL"]
    recovery = {x: {"recovery_of_degradation": (dp - deg[x]) / dp,
                    "recovery_of_spike_loss": (mae["SPIKE"]["PERSONAL"] - mae["SPIKE"][x]) / dp}
                for x in arms if x != "PERSONAL"}
    be = {f"{p}_vs_{q}_{x}": break_even(mae["CLEAN"][p], mae["CLEAN"][q], mae[x][p], mae[x][q]) for p, q, x in PAIRS}
    # aggregate LP (upper bounds), all arms; then the referee's two-arm clean-safeguard weight
    w, v = minimax_regret_weights(R, best)
    cap = mae["CLEAN"]["PERSONAL"] + MARGIN
    wc, vc = minimax_regret_weights(R, best, clean_row=0, clean_cap=cap)
    f, p = mae["CLEAN"]["FIXED_SHRINK"], mae["CLEAN"]["POP"]
    w_fs_needed = (p - cap) / (p - f)
    # worst modality per arm and condition (the receipt stores modality MAEs)
    wm = {e: {x: max(a["mae_modality"][e][x].items(), key=lambda kv: kv[1]) for x in arms} for e in CONDITIONS}
    fs, pers, gate = table["FIXED_SHRINK"], table["PERSONAL"], table["GATE_TRIM"]
    return {
        "source": {"receipt": "research/arena/challenger_a/e30c/mounted/physiotrust_e30c_study.json",
                   "receipt_sha256": RECEIPT_SHA256, "endpoint": "equal-modality normalised MAE, participant-balanced"},
        "evidence_class": "descriptive post hoc on an exposed population; no interval; not a selection",
        "arms": arms, "conditions": list(CONDITIONS), "min_mae_by_condition": dict(zip(CONDITIONS, best.tolist())),
        "best_arm_by_condition": {e: arms[int(R[k].argmin())] for k, e in enumerate(CONDITIONS)},
        "table": table, "max_regret_ranking": ranking,
        "headline": {
            "fixed_shrink_max_regret_reduction_vs_gate_trim": 1 - fs["max_regret"] / gate["max_regret"],
            "fixed_shrink_worst_mae_reduction_vs_personal": 1 - fs["worst_mae"] / pers["worst_mae"],
            "fixed_shrink_clean_penalty_vs_personal": mae["CLEAN"]["FIXED_SHRINK"] - mae["CLEAN"]["PERSONAL"],
            "pop_worst_mae": table["POP"]["worst_mae"], "fixed_shrink_worst_mae": fs["worst_mae"],
            "pop_minus_personal_clean": mae["CLEAN"]["POP"] - mae["CLEAN"]["PERSONAL"],
            "pop_minus_personal_clean_relative": (mae["CLEAN"]["POP"] - mae["CLEAN"]["PERSONAL"]) / mae["CLEAN"]["POP"],
        },
        "recovery_under_spike": recovery,
        "break_even": be,
        "aggregate_mixture_upper_bound": {
            "unconstrained": {"weights": {x: float(w[i[x]]) for x in arms if w[i[x]] > 1e-9},
                              "max_regret_upper_bound": v},
            "clean_capped": {"cap": cap, "weights": {x: float(wc[i[x]]) for x in arms if wc[i[x]] > 1e-9},
                             "max_regret_upper_bound": vc},
            "fixed_shrink_weight_needed_for_clean_cap_with_pop": w_fs_needed,
            "note": "upper bounds on a deterministic mixture; illustrative only, never an evaluated candidate",
        },
        "worst_modality": {e: {x: {"modality": m, "mae": float(val)} for x, (m, val) in wm[e].items()}
                           for e in CONDITIONS},
    }


def main() -> int:
    out = analyse(load())
    OUT.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    h = out["headline"]
    print("max-regret ranking:", ", ".join(f"{x} {out['table'][x]['max_regret']:.6f}" for x in out["max_regret_ranking"]))
    print({k: round(v, 6) for k, v in h.items()})
    for k, v in out["break_even"].items():
        print(k, v["status"], None if v["p_star"] is None else round(v["p_star"], 8))
    print(json.dumps(out["aggregate_mixture_upper_bound"], indent=1))
    print("recovery:", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out["recovery_under_spike"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
