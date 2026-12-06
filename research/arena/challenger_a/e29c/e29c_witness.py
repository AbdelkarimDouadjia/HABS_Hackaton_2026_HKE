"""E29C: reference integrity under deterministic SYNTHETIC interventions (see FREEZE_E29C.md).

Imports, never copies, the implemented reference estimators:
  PERSONAL = physiotrust.method.calibration.correction  (support-residual sum / (n + 5), per coordinate)
  ROBUST   = physiotrust.method.robust_rest_eb.laplace_eb_1d (exact shrunk median, lam = 4.0)
  GLOBAL   = offset 0 (population prediction alone; equals `correction` with zero support)
  GATED    = PERSONAL if support >= 3 and MAD/tail sanity holds, else GLOBAL

Evidence class: synthetic. No participant data is read.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physiotrust.method import calibration as cal  # noqa: E402
from physiotrust.method.robust_rest_eb import laplace_eb_1d  # noqa: E402

# ------------------------------------------------------------------------------------------- frozen constants
SEED = 20261205
P, J, N_REF, M_TASK, TAU = 400, len(cal.OUTCOMES), 10, 20, 0.6
LAM_ROBUST = 4.0
N_MIN, MAD_LO, MAD_HI, TAIL_MAX, SIGMA_POP = 3, 0.5, 2.0, 1.5, 1.0
HARM, DEGRADE = 1.05, 1.25
N_BOOT = 200
ARMS = ("GLOBAL", "PERSONAL", "ROBUST", "GATED")
WITNESSES = ("W0_CLEAN", "W1_LOCATION", "W2_SCALE", "W3_SPARSE", "W4_CHANNEL_LOCAL",
             "W4b_CHANNEL_LOCAL_MISSING", "W5_DISTRIBUTION", "W6_SUPPORT")
QCOLS = list(dict.fromkeys(cal.COORDINATE_QUALITY))


def freeze_sha256() -> str:
    return hashlib.sha256((HERE / "FREEZE_E29C.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------------------------------- simulation
def base_world() -> dict[str, np.ndarray]:
    """Common random numbers shared by every witness (seed of W0)."""
    rng = np.random.default_rng(SEED)
    b = rng.normal(0.0, TAU, (P, J))
    eps_ref = rng.normal(0.0, 1.0, (P, N_REF, J))
    eps_task = rng.normal(0.0, 1.0, (P, M_TASK, J))
    return {"b": b, "eps_ref": eps_ref, "xbar": b + eps_task.mean(axis=1)}


def reference(world: dict, witness: str) -> np.ndarray:
    """Reference values (P, n, J) after the frozen intervention. NaN marks a missing value."""
    w = WITNESSES.index(witness)
    rng = np.random.default_rng(SEED + 100 * w + 50)
    b, e = world["b"][:, None, :], world["eps_ref"]
    if witness == "W0_CLEAN":
        return b + e
    if witness == "W1_LOCATION":
        return b + e + 1.0
    if witness == "W2_SCALE":
        return b + 3.0 * e
    if witness == "W3_SPARSE":
        hit = rng.random(e.shape) < 0.10
        return b + e + 8.0 * hit
    if witness == "W4_CHANNEL_LOCAL":
        r = b + e
        who = rng.random(P) < 0.30
        r[who, :, 0] += 3.0
        return r
    if witness == "W4b_CHANNEL_LOCAL_MISSING":
        r = (b + e).copy()
        gone = rng.random((P, N_REF)) < 0.50
        r[:, :, 0][gone] = np.nan
        return r
    if witness == "W5_DISTRIBUTION":
        z = rng.exponential(1.0, e.shape) - 1.0
        return b + z
    raise ValueError(witness)


# ------------------------------------------------------------------------------------------- estimators
def personal(r: np.ndarray, missingness: bool = True) -> np.ndarray:
    """θ̂ from the real `calibration.correction`, through its DataFrame interface, for one participant (n, J)."""
    n = r.shape[0]
    rows = pd.DataFrame({"support_eligible": np.ones(n, bool)} | {q: np.ones(n) for q in QCOLS})
    residuals = pd.DataFrame(r, index=rows.index, columns=cal.OUTCOMES)
    theta, _, _ = cal.correction(rows, residuals, missingness)
    return np.asarray(theta, float)


def robust(r: np.ndarray) -> np.ndarray:
    return np.array([laplace_eb_1d(r[:, j], 0.0, LAM_ROBUST) for j in range(r.shape[1])])


def gate_open(r: np.ndarray) -> np.ndarray:
    """Per coordinate: support >= N_MIN and MAD within bounds and SD/MAD <= TAIL_MAX (reference only)."""
    out = np.zeros(r.shape[1], bool)
    for j in range(r.shape[1]):
        v = r[:, j][np.isfinite(r[:, j])]
        if v.size < N_MIN:
            continue
        s_mad = 1.4826 * np.median(np.abs(v - np.median(v)))
        sd = np.std(v, ddof=1)
        out[j] = (MAD_LO * SIGMA_POP <= s_mad <= MAD_HI * SIGMA_POP) and s_mad > 0 and sd / s_mad <= TAIL_MAX
    return out


def estimate(R: np.ndarray) -> dict[str, np.ndarray]:
    """All arms for a reference cube R (P, n, J)."""
    out = {a: np.zeros((P, J)) for a in ARMS}
    out["PERSONAL_CC"] = np.zeros((P, J))
    out["gate_open_rate"] = np.zeros((P, J))
    for i in range(P):  # n = 0 still goes through the real `correction` (zero-support path)
        r = R[i]
        out["PERSONAL"][i] = personal(r, True)
        out["PERSONAL_CC"][i] = personal(r, False)
        out["ROBUST"][i] = robust(r)
        g = gate_open(r)
        out["gate_open_rate"][i] = g
        out["GATED"][i] = np.where(g, out["PERSONAL"][i], 0.0)
    return out


# ------------------------------------------------------------------------------------------- metrics
def rmse(err: np.ndarray) -> float:
    return float(np.sqrt(np.mean(err ** 2)))


def spearman(theta: np.ndarray, world: dict, cols) -> float:
    vals = []
    for j in cols:
        a, b = world["xbar"][:, j] - theta[:, j], world["xbar"][:, j] - world["b"][:, j]
        vals.append(spearmanr(a, b).statistic)
    return float(np.mean(vals))


def boot_diff(err_a: np.ndarray, err_g: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    sa, sg = (err_a ** 2).mean(axis=1), (err_g ** 2).mean(axis=1)
    d = []
    for _ in range(N_BOOT):
        k = rng.integers(0, P, P)
        d.append(np.sqrt(sa[k].mean()) - np.sqrt(sg[k].mean()))
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def label(arm: str, e: float, e0: float, g: float) -> str:
    if arm == "GLOBAL":
        return "reference_unused"
    if e > HARM * g:
        return "harmful"
    if e > DEGRADE * e0:
        return "degraded"
    return "robust"


def score(est: dict, world: dict, cols, base: dict | None, seed: int) -> dict:
    b = world["b"]
    rows = {}
    g = rmse((est["GLOBAL"] - b)[:, cols])
    for arm in ARMS + ("PERSONAL_CC",):
        err = (est[arm] - b)[:, cols]
        e = rmse(err)
        ref_arm = "PERSONAL" if arm == "PERSONAL_CC" else arm
        e0 = rmse((base[ref_arm] - b)[:, cols]) if base is not None else e
        rows[arm] = {"rmse": e, "rmse_minus_global": e - g,
                     "rmse_minus_global_boot95": boot_diff(err, (est["GLOBAL"] - b)[:, cols], seed),
                     "spearman_rank_preservation": spearman(est[arm], world, cols),
                     "label": label("PERSONAL" if arm == "PERSONAL_CC" else arm, e, e0, g)}
    rows["GATED"]["gate_open_rate"] = float(est["gate_open_rate"][:, cols].mean())
    return rows


EXPECTED = {  # frozen signatures (FREEZE_E29C.md), arm -> set of acceptable labels
    "W0_CLEAN": {"PERSONAL": {"robust"}, "ROBUST": {"robust"}, "GATED": {"robust"}},
    "W1_LOCATION": {"PERSONAL": {"harmful"}, "ROBUST": {"harmful"}, "GATED": {"harmful"}},
    "W2_SCALE": {"PERSONAL": {"harmful"}, "ROBUST": {"harmful"}, "GATED": {"robust", "degraded"}},
    "W3_SPARSE": {"PERSONAL": {"harmful"}, "ROBUST": {"robust", "degraded"}, "GATED": {"robust", "degraded"}},
    "W4_CHANNEL_LOCAL:coord0": {"PERSONAL": {"harmful"}, "GATED": {"harmful"}},
    "W5_DISTRIBUTION": {"PERSONAL": {"robust"}, "ROBUST": {"degraded"}},
    "W6_SUPPORT:n0": {"PERSONAL": {"robust", "degraded"}, "GATED": {"robust", "degraded"}},
    "W6_SUPPORT:n1": {"PERSONAL": {"robust", "degraded"}, "GATED": {"robust", "degraded"}},
    "W6_SUPPORT:n2": {"PERSONAL": {"robust", "degraded"}, "GATED": {"robust", "degraded"}},
}


def run() -> dict:
    world = base_world()
    allc, c0, c19 = list(range(J)), [0], list(range(1, J))
    base_est = estimate(reference(world, "W0_CLEAN"))
    res: dict = {}
    locality: dict = {}
    for w, name in enumerate(WITNESSES):
        seed = SEED + 1000 + w
        if name == "W6_SUPPORT":
            for n in (0, 1, 2):
                est = estimate(reference(world, "W0_CLEAN")[:, :n, :])
                res[f"W6_SUPPORT:n{n}"] = score(est, world, allc, base_est, seed + n)
                if n == 0:
                    locality["W6_n0_personal_equals_global_exactly"] = bool(
                        np.array_equal(est["PERSONAL"], est["GLOBAL"]))
            continue
        est = base_est if name == "W0_CLEAN" else estimate(reference(world, name))
        if name in ("W4_CHANNEL_LOCAL", "W4b_CHANNEL_LOCAL_MISSING"):
            res[f"{name}:coord0"] = score(est, world, c0, base_est, seed)
            res[f"{name}:coords1_9"] = score(est, world, c19, base_est, seed + 500)
            for arm in ("PERSONAL", "PERSONAL_CC", "ROBUST", "GATED"):
                locality[f"{name}:{arm}:coords1_9_bit_identical_to_W0"] = bool(
                    np.array_equal(est[arm][:, 1:], base_est[arm][:, 1:]))
        else:
            res[name] = score(est, world, allc, None if name == "W0_CLEAN" else base_est, seed)
    labels = {k: {a: v[a]["label"] for a in ARMS + ("PERSONAL_CC",)} for k, v in res.items()}
    checks = []
    for k, exp in EXPECTED.items():
        for arm, ok in exp.items():
            checks.append({"witness": k, "arm": arm, "expected": sorted(ok), "observed": labels[k][arm],
                           "match": labels[k][arm] in ok})
    loc_expect = {"W4_CHANNEL_LOCAL:PERSONAL": True, "W4_CHANNEL_LOCAL:ROBUST": True, "W4_CHANNEL_LOCAL:GATED": True,
                  "W4b_CHANNEL_LOCAL_MISSING:PERSONAL": True, "W4b_CHANNEL_LOCAL_MISSING:PERSONAL_CC": False}
    for k, v in loc_expect.items():
        obs = locality[f"{k}:coords1_9_bit_identical_to_W0"]
        checks.append({"witness": k, "arm": "locality", "expected": v, "observed": obs, "match": obs == v})
    checks.append({"witness": "W6_SUPPORT:n0", "arm": "PERSONAL==GLOBAL", "expected": True,
                   "observed": locality["W6_n0_personal_equals_global_exactly"],
                   "match": locality["W6_n0_personal_equals_global_exactly"]})
    return {"schema": "physiotrust.e29c_results/1", "evidence_class": "synthetic",
            "frozen_sha256": freeze_sha256(),
            "implementation": {"PERSONAL": "physiotrust.method.calibration.correction",
                               "ROBUST": "physiotrust.method.robust_rest_eb.laplace_eb_1d(prior=0, lam=4.0)",
                               "GLOBAL": "offset 0 (population prediction)", "GATED": "PERSONAL if gate else 0"},
            "constants": {"P": P, "J": J, "n_ref": N_REF, "m_task": M_TASK, "tau": TAU, "seed": SEED,
                          "n_boot": N_BOOT, "n_min": N_MIN, "mad_bounds": [MAD_LO, MAD_HI], "tail_max": TAIL_MAX},
            "results": res, "labels": labels, "locality": locality, "prediction_checks": checks,
            "prediction_mismatches": [c for c in checks if not c["match"]]}


def main() -> int:
    out = run()
    (HERE / "E29C_RESULTS.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {"schema": "physiotrust.e29c_summary/1", "evidence_class": "synthetic",
               "frozen_sha256": out["frozen_sha256"], "labels": out["labels"], "locality": out["locality"],
               "n_prediction_checks": len(out["prediction_checks"]),
               "n_prediction_mismatches": len(out["prediction_mismatches"]),
               "prediction_mismatches": out["prediction_mismatches"],
               "rmse": {k: {a: round(v[a]["rmse"], 6) for a in ARMS + ("PERSONAL_CC",)}
                        for k, v in out["results"].items()},
               "results_sha256": hashlib.sha256((HERE / "E29C_RESULTS.json").read_bytes()).hexdigest()}
    (HERE / "E29C_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"frozen_sha256": summary["frozen_sha256"], "mismatches": summary["n_prediction_mismatches"],
                      "checks": summary["n_prediction_checks"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
