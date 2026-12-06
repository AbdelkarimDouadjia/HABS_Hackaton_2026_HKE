"""LEVIATHAN §15: an optimality certificate for the frozen E31C training optimiser (audit only; E31C is unchanged).

The E31C training objective on the 3-simplex (POP, PERSONAL, TRIM1) is

    f(w) = max_e [R_e(w) - ref_e] + TIE * R_CLEAN(w)      subject to   R_CLEAN(w) <= cap,

with every R_e(w) = sum_cells c |b - w . theta| convex and piecewise linear. For any w_k and subgradient
g_k = theta @ (c * sign(w_k . theta - b)), R_e(w) >= R_e(w_k) + g_k . (w - w_k). Kelley's cutting-plane LP in
(w, t, z_e) with only these supporting planes is a relaxation:

    LB = min t + TIE * z_CLEAN   s.t.  z_e >= cuts_e(w),  t >= z_e - ref_e (e in FAMILY),
                                       cuts_CLEAN(w) <= cap (outer relaxation of the clean constraint),  w in simplex face.

Its value is a valid lower bound on the true optimum. Any w whose *true* clean risk is <= cap gives an upper bound
UB = f(w). The certificate is the gap UB - LB, reported for the grid solution actually returned by E31C. The LP has
at most 3 + 1 + 4 variables plus one row per cut, never one row per loss term.

    python -B opt_certificate.py            (synthetic training sets only; no participant data)

Every set is also solved by the exact sparse per-term LP, so a cutting-plane run that stops before
closing its gap is still checked against the true optimum.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from physiotrust import e31c_ambiguity as A  # noqa: E402

FAM = list(A.FAMILY)


def toy_training(seed=1, sessions=25, shift=0.3, spike_frac=0.15):
    rng = np.random.default_rng(seed)
    ts = A.TrainingSet()
    rules = [("normal", 5.0)] * A.J
    for _ in range(sessions):
        lvl = rng.normal(shift, 0.6, A.J)
        V = lvl + rng.normal(0, 0.7, (5, A.J))
        V[rng.random(V.shape) < spike_frac] = np.nan
        B = lvl + rng.normal(0, 0.8, (12, A.J))
        ts.add_session(V, np.zeros(A.J), rules, B)
    return ts


class Problem:
    def __init__(self, ts, free=(0, 1, 2), cap=None):
        self.S = {e: ts.stacked(e) for e in FAM}
        self.ref = {e: min(self.R(e, w) for w in A._a0_weights()) for e in FAM}
        self.cap = self.R("CLEAN", np.array([0, 1.0, 0])) + A.EPS_TRAIN if cap is None else cap
        self.free = free

    def R(self, e, w):
        c, b, th = self.S[e]
        return float(np.sum(c * np.abs(b - w @ th)))

    def g(self, e, w):
        c, b, th = self.S[e]
        return th @ (c * np.sign(w @ th - b))

    def f(self, w):
        return max(self.R(e, w) - self.ref[e] for e in FAM) + A.TIE * self.R("CLEAN", w)

    def feasible(self, w):
        return self.R("CLEAN", w) <= self.cap + 1e-12


def certificate(P: Problem, incumbent: np.ndarray, iters: int = 400, tol: float = 1e-9) -> dict:
    """Kelley cutting planes. Variables x = (w0, w1, w2, t, z_CLEAN, z_SLOT_SPIKE, z_SHIFT, z_SCALE3)."""
    nv = 8
    zi = {e: 4 + i for i, e in enumerate(FAM)}
    cobj = np.zeros(nv)
    cobj[3], cobj[zi["CLEAN"]] = 1.0, A.TIE
    A_eq = np.zeros((1, nv))
    A_eq[0, :3] = 1.0
    bounds = [(0, 1 if j in P.free else 0) for j in range(3)] + [(None, None)] * 5
    rows, rhs = [], []
    for e in FAM:                                   # t >= z_e - ref_e
        r = np.zeros(nv)
        r[zi[e]], r[3] = 1.0, -1.0
        rows.append(r)
        rhs.append(P.ref[e])

    def add_cuts(w):
        for e in FAM:
            Rv, gv = P.R(e, w), P.g(e, w)
            r = np.zeros(nv)                        # g.w - z_e <= g.w_k - R(w_k)
            r[:3], r[zi[e]] = gv, -1.0
            rows.append(r)
            rhs.append(float(gv @ w - Rv))
            if e == "CLEAN":                        # R(w_k) + g.(w - w_k) <= cap
                r2 = np.zeros(nv)
                r2[:3] = gv
                rows.append(r2)
                rhs.append(float(P.cap - Rv + gv @ w))

    ub, w_ub = (P.f(incumbent), incumbent) if P.feasible(incumbent) else (np.inf, None)
    for w in [np.eye(3)[j] for j in P.free] + [incumbent]:
        add_cuts(w)
    lb, t0, it = -np.inf, time.time(), 0
    for it in range(1, iters + 1):
        res = linprog(cobj, A_ub=np.array(rows), b_ub=np.array(rhs), A_eq=A_eq, b_eq=[1.0], bounds=bounds,
                      method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        lb = max(lb, float(res.fun))
        w = np.clip(res.x[:3], 0, 1)
        w = w / w.sum()
        if P.feasible(w) and P.f(w) < ub:
            ub, w_ub = P.f(w), w
        if ub - lb <= tol:
            break
        add_cuts(w)
    return {"lower_bound": lb, "upper_bound_best": ub, "w_best": None if w_ub is None else w_ub.tolist(),
            "incumbent_value": P.f(incumbent), "incumbent_feasible": P.feasible(incumbent),
            "gap_incumbent": P.f(incumbent) - lb, "gap_best": ub - lb, "iterations": it, "cuts": len(rows),
            "seconds": time.time() - t0}


def exact_lp(P: Problem) -> float:
    """Exact LP with one auxiliary variable per loss term, assembled as a sparse matrix so that it also solves the
    25-session sets (about 18,000 variables and 36,000 rows; the dense form needs about 5 GiB).

    Variables: (w0, w1, w2, t, u_CLEAN..., u_SLOT_SPIKE..., u_SHIFT..., u_SCALE3...), u_k >= |w.theta_k - b_k|."""
    from scipy.sparse import coo_matrix
    sizes = {e: P.S[e][0].size for e in FAM}
    nv = 4 + sum(sizes.values())
    off, o = {}, 4
    for e in FAM:
        off[e], o = o, o + sizes[e]
    cobj = np.zeros(nv)
    cobj[3] = 1.0
    cobj[off["CLEAN"]:off["CLEAN"] + sizes["CLEAN"]] += A.TIE * P.S["CLEAN"][0]
    ri, ci, vv, rhs = [], [], [], []
    row = 0
    for e in FAM:
        c, b, th = P.S[e]
        n = sizes[e]
        k = np.arange(n)
        for s in (1.0, -1.0):                       # s*(w.theta_k) - u_k <= s*b_k
            rr = row + k
            for j in range(3):
                ri.append(rr), ci.append(np.full(n, j)), vv.append(s * th[j])
            ri.append(rr), ci.append(off[e] + k), vv.append(np.full(n, -1.0))
            rhs.append(s * b)
            row += n
        ri.append(np.full(n + 1, row)), ci.append(np.r_[off[e] + k, 3]), vv.append(np.r_[c, -1.0])
        rhs.append(np.array([P.ref[e]]))           # sum c u - t <= ref_e
        row += 1
    c = P.S["CLEAN"][0]
    ri.append(np.full(c.size, row)), ci.append(off["CLEAN"] + np.arange(c.size)), vv.append(c)
    rhs.append(np.array([P.cap]))                  # clean risk <= cap
    row += 1
    A_ub = coo_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(row, nv)).tocsr()
    A_eq = np.zeros((1, nv))
    A_eq[0, :3] = 1.0
    bounds = [(0, 1 if j in P.free else 0) for j in range(3)] + [(None, None)] + [(0, None)] * (nv - 4)
    res = linprog(cobj, A_ub=A_ub, b_ub=np.concatenate(rhs), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.fun)


def run() -> dict:
    out = {}
    for name, kw in {"toy_25_sessions": {}, "toy_shifted": {"seed": 3, "shift": 1.0},
                     "toy_heavy_missing": {"seed": 5, "spike_frac": 0.4}, "toy_small_exact": {"seed": 7,
                                                                                            "sessions": 4}}.items():
        ts = toy_training(**kw)
        fw = A.fit_fold_weights(ts)
        for arm, free in (("SHRINK_T", (0, 1)), ("MIX_T", (0, 1, 2))):
            P = Problem(ts, free=free, cap=fw["training_clean_cap"])
            cert = certificate(P, np.asarray(fw[arm], float))
            t0 = time.time()
            cert["exact_lp_optimum"] = exact_lp(P)
            cert["exact_lp_seconds"] = time.time() - t0
            cert["grid_gap_to_exact"] = cert["incumbent_value"] - cert["exact_lp_optimum"]
            cert["cutting_plane_gap_to_exact"] = cert["exact_lp_optimum"] - cert["lower_bound"]
            out[f"{name}/{arm}"] = cert
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=float))
