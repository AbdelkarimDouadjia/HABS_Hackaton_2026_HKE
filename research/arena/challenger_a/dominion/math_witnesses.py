"""Executable witnesses for MATHEMATICS.md, run against the implemented functions (not re-implementations).

W1  coherent-shift counterexample: with a FIXED prior, a coherent +1 shift changes the b = 1 deletion-envelope width
    of the normal rule from 0 to 1/18 (= 0.0555...) on constant support [0,0,0,0,0] (pi = 0, lam = 5).
W2  constant support r_i = a, delta = a - pi: width(D) = |delta| (c(n) - c(n-D)), c(m) = m/(m+lam), c(0) = 0 (normal
    rule); for n - D > 0 this is |delta| lam D / ((n + lam)(n - D + lam)).
W3  general bound under a fixed prior: |width(r + delta) - width(r)| <= |delta| * kappa, with
    kappa = lam D / ((n + lam)(n - D + lam)) for the normal rule and kappa = 1 for huber / laplace; zero rule: 0.
W4  joint translation (support AND prior shifted by delta): the envelope translates by delta, width unchanged exactly.
W5  normal rule, FIXED retained cardinality m = n - d: the per-d width U_d - L_d is shift-invariant.
W6  physical-slot witness: E30C's SPIKE perturbs the earliest finite value per coordinate, so with missingness it
    corrupts different physical clips on different coordinates.
W7  minimax-regret identity on a finite condition set: sup_p [R_p(f) - min_a R_p(a)] = max_e [R_e(f) - min_a R_e(a)].
W8  convex-combination bound: MAE(sum_a w_a yhat_a) <= sum_a w_a MAE(yhat_a) on identical keys and weights.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from physiotrust import e30c_reference as R30  # noqa: E402
from physiotrust import reference_stability as RS  # noqa: E402


def width(v, b, prior, lam, kind="normal") -> float:
    return RS.envelope(np.asarray(v, float), b, prior=prior, lam=lam, kind=kind).width


def _c(m: int, lam: float) -> float:
    """Weight of a coherent shift on the normal-rule estimate with m retained values: m/(m+lam); theta_0 = pi."""
    return m / (m + lam) if m > 0 else 0.0


def kappa_normal(n: int, lam: float, D: int) -> float:
    """c(n) - c(n - D) = lam D / ((n + lam)(n - D + lam)) when n - D > 0 (c is increasing in m)."""
    return _c(n, lam) - _c(n - D, lam)


def w1_counterexample() -> dict:
    w0 = width([0, 0, 0, 0, 0], 1, 0.0, 5.0)
    w1 = width([1, 1, 1, 1, 1], 1, 0.0, 5.0)
    full = RS.estimate(np.ones(5), prior=0.0, lam=5.0, kind="normal")
    one_del = RS.estimate(np.ones(4), prior=0.0, lam=5.0, kind="normal")
    return {"width_before": w0, "width_after": w1, "full_estimate": full, "one_deletion_estimate": one_del,
            "expected_width_after": 1 / 18}


def w2_constant_support(n: int, lam: float, a: float, pi: float, D: int) -> tuple[float, float]:
    """(implemented width, closed form) for constant support a under the normal rule."""
    return width(np.full(n, a), D, pi, lam), abs(a - pi) * kappa_normal(n, lam, min(D, n))


def w3_shift_change(v, b, prior, lam, kind, delta) -> tuple[float, float]:
    """(|width change| under a fixed-prior shift, the bound)."""
    v = np.asarray(v, float)
    n = int(np.isfinite(v).sum())
    D = min(b, n)
    dw = abs(width(v + delta, b, prior, lam, kind) - width(v, b, prior, lam, kind))
    k = 0.0 if kind == "zero" else (kappa_normal(n, lam, D) if kind == "normal" else 1.0)
    return dw, abs(delta) * k


def w4_joint_translation(v, b, prior, lam, kind, delta) -> tuple[float, float, float]:
    e0 = RS.envelope(np.asarray(v, float), b, prior=prior, lam=lam, kind=kind)
    e1 = RS.envelope(np.asarray(v, float) + delta, b, prior=prior + delta, lam=lam, kind=kind)
    return e1.width - e0.width, e1.lower - e0.lower - delta, e1.upper - e0.upper - delta


def w5_per_d_widths(v, b, prior, lam, delta) -> float:
    e0 = RS.envelope(np.asarray(v, float), b, prior=prior, lam=lam, kind="normal")
    e1 = RS.envelope(np.asarray(v, float) + delta, b, prior=prior, lam=lam, kind="normal")
    return max(abs((u1 - l1) - (u0 - l0)) for l0, u0, l1, u1 in
               zip(e0.lower_by_d, e0.upper_by_d, e1.lower_by_d, e1.upper_by_d))


def w6_physical_slot() -> dict:
    """Coordinate A observed on clip 1; coordinate B missing on clip 1 and observed on clip 2."""
    V = np.array([[0.0, np.nan], [0.0, 0.0], [0.0, 0.0]])
    W = R30.perturb(V, "SPIKE_POS")
    changed = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.nan_to_num(W - V)))]
    return {"changed_cells_(clip_row,coordinate)": changed, "rows_touched": sorted({i for i, _ in changed}),
            "single_physical_clip": len({i for i, _ in changed}) == 1}


def w7_minimax_identity(R: np.ndarray, f: int, n_random: int = 2000, seed: int = 0) -> tuple[float, float]:
    """(max over sampled simplex points incl. vertices, max_e regret). R: conditions x arms (arm f included)."""
    E = R.shape[0]
    rng = np.random.default_rng(seed)
    P = np.r_[np.eye(E), rng.dirichlet(np.ones(E), n_random)]
    mix = P @ R
    sup = float(np.max(mix[:, f] - mix.min(axis=1)))
    return sup, float(np.max(R[:, f] - R.min(axis=1)))


def w8_convex_bound(y, preds, w, weights) -> tuple[float, float]:
    y, preds, w, weights = map(lambda x: np.asarray(x, float), (y, preds, w, weights))
    mix = np.einsum("a,aq->q", w, preds)
    lhs = float(np.sum(weights * np.abs(y - mix)) / weights.sum())
    rhs = float(sum(w[a] * np.sum(weights * np.abs(y - preds[a])) / weights.sum() for a in range(len(w))))
    return lhs, rhs


def report() -> dict:
    out: dict[str, Any] = {"W1": w1_counterexample(), "W6": w6_physical_slot()}
    out["W2_grid_max_abs_error"] = max(abs(x - y) for n, lam, a, D in itertools.product(
        (2, 3, 5, 8), (0.5, 1.0, 5.0, 20.0), (-3.0, 0.7, 2.0), (1, 2, 3)) for x, y in
        [w2_constant_support(n, lam, a, 0.25, D)])
    # how large can a fixed-prior unit shift move the width, per rule, on random support? (laplace can move a lot)
    rng = np.random.default_rng(20261206)
    worst = {k: 0.0 for k in RS.KINDS}
    for _ in range(300):
        v = rng.normal(0, 1, rng.integers(2, 7))
        for k in RS.KINDS:
            dw, _ = w3_shift_change(v, 1, 0.0, 2.0, k, 3.0)
            worst[k] = max(worst[k], dw / 3.0)
    out["W3_max_width_change_per_unit_shift_lam2"] = worst
    out["W3_normal_kappa_n5_lam5_D1"] = kappa_normal(5, 5.0, 1)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=1, default=float))
