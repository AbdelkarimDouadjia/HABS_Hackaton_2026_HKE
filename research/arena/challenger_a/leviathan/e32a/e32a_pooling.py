"""E32A: bounded, modality-aware partial pooling of the personal correction (design + fitting engine; NOT run).

Lives outside physiotrust/ on purpose: campaign_e31c.code_manifest() hashes every top-level physiotrust/*.py, so a new
module there would silently change E31C's frozen identity.

Per coordinate j of modality m(j), with POP_j (rest-conditioned prior) and PERSONAL_j (the M18 EB rule):

    theta_j(lam) = POP_j + lam_{m(j)} * (PERSONAL_j - POP_j),        lam_m in [0, 1]

Arms fitted on cross-fitted TRAINING sessions only (identical engine for every tuned arm):

    SHRINK_T   lam_m = lam_g for all m                          1 parameter   (E31C's strongest simple reference)
    CLIP_T     theta_j = POP_j + clip(lam_g D_j, +-r)           2 parameters  (clipped global correction; grid)
    MOD_T      lam_m free, no pooling                           4 parameters  (modality shrinkage)
    PP_T       lam_m = lam_g + delta_m, penalty tau * sum|delta_m|   1-5 effective   (E32A candidate)
               tau chosen from TAU_GRID by inner two-fold cross-fitting on training sessions only;
               tau = inf is exactly SHRINK_T, so collapse to global shrinkage is a possible outcome

Training objective (convex and piecewise linear in lam for every arm except CLIP_T, solved as an exact sparse LP):

    max_{e in SIGNED} [R^_e(lam) - min_{a in A0} R^_e(a)] + tau * sum_m |lam_m - lam_g| + TIE * R^_CLEAN(lam)
    subject to R^_CLEAN(lam) <= R^_CLEAN(PERSONAL) + EPS_TRAIN.

SIGNED keeps the +delta and -delta variants as separate conditions (LEVIATHAN T8): a 0.8/1.2 method is not equal to a
1.0/1.0 method here. A0 = (POP, PERSONAL, FIXED_SHRINK, TRIM1), as in E31C.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from physiotrust import e31c_ambiguity as A  # noqa: E402

SIGNED = ("CLEAN", "SLOT_SPIKE_POS", "SLOT_SPIKE_NEG", "SHIFT_POS", "SHIFT_NEG", "SCALE3")
MODS = tuple(A.MOD_IDX)                                     # EEG, ECG, EDA, Respiration
MOD_OF = np.empty(A.J, int)
for _i, _m in enumerate(MODS):
    MOD_OF[A.MOD_IDX[_m]] = _i
TAU_GRID = (0.005, 0.01, 0.02, 0.05, np.inf)   # pooling price per unit of modality deviation; inf = SHRINK_T
EPS_TRAIN = A.EPS_TRAIN
TIE = A.TIE
ABS_MARGIN = 0.005      # practical margin on the primary contrast, absolute (normalised MAE units); never relative
CLIP_RADII = (0.25, 0.5, 1.0, 2.0, np.inf)
LAM_GRID = np.round(np.linspace(0, 1, 101), 10)
ACTIVE = 1e-6           # |delta_m| above this counts as an effective parameter


class SignedTrainingSet:
    """Cell terms per SIGNED condition: c (weight), b (target), th (3 x cells: POP, PERSONAL, TRIM1), mod (cells)."""

    def __init__(self):
        self.parts: dict[str, list] = {e: [] for e in SIGNED}
        self.sessions = 0

    def add_session(self, V: np.ndarray, prior: np.ndarray, rules, B: np.ndarray) -> None:
        c = A.term_weights(B, np.isfinite(prior))
        m = c > 0
        if not m.any():
            return
        self.sessions += 1
        qs, js = np.nonzero(m)
        for e in SIGNED:
            th = A.base_estimates(A.perturb(V, e), prior, rules)
            self.parts[e].append((c[qs, js], B[qs, js], th[:, js], MOD_OF[js]))

    def subset(self, idx) -> "SignedTrainingSet":
        """Training sessions idx only (inner cross-fitting); weights are renormalised over the subset."""
        out = SignedTrainingSet()
        out.parts = {e: [self.parts[e][i] for i in idx] for e in SIGNED}
        out.sessions = len(idx)
        return out

    def stacked(self, e: str):
        cs, bs, ts, ms = zip(*self.parts[e])
        return np.concatenate(cs) / self.sessions, np.concatenate(bs), np.concatenate(ts, axis=1), np.concatenate(ms)


def predict(th: np.ndarray, mod: np.ndarray, lam: np.ndarray, radius: float = np.inf) -> np.ndarray:
    d = lam[mod] * (th[1] - th[0])
    return th[0] + (np.clip(d, -radius, radius) if np.isfinite(radius) else d)


def risk(ts: SignedTrainingSet, e: str, lam, radius: float = np.inf) -> float:
    c, b, th, mod = ts.stacked(e)
    return float(np.sum(c * np.abs(b - predict(th, mod, np.asarray(lam, float), radius))))


def a0_risk(ts: SignedTrainingSet, e: str) -> dict[str, float]:
    c, b, th, _ = ts.stacked(e)
    out = {}
    for a, w in zip(A.A0, A._a0_weights()):
        out[a] = float(np.sum(c * np.abs(b - w @ th)))
    return out


def references(ts: SignedTrainingSet) -> tuple[dict[str, float], float]:
    r = {e: a0_risk(ts, e) for e in SIGNED}
    return {e: min(r[e].values()) for e in SIGNED}, r["CLEAN"]["PERSONAL"] + EPS_TRAIN


def objective(ts, lam, lam_g=None, tau=0.0, radius=np.inf, ref=None) -> float:
    ref = references(ts)[0] if ref is None else ref
    lam = np.asarray(lam, float)
    pen = 0.0 if lam_g is None else tau * float(np.sum(np.abs(lam - lam_g)))
    return max(risk(ts, e, lam, radius) - ref[e] for e in SIGNED) + pen + TIE * risk(ts, "CLEAN", lam, radius)


def solve_lp(ts: SignedTrainingSet, mode: str, tau: float = 0.0) -> dict[str, Any]:
    """Exact LP. mode: 'shrink' (lam_m = lam_g), 'mod' (free lam_m, no penalty), 'pp' (penalised partial pooling).

    Variables: lam_g, lam_1..lam_4, s_1..s_4 (s_m >= |lam_m - lam_g|), t, then one u per cell per condition."""
    ref, cap = references(ts)
    S = {e: ts.stacked(e) for e in SIGNED}
    n = {e: S[e][0].size for e in SIGNED}
    LG, LM, SM, T = 0, 1, 5, 9
    off, o = {}, 10
    for e in SIGNED:
        off[e], o = o, o + n[e]
    nv = o
    cobj = np.zeros(nv)
    cobj[T] = 1.0
    cobj[SM:SM + 4] = tau if mode == "pp" else 0.0
    cobj[off["CLEAN"]:off["CLEAN"] + n["CLEAN"]] += TIE * S["CLEAN"][0]
    ri, ci, vv, rhs = [], [], [], []
    row = 0

    def put(r, c, v):
        ri.append(np.atleast_1d(r))
        ci.append(np.atleast_1d(c))
        vv.append(np.atleast_1d(np.asarray(v, float)))

    for e in SIGNED:
        c, b, th, mod = S[e]
        D, P = th[1] - th[0], th[0]
        k = np.arange(n[e])
        for s in (1.0, -1.0):                       # s*(P + lam_m D - b) <= u
            rr = row + k
            put(rr, LM + mod, s * D)
            put(rr, off[e] + k, -np.ones(n[e]))
            rhs.append(s * (b - P))
            row += n[e]
        put(np.full(n[e] + 1, row), np.r_[off[e] + k, T], np.r_[c, -1.0])
        rhs.append([ref[e]])
        row += 1
    put(np.full(n["CLEAN"], row), off["CLEAN"] + np.arange(n["CLEAN"]), S["CLEAN"][0])
    rhs.append([cap])
    row += 1
    for m in range(4):                              # +-(lam_m - lam_g) <= s_m
        for s in (1.0, -1.0):
            put([row, row, row], [LM + m, LG, SM + m], [s, -s, -1.0])
            rhs.append([0.0])
            row += 1
    A_ub = coo_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(row, nv)).tocsr()
    bounds = [(0, 1)] * 5 + [(0, 0 if mode == "shrink" else None)] * 4 + [(None, None)] + [(0, None)] * (nv - 10)
    res = linprog(cobj, A_ub=A_ub, b_ub=np.concatenate([np.atleast_1d(x) for x in rhs]), bounds=bounds,
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"E32A LP failed: {res.message}")
    lam_g, lam = float(res.x[LG]), np.clip(res.x[LM:LM + 4], 0, 1)
    if mode == "shrink":
        lam = np.full(4, lam_g)
    delta = lam - lam_g
    eff = 1 + int(np.sum(np.abs(delta) > ACTIVE)) if mode == "pp" else (1 if mode == "shrink" else 4)
    return {"mode": mode, "lam_g": lam_g, "lam": lam.tolist(), "delta": delta.tolist(), "lp_value": float(res.fun),
            "effective_parameters": eff, "collapsed_to_global": bool(np.all(np.abs(delta) <= ACTIVE)),
            "training_clean": risk(ts, "CLEAN", lam), "training_clean_cap": cap,
            "training_max_regret": max(risk(ts, e, lam) - ref[e] for e in SIGNED)}


def solve_clip(ts: SignedTrainingSet) -> dict[str, Any]:
    """CLIP_T by exhaustive grid (lam_g step 0.01 x CLIP_RADII); ties go to the lowest (radius, lam) index."""
    ref, cap = references(ts)
    best = None
    for r in CLIP_RADII:
        for lg in LAM_GRID:
            lam = np.full(4, lg)
            if risk(ts, "CLEAN", lam, r) > cap + 1e-12:
                continue
            v = objective(ts, lam, None, 0.0, r, ref)
            if best is None or v < best[0] - 1e-15:
                best = (v, lg, r)
    if best is None:
        raise RuntimeError("no feasible CLIP_T point")
    v, lg, r = best
    lam = np.full(4, lg)
    return {"mode": "clip", "lam_g": float(lg), "radius": float(r), "lam": lam.tolist(), "objective": v,
            "effective_parameters": 2, "training_clean": risk(ts, "CLEAN", lam, r), "training_clean_cap": cap,
            "training_max_regret": max(risk(ts, e, lam, r) - ref[e] for e in SIGNED)}


def solve_ppc(ts: SignedTrainingSet, tau: float, start: dict | None = None, sweeps: int = 10) -> dict[str, Any]:
    """PPC_T: modality-wise partial pooling INSIDE a uniform correction budget (contract-B safe, LEVIATHAN T6).

    theta_j = POP_j + clip(lam_m D_j, +-r). The radius r and the global lam_g are CLIP_T's (fitted on the same
    training sessions). Clipping makes the objective non-convex in lam, so there is no LP certificate: lam_m is found
    by deterministic coordinate descent on LAM_GRID, starting at lam_m = lam_g, minimising
        max_e [R^_e - ref_e] + tau * sum_m |lam_m - lam_g| + TIE * R^_CLEAN   s.t. R^_CLEAN <= cap.
    A move needs a strict improvement (> 1e-12), so ties keep the pooled value. tau = inf returns CLIP_T exactly."""
    ref, cap = references(ts)
    c0 = solve_clip(ts) if start is None else start
    lg, r = c0["lam_g"], c0["radius"]
    lam = np.full(4, lg)
    if not np.isfinite(tau):
        sweeps = 0

    def val(x):
        if risk(ts, "CLEAN", x, r) > cap + 1e-12:
            return np.inf
        return objective(ts, x, lg, tau if np.isfinite(tau) else 0.0, r, ref)   # inf: lam stays at lam_g

    cur, used = val(lam), 0
    for used in range(1, sweeps + 1):
        moved = False
        for m in range(4):
            for g in LAM_GRID:
                x = lam.copy()
                x[m] = g
                v = val(x)
                if v < cur - 1e-12:
                    lam, cur, moved = x, v, True
        if not moved:
            break
    eff = 1 + int(np.sum(np.abs(lam - lg) > ACTIVE))
    return {"mode": "ppc", "lam_g": float(lg), "radius": float(r), "lam": lam.tolist(), "objective": float(cur),
            "tau": tau if np.isfinite(tau) else "inf", "sweeps": used, "effective_parameters": eff + 1,
            "collapsed_to_global": eff == 1, "training_clean": risk(ts, "CLEAN", lam, r),
            "training_clean_cap": cap, "training_max_regret": max(risk(ts, e, lam, r) - ref[e] for e in SIGNED)}


def choose_tau_ppc(ts: SignedTrainingSet, seed: int = 20261206) -> dict[str, Any]:
    """As choose_tau, for PPC_T (radius and lam_g refitted on each inner half). Ties go to the larger tau."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ts.sessions)
    halves = (np.sort(perm[: ts.sessions // 2]), np.sort(perm[ts.sessions // 2:]))
    fits = {h: ts.subset(halves[h]) for h in (0, 1)}
    starts = {h: solve_clip(fits[h]) for h in (0, 1)}
    scores = {}
    for tau in TAU_GRID:
        vals = []
        for a, b in ((0, 1), (1, 0)):
            sol = solve_ppc(fits[a], tau, starts[a])
            ev = fits[b]
            ref, _ = references(ev)
            vals.append(max(risk(ev, e, np.asarray(sol["lam"]), sol["radius"]) - ref[e] for e in SIGNED))
        scores[tau] = float(np.mean(vals))
    best = min(scores.values())
    tau = max(t for t, v in scores.items() if v <= best + 1e-9)
    return {"tau": tau, "inner_scores": {("inf" if not np.isfinite(t) else str(t)): v for t, v in scores.items()}}


def choose_tau(ts: SignedTrainingSet, seed: int = 20261206) -> dict[str, Any]:
    """Pooling strength by inner two-fold cross-fitting over TRAINING sessions only.

    For each tau in TAU_GRID, fit PP on one half and score the signed max regret (reference: A0 on the other half) on
    the other half, both ways; average. Choose the smallest average; ties within 1e-9 go to the LARGER tau (more
    pooling). tau = inf is SHRINK_T, so a full collapse to global shrinkage is always available."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ts.sessions)
    halves = (np.sort(perm[: ts.sessions // 2]), np.sort(perm[ts.sessions // 2:]))
    scores = {}
    for tau in TAU_GRID:
        vals = []
        for a, b in ((0, 1), (1, 0)):
            fit, ev = ts.subset(halves[a]), ts.subset(halves[b])
            sol = solve_lp(fit, "shrink") if not np.isfinite(tau) else solve_lp(fit, "pp", tau)
            ref, _ = references(ev)
            lam = np.asarray(sol["lam"], float)
            vals.append(max(risk(ev, e, lam) - ref[e] for e in SIGNED))
        scores[tau] = float(np.mean(vals))
    best = min(scores.values())
    tau = max(t for t, v in scores.items() if v <= best + 1e-9)
    return {"tau": tau, "inner_scores": {("inf" if not np.isfinite(t) else str(t)): v for t, v in scores.items()}}


def fit_fold(ts: SignedTrainingSet, seed: int = 20261206) -> dict[str, Any]:
    """All tuned arms of one outer fold, from training sessions only."""
    if ts.sessions < 4:
        raise RuntimeError("E32A needs at least four training sessions (two per inner half)")
    ch = choose_tau(ts, seed)
    pp = solve_lp(ts, "shrink") if not np.isfinite(ch["tau"]) else solve_lp(ts, "pp", ch["tau"])
    pp = {**pp, "mode": "pp", "tau": ch["tau"] if np.isfinite(ch["tau"]) else "inf",
          "inner_scores": ch["inner_scores"], "collapsed_to_global": bool(
              np.all(np.abs(np.asarray(pp["lam"]) - pp["lam_g"]) <= ACTIVE))}
    pp["effective_parameters"] = 1 + int(np.sum(np.abs(np.asarray(pp["lam"]) - pp["lam_g"]) > ACTIVE))
    clip = solve_clip(ts)
    chc = choose_tau_ppc(ts, seed)
    ppc = {**solve_ppc(ts, chc["tau"], clip), "inner_scores": chc["inner_scores"]}
    return {"SHRINK_T": solve_lp(ts, "shrink"), "MOD_T": solve_lp(ts, "mod"), "PP_T": pp,
            "CLIP_T": clip, "PPC_T": ppc, "training_sessions": ts.sessions}


def training_frontier(ts: SignedTrainingSet) -> list[dict[str, float]]:
    """Training-only clean-cost / signed-max-regret frontier of the global shrinkage family (lam_g grid)."""
    ref, cap = references(ts)
    pts = [{"lam_g": float(lg), "clean": risk(ts, "CLEAN", np.full(4, lg)),
            "max_regret": max(risk(ts, e, np.full(4, lg)) - ref[e] for e in SIGNED)} for lg in LAM_GRID]
    front, best = [], np.inf
    for p in sorted(pts, key=lambda p: (p["clean"], p["max_regret"])):
        if p["max_regret"] < best - 1e-15:
            front.append({**p, "within_cap": p["clean"] <= cap + 1e-12})
            best = p["max_regret"]
    return front


# ------------------------------------------------------------------------------------------------ synthetic only
def synthetic_training(seed=1, sessions=30, signal=(1.0, 0.5, 0.0, 0.3), spike_frac=0.1, k=A.K, queries=12):
    """Synthetic sessions with modality-specific personal signal: the target carries `signal[m]` of the session's
    personal level, the support always carries all of it. signal[m] = 0 makes personal correction useless for m."""
    rng = np.random.default_rng(seed)
    ts = SignedTrainingSet()
    rules = [("normal", 5.0)] * A.J
    s = np.asarray(signal, float)[MOD_OF]
    for _ in range(sessions):
        lvl = rng.normal(0.0, 0.8, A.J)
        V = lvl + rng.normal(0, 0.7, (A.K, A.J))
        V[rng.random(V.shape) < spike_frac] = np.nan
        V[k:] = np.nan                               # acquisition budget: keep the earliest k physical slots
        B = s * lvl + rng.normal(0, 0.8, (queries, A.J))
        ts.add_session(V, np.zeros(A.J), rules, B)
    return ts
