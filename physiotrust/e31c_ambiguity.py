"""E31C: ambiguity-aware personal calibration by training-only constrained minimax regret (FREEZE_E31C.md).

Setting = E19/E30C exactly (Day-2 held sessions, K = 5 support clips, eye-free M18 population, outer participant folds
"session-outer"). The question: at a matched clean cost, does a training-learned convex combination of the prior, the
operational personal estimate and a trimmed personal estimate reduce worst-condition regret beyond the best
training-tuned shrinkage factor?

Per coordinate the three base estimates are
    POP       pi (the rest-conditioned M18 prior; POP is NOT a non-personal model: the prior already uses rest data)
    PERSONAL  the M18 per-coordinate EB rule (= apply_eb on CLEAN; parity is checked)
    TRIM1     the M18 rule after dropping the support value farthest from the support median (n >= 3)
and FIXED_SHRINK = (POP + PERSONAL) / 2 (a fixed point of the shrinkage family, reported for continuity with E30C).
Candidates (weights learned on cross-fitted TRAINING sessions of the outer fold only; never on held data):
    SHRINK_T   w_POP POP + w_P PERSONAL                (one free parameter: the strongest simple reference)
    MIX_T      w_POP POP + w_P PERSONAL + w_T TRIM1    (primary candidate)
    CLEAN_FIT  MIX_T's family fitted to CLEAN training risk only, unconstrained (negative control)
    SELECTED   the base arm with the lowest training max regret under the clean constraint (reported)
Weights solve, on training risks R^_e (convex, piecewise linear; barycentric grid 0.01 refined to 0.001):
    minimise max_e [R^_e(w) - min_{a in A0} R^_e(a)]  s.t.  R^_CLEAN(w) <= R^_CLEAN(PERSONAL) + EPS_TRAIN,  w in simplex
with A0 = {POP, PERSONAL, FIXED_SHRINK, TRIM1} and E = {CLEAN, SLOT_SPIKE, SHIFT, SCALE3} (frozen).
Conditions perturb support residuals only; queries and targets are never changed. SLOT_SPIKE corrupts every observed
coordinate of ONE physical support clip (the earliest clip with any observed coordinate) by +-4 and leaves missing
coordinates missing; COORD_SPIKE (E30C's per-coordinate earliest-value spike) is kept as a descriptive condition.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from . import campaign_e16 as C16
from . import campaign_e6_e7 as C67
from . import e30c_reference as R30
from . import engine as E
from . import study
from .method import robust_rest_eb as rr
from .method import session_models as sm

K, DAY, J, MOD_IDX = R30.K, R30.DAY, R30.J, R30.MOD_IDX
SPIKE, SHIFT, SCALE = 4.0, 1.0, 3.0
EPS_TRAIN = 0.0025                 # training clean budget (half the evaluation margin, room for sampling noise)
MARGIN = 0.005                     # clean noninferiority margin at evaluation (upper 95% bound)
PRACTICAL_REL = 0.20               # practical margin: >= 20% lower max regret than SHRINK_T
TIE = 1e-6                         # tie-break weight on training CLEAN risk (far below any regret difference)
N_BOOT, SEED_BOOT = 2000, 20261231
MIN_SESSIONS = 30
VARIANTS = ("CLEAN", "SLOT_SPIKE_POS", "SLOT_SPIKE_NEG", "SHIFT_POS", "SHIFT_NEG", "SCALE3",
            "COORD_SPIKE_POS", "COORD_SPIKE_NEG")
POOLED = {"CLEAN": ("CLEAN",), "SLOT_SPIKE": ("SLOT_SPIKE_POS", "SLOT_SPIKE_NEG"), "SHIFT": ("SHIFT_POS", "SHIFT_NEG"),
          "SCALE3": ("SCALE3",), "COORD_SPIKE": ("COORD_SPIKE_POS", "COORD_SPIKE_NEG")}
FAMILY = ("CLEAN", "SLOT_SPIKE", "SHIFT", "SCALE3")           # the frozen condition family of the primary endpoint
BASE = ("POP", "PERSONAL", "TRIM1")                          # mixture components
A0 = ("POP", "PERSONAL", "FIXED_SHRINK", "TRIM1")            # fixed comparator family of the regret reference
CANDIDATES = ("SHRINK_T", "MIX_T", "CLEAN_FIT", "SELECTED")
ARMS = A0 + CANDIDATES
W_FIXED = {"FIXED_SHRINK": np.array([0.5, 0.5, 0.0])}


# ------------------------------------------------------------------------------------------------ perturbations
def slot_row(V: np.ndarray) -> int | None:
    """The physical slot: the earliest support clip (row) with at least one observed coordinate."""
    rows = np.flatnonzero(np.isfinite(V).any(axis=1))
    return int(rows[0]) if rows.size else None


def perturb(V: np.ndarray, kind: str) -> np.ndarray:
    W = np.array(V, float, copy=True)
    if kind in ("CLEAN", "SHIFT_POS", "SHIFT_NEG", "SCALE3"):
        return R30.perturb(W, kind)
    if kind in ("SLOT_SPIKE_POS", "SLOT_SPIKE_NEG"):
        i = slot_row(W)
        if i is not None:
            W[i] += SPIKE if kind == "SLOT_SPIKE_POS" else -SPIKE    # NaN stays NaN: missing coordinates untouched
        return W
    if kind in ("COORD_SPIKE_POS", "COORD_SPIKE_NEG"):
        return R30.perturb(W, kind.replace("COORD_", ""))
    raise ValueError(kind)


def slot_accounting(V: np.ndarray) -> dict[str, int]:
    """Physical vs coordinate-level support of one session (aggregated across sessions, never exported per session)."""
    i = slot_row(V)
    fin = np.isfinite(V)
    observed_anywhere = fin.any(axis=0)
    return {"nominal_clips": K, "valid_clips": int(fin.any(axis=1).sum()), "slot_perturbed": int(i is not None),
            "slot_row": -1 if i is None else i,
            "affected_coordinates": 0 if i is None else int(fin[i].sum()),
            "unavailable_on_slot_but_observed_elsewhere": 0 if i is None else int((~fin[i] & observed_anywhere).sum()),
            "coordinates_with_support": int(observed_anywhere.sum())}


# ------------------------------------------------------------------------------------------------ estimates
def base_estimates(V: np.ndarray, prior: np.ndarray, rules: list[tuple[str, float]]) -> np.ndarray:
    """3 x J matrix (POP, PERSONAL, TRIM1) for one perturbed support matrix."""
    out = np.empty((3, J))
    for j in range(J):
        v = V[:, j][np.isfinite(V[:, j])]
        kind, lam = rules[j]
        est = lambda x: R30.RS.estimate(x, prior=float(prior[j]), lam=lam, kind=kind)  # noqa: E731
        out[0, j] = float(prior[j])
        out[1, j] = est(v)
        out[2, j] = est(R30._trim1(v))
    return out


def term_weights(B: np.ndarray, ok_j: np.ndarray) -> np.ndarray:
    """Per-cell weights c (queries x J) so that sum c |B - theta| = the equal-modality session score (R30)."""
    fin = np.isfinite(B) & ok_j[None, :]
    c = np.zeros(B.shape)
    nq = fin.sum(axis=0)
    mods = [m for m, idx in MOD_IDX.items() if (nq[idx] > 0).any()]
    for m in mods:
        idx = [j for j in MOD_IDX[m] if nq[j] > 0]
        for j in idx:
            c[fin[:, j], j] = 1.0 / (len(mods) * len(idx) * nq[j])
    return c


def session_score(B: np.ndarray, theta: np.ndarray, c: np.ndarray) -> float:
    m = c > 0
    return float(np.sum(c[m] * np.abs(B - theta[None, :])[m])) if m.any() else np.nan


def _support_and_prior(pop, support: pd.DataFrame, residual: pd.DataFrame, q: pd.DataFrame):
    return R30._support_matrix(support, residual), R30._prior(pop, q)


# ------------------------------------------------------------------------------------------------ training LP
class TrainingSet:
    """Cell-level terms of cross-fitted training sessions: for each condition, (c, B, theta_base) stacked."""

    def __init__(self):
        self.parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {e: [] for e in POOLED}
        self.sessions = 0

    def add_session(self, V: np.ndarray, prior: np.ndarray, rules, B: np.ndarray) -> None:
        ok_j = np.isfinite(prior)
        c = term_weights(B, ok_j)
        m = c > 0
        if not m.any():
            return
        self.sessions += 1
        for e in FAMILY:                                  # training uses the frozen family only
            variants = POOLED[e]
            for p in variants:
                th = base_estimates(perturb(V, p), prior, rules)                       # 3 x J
                qs, js = np.nonzero(m)
                self.parts[e].append((c[qs, js] / len(variants), B[qs, js], th[:, js]))

    def stacked(self, e: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cs, bs, ts = zip(*self.parts[e])
        return np.concatenate(cs) / self.sessions, np.concatenate(bs), np.concatenate(ts, axis=1)


def risk(ts: TrainingSet, e: str, w: np.ndarray) -> float:
    c, b, th = ts.stacked(e)
    return float(np.sum(c * np.abs(b - w @ th)))


def simplex_grid(step: float, free=(0, 1, 2), center: np.ndarray | None = None, radius: float | None = None):
    """Barycentric grid on the face of the 3-simplex spanned by `free` (optionally a box around `center`)."""
    n = int(round(1 / step))
    pts = []
    for i in range(n + 1):
        for k in range(n + 1 - i):
            w = np.array([i, n - i - k, k], float) / n                  # (POP, PERSONAL, TRIM1)
            if any(w[a] > 0 for a in range(3) if a not in free):
                continue
            if center is not None and np.max(np.abs(w - center)) > radius + 1e-12:
                continue
            pts.append(w)
    return np.array(pts)


def grid_risks(ts: TrainingSet, G: np.ndarray, conds, chunk: int = 256) -> dict[str, np.ndarray]:
    """Exact training risk of every grid weight vector, per condition (vectorised in chunks)."""
    out = {}
    for e in conds:
        c, b, th = ts.stacked(e)
        r = np.empty(len(G))
        for s0 in range(0, len(G), chunk):
            Gc = G[s0:s0 + chunk]
            r[s0:s0 + chunk] = (np.abs(b[None, :] - Gc @ th) * c[None, :]).sum(axis=1)
        out[e] = r
    return out


def solve_weights(ts: TrainingSet, family=FAMILY, free=(0, 1, 2), clean_cap: float | None = None,
                  objective: str = "minimax", include: tuple = ()) -> np.ndarray:
    """Minimise the convex piecewise-linear training objective over the simplex face `free`.

    objective 'minimax': max_e [R^_e(w) - min_{A0} R^_e] + TIE * R^_CLEAN(w), subject to R^_CLEAN(w) <= clean_cap;
    objective 'clean'  : R^_CLEAN(w) (negative control). Coarse barycentric grid (step 0.01), then a step-0.001 grid
    in a +-0.02 box around the coarse optimum; `include` adds candidate points (MIX_T always includes the SHRINK_T
    solution, so the nested family can never do worse in training). Ties: the lowest index. The PERSONAL vertex
    lies on every grid and is feasible whenever clean_cap >= R^_CLEAN(PERSONAL).
    """
    conds = list(family) if objective == "minimax" else ["CLEAN"]
    ref = {e: min(risk(ts, e, w) for w in _a0_weights()) for e in conds}

    def best(G):
        R = grid_risks(ts, G, set(conds) | {"CLEAN"})
        if objective == "minimax":
            val = np.max(np.stack([R[e] - ref[e] for e in conds]), axis=0) + TIE * R["CLEAN"]
        else:
            val = R["CLEAN"].copy()
        if clean_cap is not None:
            val[R["CLEAN"] > clean_cap + 1e-12] = np.inf
        k = int(np.argmin(val))
        if not np.isfinite(val[k]):
            raise RuntimeError("no feasible weight on the grid")
        return G[k]

    w0 = best(simplex_grid(0.01, free))
    fine = simplex_grid(0.001, free, center=w0, radius=0.02)
    return best(np.r_[np.array(include, float).reshape(-1, 3), fine] if include else fine)


def _a0_weights() -> list[np.ndarray]:
    return [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0.5, 0.5, 0]), np.array([0, 0, 1.0])]


def fit_fold_weights(ts: TrainingSet) -> dict[str, Any]:
    cap = risk(ts, "CLEAN", np.array([0, 1.0, 0])) + EPS_TRAIN
    w_shrink = solve_weights(ts, free=(0, 1), clean_cap=cap)
    w_mix = solve_weights(ts, free=(0, 1, 2), clean_cap=cap, include=(w_shrink,))
    w_clean = solve_weights(ts, free=(0, 1, 2), objective="clean")
    tr = {a: {e: risk(ts, e, w) for e in FAMILY} for a, w in zip(A0, _a0_weights())}
    ref = {e: min(tr[a][e] for a in A0) for e in FAMILY}
    eligible = [a for a in A0 if tr[a]["CLEAN"] <= cap + 1e-12]
    sel = min(eligible, key=lambda a: (max(tr[a][e] - ref[e] for e in FAMILY), A0.index(a)))
    train_mr = {n: max(risk(ts, e, w) - ref[e] for e in FAMILY)
                for n, w in (("SHRINK_T", w_shrink), ("MIX_T", w_mix), ("CLEAN_FIT", w_clean))}
    return {"SHRINK_T": w_shrink, "MIX_T": w_mix, "CLEAN_FIT": w_clean,
            "SELECTED": _a0_weights()[A0.index(sel)], "selected_arm": sel, "training_sessions": ts.sessions,
            "training_max_regret": train_mr, "training_clean_cap": cap}


def training_set(train: pd.DataFrame, cfg: dict) -> TrainingSet:
    """Cross-fitted training sessions: each half residualised and ruled by a population fitted on the other half."""
    split = sm.folds(train, 2, "e31c-weights", cfg["seed"])
    ts = TrainingSet()
    for h in (0, 1):
        fit, oth = train[split != h], train[split == h]
        if len(fit) < 30 or fit.participant_id.nunique() < 2 or oth.empty:
            continue
        pop_h = C67.DayPopulation(fit, cfg, DAY)
        rules_h = [(str(k), float(l)) for k, l in pop_h.rules]
        res_h, _ = pop_h.residualize(oth)
        stim = pd.Series(True, index=oth.index)
        for support, q in C67.day_sessions(oth, stim, stim, True, target_day=DAY):
            q = q[res_h.loc[q.index].notna().any(axis=1)]
            if q.empty:
                continue
            V, pr = _support_and_prior(pop_h, support, res_h, q)
            if V.shape[0]:
                ts.add_session(V, pr, rules_h, res_h.loc[q.index].to_numpy(dtype=float))
    return ts


# ------------------------------------------------------------------------------------------------ held evaluation
def _arm_weights(fw: dict) -> dict[str, np.ndarray]:
    return {"POP": np.array([1.0, 0, 0]), "PERSONAL": np.array([0, 1.0, 0]), "FIXED_SHRINK": W_FIXED["FIXED_SHRINK"],
            "TRIM1": np.array([0, 0, 1.0]), **{a: fw[a] for a in CANDIDATES}}


def held_record(V, pr, rules, B, fw) -> dict:
    ok_j = np.isfinite(pr)
    c = term_weights(B, ok_j)
    W = _arm_weights(fw)
    score, mods = {}, {}
    for p in VARIANTS:
        th = base_estimates(perturb(V, p), pr, rules)
        for a, w in W.items():
            theta = w @ th
            score[(a, p)] = session_score(B, theta, c)
            err = np.abs(B - theta[None, :])
            fin = np.isfinite(err) & ok_j[None, :]
            cj = np.array([err[fin[:, j], j].mean() if fin[:, j].any() else np.nan for j in range(J)])
            mods[(a, p)] = {m: float(np.nanmean(cj[idx])) if np.isfinite(cj[idx]).any() else np.nan
                            for m, idx in MOD_IDX.items()}
    return {"score": score, "mods": mods, "slot": slot_accounting(V)}


def session_records(frame: pd.DataFrame, cfg: dict | None = None) -> tuple[list[dict], dict]:
    cfg = cfg or E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    recs, folds, seen, keys, parity = [], {}, set(), [], 0.0
    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        fw = fit_fold_weights(training_set(train, cfg))          # training only: held data never enter here
        pop = C67.DayPopulation(train, cfg, DAY)
        rules = [(str(k), float(l)) for k, l in pop.rules]
        residual, _ = pop.residualize(held)
        stim = pd.Series(True, index=held.index)
        n_f = 0
        for support, q in C67.day_sessions(held, stim, stim, True, target_day=DAY):
            q = q[residual.loc[q.index].notna().any(axis=1)]
            if q.empty:
                continue
            pid = str(q.participant_id.iloc[0])
            if pid in seen:
                raise RuntimeError("one held Day-2 session per participant violated")
            seen.add(pid)
            V, pr = _support_and_prior(pop, support, residual, q)
            B = residual.loc[q.index].to_numpy(dtype=float)
            ref = rr.apply_eb(support, residual, K, pr, pop.rules)
            rec = held_record(V, pr, rules, B, fw)
            dev = np.abs(base_estimates(V, pr, rules)[1] - ref)
            fin = np.isfinite(pr)
            parity = max(parity, float(np.max(dev[fin])) if fin.any() else 0.0)
            if not np.all(np.isfinite(dev[fin])):
                parity = float("nan")                      # fail closed: the scorer rejects a non-finite parity
            rec |= {"fold": int(f), "n_queries": int(len(q))}
            keys.extend(C16._key(pid, i) for i in q.index)
            recs.append(rec)
            n_f += 1
        folds[int(f)] = {"held_sessions": n_f, "training_sessions": fw["training_sessions"],
                         "selected_arm": fw["selected_arm"], "training_clean_cap": fw["training_clean_cap"],
                         "training_max_regret": fw["training_max_regret"],
                         "weights": {a: dict(zip(BASE, map(float, fw[a]))) for a in ("SHRINK_T", "MIX_T", "CLEAN_FIT")}}
    meta = {"folds": folds, "personal_parity_max_abs": parity,
            "query_key_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()}
    return recs, meta


def _pool(recs: list[dict], a: str, e: str) -> np.ndarray:
    return np.array([np.mean([r["score"][(a, p)] for p in POOLED[e]]) for r in recs])


def max_regret(S: dict, idx: np.ndarray | None = None) -> dict[str, float]:
    """Participant-balanced max regret over FAMILY against min over A0, on sessions idx (all if None)."""
    m = {k: (v if idx is None else v[idx]).mean() for k, v in S.items()}
    ref = {e: min(m[(a, e)] for a in A0) for e in FAMILY}
    return {a: max(m[(a, e)] - ref[e] for e in FAMILY) for a in ARMS}


def evaluate(recs: list[dict], meta: dict) -> dict[str, Any]:
    n = len(recs)
    if n < MIN_SESSIONS:
        return {"status": "computed", "insufficient_sessions": True, "sessions": n, "frozen": frozen(),
                "meta": _public_meta(meta)}
    S = {(a, e): _pool(recs, a, e) for a in ARMS for e in POOLED}
    if any(not np.isfinite(v).all() for v in S.values()):
        raise RuntimeError("non-finite session score")
    mae = {e: {a: float(S[(a, e)].mean()) for a in ARMS} for e in POOLED}
    ref = {e: min(mae[e][a] for a in A0) for e in FAMILY}
    regret = {a: {e: mae[e][a] - ref[e] for e in FAMILY} for a in ARMS}
    mr = max_regret({k: v for k, v in S.items() if k[1] in FAMILY})
    # per-participant oracle regret: an upper bound on regret under participant-dependent conditions
    per = {a: float(np.mean(np.max(np.stack([S[(a, e)] - np.min(np.stack([S[(b, e)] for b in A0]), axis=0)
                                             for e in FAMILY]), axis=0))) for a in ARMS}
    rng = np.random.default_rng(SEED_BOOT)
    SF = {k: v for k, v in S.items() if k[1] in FAMILY}
    draws = {"delta": [], "clean_mix": [], "clean_shrink": [], "clean_fixed": [], "shrink_vs_personal": [],
             "neg_control": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        b = max_regret(SF, i)
        draws["delta"].append(b["SHRINK_T"] - b["MIX_T"])
        draws["shrink_vs_personal"].append(b["PERSONAL"] - b["SHRINK_T"])
        draws["neg_control"].append(b["CLEAN_FIT"] - b["MIX_T"])
        for k, a in (("clean_mix", "MIX_T"), ("clean_shrink", "SHRINK_T"), ("clean_fixed", "FIXED_SHRINK")):
            draws[k].append(S[(a, "CLEAN")][i].mean() - S[("PERSONAL", "CLEAN")][i].mean())

    def ci(k, point):
        d = np.asarray(draws[k])
        return {"mean": float(point), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                "upper95_one_sided": float(np.quantile(d, .95))}

    contrasts = {
        "MAXREGRET_SHRINK_T_minus_MIX_T": ci("delta", mr["SHRINK_T"] - mr["MIX_T"]),
        "MAXREGRET_PERSONAL_minus_SHRINK_T": ci("shrink_vs_personal", mr["PERSONAL"] - mr["SHRINK_T"]),
        "MAXREGRET_CLEAN_FIT_minus_MIX_T": ci("neg_control", mr["CLEAN_FIT"] - mr["MIX_T"]),
        "CLEAN_MIX_T_minus_PERSONAL": ci("clean_mix", mae["CLEAN"]["MIX_T"] - mae["CLEAN"]["PERSONAL"]),
        "CLEAN_SHRINK_T_minus_PERSONAL": ci("clean_shrink", mae["CLEAN"]["SHRINK_T"] - mae["CLEAN"]["PERSONAL"]),
        "CLEAN_FIXED_SHRINK_minus_PERSONAL": ci("clean_fixed",
                                                mae["CLEAN"]["FIXED_SHRINK"] - mae["CLEAN"]["PERSONAL"]),
    }
    modality = {e: {a: {m: float(np.nanmean([np.mean([r["mods"][(a, p)][m] for p in POOLED[e]]) for r in recs]))
                        for m in MOD_IDX} for a in ARMS} for e in POOLED}
    slot = [r["slot"] for r in recs]
    acct = {"sessions": n, "nominal_clips": int(sum(s["nominal_clips"] for s in slot)),
            "valid_clips": int(sum(s["valid_clips"] for s in slot)),
            "physically_perturbed_slots": int(sum(s["slot_perturbed"] for s in slot)),
            "affected_coordinate_sessions": int(sum(s["affected_coordinates"] for s in slot)),
            "unavailable_on_slot_but_observed_elsewhere": int(sum(s["unavailable_on_slot_but_observed_elsewhere"]
                                                                  for s in slot)),
            "coordinate_sessions_with_support": int(sum(s["coordinates_with_support"] for s in slot)),
            "slot_row_counts": {str(k): int(sum(s["slot_row"] == k for s in slot)) for k in range(-1, K)}}
    return {"status": "computed", "insufficient_sessions": False, "sessions": n,
            "queries": int(sum(r["n_queries"] for r in recs)), "mae_equal_modality": mae, "regret": regret,
            "max_regret": mr, "participant_oracle_regret": per,
            "worst_condition": {a: max(FAMILY, key=lambda e: regret[a][e]) for a in ARMS},
            "worst_mae": {a: max(mae[e][a] for e in FAMILY) for a in ARMS},
            "degradation": {e: {a: mae[e][a] - mae["CLEAN"][a] for a in ARMS} for e in POOLED if e != "CLEAN"},
            "mae_modality": modality,
            "worst_modality": {e: {a: max(modality[e][a], key=lambda m: modality[e][a][m]) for a in ARMS}
                               for e in POOLED},
            "contrasts": contrasts, "slot_accounting": acct,
            "frozen": frozen(),
            "meta": _public_meta(meta)}


def frozen() -> dict[str, Any]:
    return {"K": K, "day": DAY, "spike": SPIKE, "shift": SHIFT, "scale": SCALE, "eps_train": EPS_TRAIN,
            "margin": MARGIN, "practical_rel": PRACTICAL_REL, "tie": TIE, "n_boot": N_BOOT, "seed_boot": SEED_BOOT,
            "family": list(FAMILY), "a0": list(A0), "min_sessions": MIN_SESSIONS}


def _public_meta(meta: dict) -> dict:
    return {k: meta[k] for k in ("folds", "personal_parity_max_abs", "query_key_sha256") if k in meta}


def labels(a: dict[str, Any]) -> dict[str, Any]:
    """Frozen decision rules (FREEZE_E31C.md section 6). Pure function of the aggregate analysis."""
    if a.get("insufficient_sessions"):
        s = "insufficient_sessions"
        return {"status": "decided", "label": s, "label_clean": s, "label_shrink": s, "label_fixed_clean": s,
                "label_negative_control": s, "predictions": {}}
    C, mr, folds = a["contrasts"], a["max_regret"], a["meta"]["folds"]
    d = C["MAXREGRET_SHRINK_T_minus_MIX_T"]
    lo, hi = d["ci95"]
    clean_ok = C["CLEAN_MIX_T_minus_PERSONAL"]["upper95_one_sided"] <= MARGIN
    trim_used = sum(1 for f in folds.values() if f["weights"]["MIX_T"]["TRIM1"] > 1e-9)
    if trim_used == 0:
        prim = "trim_component_not_selected"
    elif lo > 0 and clean_ok and d["mean"] >= PRACTICAL_REL * mr["SHRINK_T"]:
        prim = "mixture_reduces_max_regret"
    elif lo > 0 and clean_ok:
        prim = "mixture_gain_below_practical_margin"
    elif lo > 0:
        prim = "mixture_gain_without_clean_safeguard"
    elif hi < 0:
        prim = "tuned_shrinkage_better"
    else:
        prim = "max_regret_difference_inconclusive"

    def ni(c):
        return "noninferior" if C[c]["upper95_one_sided"] <= MARGIN else "noninferiority_not_shown"
    sp = C["MAXREGRET_PERSONAL_minus_SHRINK_T"]["ci95"]
    nc = C["MAXREGRET_CLEAN_FIT_minus_MIX_T"]["ci95"]
    s_vals = [f["weights"]["SHRINK_T"]["PERSONAL"] for f in folds.values()]
    preds = {"P1_shrink_factor_between_0.3_and_0.9_all_folds": bool(all(0.3 < s < 0.9 for s in s_vals)),
             "P2_shrink_reduces_max_regret_vs_personal": bool(sp[0] > 0),
             "P3_shrink_worst_condition_coherent": a["worst_condition"]["SHRINK_T"] in ("SHIFT", "SCALE3"),
             "P4_negative_control_not_better": bool(C["MAXREGRET_CLEAN_FIT_minus_MIX_T"]["mean"] >= 0),
             "P5_trim_weight_positive_in_half_of_folds": bool(trim_used * 2 >= len(folds))}
    return {"status": "decided", "label": prim, "label_clean": f"mix_clean_{ni('CLEAN_MIX_T_minus_PERSONAL')}",
            "label_shrink": ("tuned_shrinkage_reduces_max_regret_vs_personal" if sp[0] > 0 else
                             "tuned_shrinkage_gain_not_shown"),
            "label_fixed_clean": f"fixed_shrink_clean_{ni('CLEAN_FIXED_SHRINK_minus_PERSONAL')}",
            "label_negative_control": ("clean_fit_worse" if nc[0] > 0 else "clean_fit_not_shown_worse"),
            "predictions": preds}


def evaluate_e31c(frame: pd.DataFrame, cfg: dict | None = None) -> dict[str, Any]:
    recs, meta = session_records(frame, cfg)
    return evaluate(recs, meta)
