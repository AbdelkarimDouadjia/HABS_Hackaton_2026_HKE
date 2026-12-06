"""Median-regression and reference-integrity diagnostic (frozen in FREEZE_MEDIAN_DIAG.md). Exploratory, training side.

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B median_diag.py
Writes MEDIAN_DIAG.json (aggregates only).
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from multiprocessing import get_context

import numpy as np

import run_dynamics as D
from run_dynamics import E, R, rr, sm

ALPHAS = (0.001, 0.01, 0.1)
QCUT = 0.8
SEED = 20261206
LEVEL = ["clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative", "rr_mad", "resp_log_amplitude"]
OUT = D.HERE / "MEDIAN_DIAG.json"


# ----------------------------------------------------------------------------------------------- records
def records(pop, test, P):
    """As run_dynamics.records, plus support quality and the k = 5 support matrix (no outcome is changed)."""
    base = D.records(pop, test, P)
    residual, _ = pop.residualize(test)
    stim = __import__("pandas").Series(True, index=test.index)
    sup_by_pid = {str(q.participant_id.iloc[0]): s for s, q in sm.sessions(test, stim, stim, True)}
    for r in base:
        sup = sup_by_pid[r["pid"]].sort_values("order")
        sup = sup[sup.order <= D.K]
        r["S5"] = residual.loc[sup.index].to_numpy(float)
        r["q5"] = {m: sup[f"q_{m}"].to_numpy(float) for m in R.MODS}
        r["w"] = 1.0 / len(r["Q"])
    return base


def eb_coord(v, prior_j, rule):
    v = np.asarray(v, float)
    return rr._eval_eb_1d(v[np.isfinite(v)], float(prior_j), rule[0], rule[1])


def m18_matrix(S5, r):
    return np.array([eb_coord(S5[:, j], r["prior"][j], r["rules"][j]) for j in range(S5.shape[1])])


def trim1(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return v
    return np.delete(v, int(np.argmax(np.abs(v - np.median(v)))))


# ----------------------------------------------------------------------------------------------- residual models
def wmedian(y, w):
    ok = np.isfinite(y)
    y, w = y[ok], w[ok]
    if y.size == 0:
        return 0.0
    o = np.argsort(y)
    c = np.cumsum(w[o])
    return float(y[o][np.searchsorted(c, 0.5 * c[-1])])


def feats(recs, kind, rng=None):
    out = []
    for r in recs:
        pre = r["pre"]
        if kind == "C1s":
            pre = pre[rng.permutation(pre.shape[0])]
        out.append(r["chrono"] if kind == "C0" else np.column_stack([r["chrono"], pre]))
    return out


class Median:
    """Conditional median per coordinate. Chronology is standardised; pre-onset deviations are scaled, not centred,
    and a missing deviation is 0, so a missing measurement contributes exactly nothing."""

    def fit(self, Xs, recs, j, alpha):
        from sklearn.linear_model import QuantileRegressor
        X = np.vstack(Xs)
        y = np.concatenate([r["Q"][:, j] - r["theta"][j] for r in recs])
        w = np.concatenate([np.full(len(r["Q"]), r["w"]) for r in recs])
        self.mu = np.zeros(X.shape[1])
        self.mu[:2] = np.nanmean(X[:, :2], axis=0)
        sd = np.nanstd(X, axis=0)
        self.sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
        ok = np.isfinite(y)
        self.m = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs").fit(self._z(X[ok]), y[ok],
                                                                                    sample_weight=w[ok])
        return self

    def _z(self, X):
        return np.nan_to_num((X - self.mu) / self.sd, nan=0.0)

    def predict(self, X):
        return self.m.predict(self._z(X))

    def pre_part(self, X):
        return self._z(X)[:, 2:] @ self.m.coef_[2:] if X.shape[1] > 2 else np.zeros(len(X))


def wmae(err, recs):
    """Participant-balanced mean absolute error over rows (err: list of per-record vectors)."""
    num = sum(np.nansum(np.abs(e)) * r["w"] for e, r in zip(err, recs))
    den = sum(np.isfinite(e).sum() * r["w"] for e, r in zip(err, recs))
    return num / den if den else np.inf


def lofo(by_fold, j, kind, alpha, seed):
    """Leave-one-meta-fold-out residual errors for coordinate j."""
    errs, recs = [], []
    folds = sorted(by_fold)
    for h in folds:
        tr = [r for f in folds if f != h for r in by_fold[f]]
        te = by_fold[h]
        if kind == "S1":
            med = wmedian(np.concatenate([r["Q"][:, j] - r["theta"][j] for r in tr]),
                          np.concatenate([np.full(len(r["Q"]), r["w"]) for r in tr]))
            errs += [r["Q"][:, j] - r["theta"][j] - med for r in te]
        elif kind == "Z0":
            errs += [r["Q"][:, j] - r["theta"][j] for r in te]
        else:
            m = Median().fit(feats(tr, kind, np.random.default_rng(seed)), tr, j, alpha)
            errs += [r["Q"][:, j] - r["theta"][j] - m.predict(X)
                     for r, X in zip(te, feats(te, kind, np.random.default_rng(seed + 1)))]
        recs += te
    return wmae(errs, recs)


# ----------------------------------------------------------------------------------------------- one validation fold
def validate(meta_by_fold, val, seed):
    meta = [r for v in meta_by_fold.values() for r in v]
    J = len(D.TARGETS)
    preds = {a: [r["theta"].copy() * np.ones((len(r["Q"]), 1)) for r in val] for a in ("Z0", "S1", "C0", "C1", "C1s", "SEL")}
    choice, missing_check = [], []
    for j in range(J):
        med = wmedian(np.concatenate([r["Q"][:, j] - r["theta"][j] for r in meta]),
                      np.concatenate([np.full(len(r["Q"]), r["w"]) for r in meta]))
        for p in preds["S1"]:
            p[:, j] += med
        options = {"Z0": lofo(meta_by_fold, j, "Z0", None, seed), "S1": lofo(meta_by_fold, j, "S1", None, seed)}
        fitted = {}
        for kind in ("C0", "C1", "C1s"):
            sc = {a: lofo(meta_by_fold, j, kind, a, seed) for a in ALPHAS}
            a = min(sc, key=sc.get)
            m = Median().fit(feats(meta, kind, np.random.default_rng(seed)), meta, j, a)
            fitted[kind] = m
            for p, X in zip(preds[kind], feats(val, kind, np.random.default_rng(seed + 1))):
                p[:, j] += m.predict(X)
            if kind == "C1":
                options |= {f"C1@{x}": sc[x] for x in ALPHAS}
        best = min(options, key=options.get)
        choice.append(best)
        msel = Median().fit(feats(meta, "C1"), meta, j, float(best[3:])) if best.startswith("C1@") else None
        for p, ps1, r in zip(preds["SEL"], preds["S1"], val):
            if best == "S1":
                p[:, j] = ps1[:, j]
            elif msel is not None:
                p[:, j] = r["theta"][j] + msel.predict(np.column_stack([r["chrono"], r["pre"]]))
        # missing-feature fallback check: rows with every pre-onset deviation missing get a pre-part of exactly 0
        for r, X in zip(val, feats(val, "C1")):
            miss = ~np.isfinite(r["pre"]).any(axis=1)
            if miss.any():
                missing_check.append(float(np.abs(fitted["C1"].pre_part(X[miss])).max()))
    return preds, choice, (max(missing_check) if missing_check else 0.0)


def integrity(r, rng):
    S5 = r["S5"]
    out = {"M18": m18_matrix(S5, r)}
    assert np.allclose(out["M18"], r["theta"], equal_nan=True), "M18 parity (finite-filtered EB)"
    out["TRIM1"] = np.array([eb_coord(trim1(S5[:, j]), r["prior"][j], r["rules"][j]) for j in range(S5.shape[1])])
    G, altered = S5.copy(), 0
    for m in R.MODS:
        bad = (r["q5"][m] > 0) & (r["q5"][m] < QCUT)
        rows = np.flatnonzero(bad & np.isfinite(S5[:, R.MOD_IDX[m]]).any(axis=1))
        G[np.ix_(rows, R.MOD_IDX[m])] = np.nan
        altered += len(rows)
    out["QGATE"] = m18_matrix(G, r)
    Rn = S5.copy()
    cells = [(i, m) for i in range(S5.shape[0]) for m in R.MODS if np.isfinite(S5[i, R.MOD_IDX[m]]).any()]
    for k in rng.choice(len(cells), size=min(altered, len(cells)), replace=False) if altered else []:
        i, m = cells[k]
        Rn[i, R.MOD_IDX[m]] = np.nan
    out["QRAND"] = m18_matrix(Rn, r)
    return out, altered, len(cells)


# ----------------------------------------------------------------------------------------------- one outer training set
def outer(args):
    f, frame, P, cfg = args
    from threadpoolctl import threadpool_limits
    t0 = time.perf_counter()
    rows, coord, choices, miss, alt, tot = [], [], [], [], 0, 0
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = sm.folds(frame, 4, "session-outer", cfg["seed"])
        T = frame[o != f]
        inner = sm.folds(T, 4, "mdiag-inner", cfg["seed"])
        ids = sorted(inner.unique())
        rng = np.random.default_rng(SEED + 31 * int(f))
        for i in ids:
            val = records(E.Population(T[inner != i], cfg), T[inner == i], P)
            meta = {int(j): records(E.Population(T[(inner != i) & (inner != j)], cfg), T[inner == j], P)
                    for j in ids if j != i}
            preds, choice, mc = validate(meta, val, SEED + 7 * int(f) + int(i))
            choices.append(choice)
            miss.append(mc)
            for n, r in enumerate(val):
                Q = r["Q"]
                row = {"group": r["pid"], "outer": int(f)}
                for a, p in preds.items():
                    row[a] = R.em_mae(Q, p[n])
                ig, a_, t_ = integrity(r, rng)
                alt += a_
                tot += t_
                for a, th in ig.items():
                    row["INT_" + a] = R.em_mae(Q, th)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    coord.append({a: np.nanmean(np.abs(Q - preds[a][n]), axis=0) for a in ("Z0", "S1", "C0", "C1", "SEL")})
                rows.append(row)
    return rows, coord, choices, miss, alt, tot, round(time.perf_counter() - t0, 1)


def main():
    if OUT.exists():
        raise SystemExit("one run only")
    t0 = time.perf_counter()
    frame, P, sha = D.load()
    cfg = E.config()
    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(outer, [(f, frame, P, cfg) for f in range(4)])
    rows = [x for p in parts for x in p[0]]
    coord = [x for p in parts for x in p[1]]
    choices = [c for p in parts for c in p[2]]
    g = np.array([r["group"] for r in rows])

    def vs(a, ref):
        b = np.array([r[ref] for r in rows], float)
        return R.boot(b - np.array([r[a] for r in rows], float), b, g)

    arms = ("Z0", "S1", "C0", "C1", "C1s", "SEL")
    res = {a: vs(a, "Z0") for a in arms if a != "Z0"}
    pts = lambda a, b: (np.nanmean([r[b] for r in rows]) - np.nanmean([r[a] for r in rows])) / np.nanmean([r["Z0"] for r in rows])  # noqa: E731
    c1_c0, c1_c1s = pts("C1", "C0"), pts("C1", "C1s")
    good = lambda a: res[a]["rel_gain"] >= 0.01 and res[a]["mean_diff_ci95"][0] > 0  # noqa: E731
    if good("C1") and c1_c0 >= 0.005 and c1_c1s >= 0.005:
        label = "estimator_explains_failure"
    elif (good("S1") or good("C0")) and c1_c0 < 0.005:
        label = "static_correction_only"
    else:
        label = "closed"
    alt, tot = sum(p[4] for p in parts), sum(p[5] for p in parts)
    ints = {a: vs("INT_" + a, "INT_M18") for a in ("TRIM1", "QGATE", "QRAND")}
    qg_vs_rand = vs("INT_QGATE", "INT_QRAND")
    if tot and alt / tot < 0.02:
        ilabel = "insufficient_natural_integrity_variation"
    elif qg_vs_rand["rel_gain"] > 0 and ints["QGATE"]["rel_gain"] > -0.005:
        ilabel = "integrity_gate_beats_random_and_protects_clean"
    else:
        ilabel = "integrity_gate_not_supported"
    sel_counts = {}
    for c in choices:
        for t, x in zip(D.TARGETS, c):
            k = "C1" if x.startswith("C1") else x
            sel_counts.setdefault(t, {}).setdefault(k, 0)
            sel_counts[t][k] += 1
    doc = {"freeze": "FREEZE_MEDIAN_DIAG.md",
           "freeze_sha256": hashlib.sha256((D.HERE / "FREEZE_MEDIAN_DIAG.md").read_bytes()).hexdigest(),
           "code_sha256": hashlib.sha256((D.HERE / "median_diag.py").read_bytes()).hexdigest(),
           "cache_sha256": sha, "data_role": "exploratory, training side only (inner validation of outer training sets)",
           "entries": len(rows), "participants": int(np.unique(g).size),
           "population_mean": {a: float(np.nanmean([r[a] for r in rows])) for a in arms},
           "vs_Z0": res, "C1_minus_C0_points": float(c1_c0), "C1_minus_C1s_points": float(c1_c1s),
           "decision": label, "SEL_choices_per_coordinate": sel_counts,
           "per_coordinate_mae": {a: dict(zip(D.TARGETS, map(float, np.nanmean(np.vstack([c[a] for c in coord]), axis=0))))
                                  for a in ("Z0", "S1", "C0", "C1", "SEL")},
           "level_coordinates": LEVEL,
           "missing_fallback_max_abs_pre_part": float(max(m for p in parts for m in p[3])),
           "integrity": {"population_mean": {a: float(np.nanmean([r["INT_" + a] for r in rows]))
                                             for a in ("M18", "TRIM1", "QGATE", "QRAND")},
                         "vs_M18": ints, "QGATE_vs_QRAND": qg_vs_rand, "support_entries_altered": int(alt),
                         "support_entries_total": int(tot), "decision": ilabel},
           "outer_seconds": [p[6] for p in parts], "seconds_total": round(time.perf_counter() - t0, 1)}
    OUT.write_bytes((json.dumps(D.finite(doc), indent=1, allow_nan=False) + "\n").encode("utf-8"))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
