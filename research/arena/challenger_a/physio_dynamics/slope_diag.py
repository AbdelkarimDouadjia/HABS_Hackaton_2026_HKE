"""PHYSIO-DYNAMICS Amendment 2: intercept-free (slope-only) diagnostic. Post hoc, descriptive; aggregates only."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from multiprocessing import get_context

import numpy as np

import run_dynamics as D
from run_dynamics import E, R, sm


class Slope(D.Residual):
    def predict(self, X):
        Z = self._z(X)
        return np.column_stack([m.predict(Z) - m.intercept_ if m is not None else np.zeros(len(Z))
                                for m in self.models])


def select(by_fold, kind):
    folds = sorted(by_fold)
    scores = {}
    for a in D.ALPHAS:
        tot = []
        for i in folds:
            tr = [r for f in folds if f != i for r in by_fold[f]]
            m = Slope(kind, a).fit(D.design(tr, kind), tr)
            tot.append(D.session_mae(by_fold[i], D.design(by_fold[i], kind), m))
        scores[a] = float(np.nanmean(np.concatenate(tot)))
    return min(scores, key=scores.get)


def fold(args):
    f, frame, P, cfg = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outer = sm.folds(frame, 4, "session-outer", cfg["seed"])
        train, test = frame[outer != f], frame[outer == f]
        inner = sm.folds(train, 3, "dyn-inner", cfg["seed"])
        by_fold = {int(i): D.records(E.Population(train[inner != i], cfg), train[inner == i], P)
                   for i in sorted(inner.unique())}
        held = D.records(E.Population(train, cfg), test, P)
        tr = [r for v in by_fold.values() for r in v]
        preds, alphas = {}, {}
        for name, kind in (("D1", "A1"), ("D2", "A2"), ("D2N2", "N2")):
            a = select(by_fold, kind)
            m = Slope(kind, a).fit(D.design(tr, kind), tr)
            preds[name] = [r["theta"] + m.predict(X) for r, X in zip(held, D.design(held, kind))]
            alphas[name] = a
        rows, coord = [], []
        for n, r in enumerate(held):
            Q = r["Q"]
            row = {"group": r["pid"], "M18@5": R.em_mae(Q, r["theta"])}
            for name in preds:
                row[name] = R.em_mae(Q, preds[name][n])
                for m_, v in R.per_mod(Q, preds[name][n]).items():
                    row[f"{name}|{m_}"] = v
            for m_, v in R.per_mod(Q, r["theta"]).items():
                row[f"M18@5|{m_}"] = v
            coord.append(np.nanmean(np.abs(Q - preds["D2"][n]), axis=0))
            rows.append(row)
    return rows, coord, {"fold": int(f), "alpha": alphas}


def main():
    t0 = time.perf_counter()
    frame, P, sha = D.load()
    cfg = E.config()
    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(fold, [(f, frame, P, cfg) for f in range(4)])
    rows = [x for p in parts for x in p[0]]
    g = np.array([r["group"] for r in rows])

    def vs(a, ref="M18@5"):
        b = np.array([r[ref] for r in rows], float)
        return R.boot(b - np.array([r[a] for r in rows], float), b, g)

    doc = {"amendment": "AMENDMENT_2.md",
           "amendment_sha256": hashlib.sha256((D.HERE / "AMENDMENT_2.md").read_bytes()).hexdigest(),
           "code_sha256": hashlib.sha256((D.HERE / "slope_diag.py").read_bytes()).hexdigest(), "cache_sha256": sha,
           "entries": len(rows), "population_mean": {a: float(np.nanmean([r[a] for r in rows]))
                                                     for a in ("M18@5", "D1", "D2", "D2N2")},
           "vs_M18@5": {a: vs(a) for a in ("D1", "D2", "D2N2")}, "D2_vs_D1": vs("D2", "D1"),
           "D2_vs_D2N2": vs("D2", "D2N2"),
           "per_modality": {a: {m: float(np.nanmean([r[f"{a}|{m}"] for r in rows])) for m in R.MODS}
                            for a in ("M18@5", "D1", "D2")},
           "per_coordinate_mae_D2": dict(zip(D.TARGETS, map(float, np.nanmean(np.vstack([c for p in parts for c in p[1]]),
                                                                              axis=0)))),
           "folds": [p[2] for p in parts], "seconds": round(time.perf_counter() - t0, 1)}
    out = D.HERE / "SLOPE_DIAG.json"
    out.write_bytes((json.dumps(D.finite(doc), indent=1, allow_nan=False) + "\n").encode("utf-8"))
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
