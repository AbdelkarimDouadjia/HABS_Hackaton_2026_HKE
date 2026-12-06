"""PHYSIO-DYNAMICS runner (frozen in FREEZE_PHYSIO_DYNAMICS.md). One run; aggregates only.

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B run_dynamics.py
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "omega_predict"))
from physiotrust import engine as E  # noqa: E402
from physiotrust.method import robust_rest_eb as rr, session_models as sm  # noqa: E402

import joint_eb as jeb  # noqa: E402
import run_omega as R  # noqa: E402  (endpoint, bootstrap and M18 helpers, unchanged)

CACHE = Path("F:/HABS_Competition_Sprint_2026/arena-claude-private/physio_dynamics_day1_cache.pkl")
CACHE_SHA256 = "483eafdad017e6ba78004e489b43adf09665c58a0af2afbb2eee7034e55b983a"   # EXTRACT_RECEIPT.json
OUT = HERE / "DYNAMICS_RESULTS.json"
K = 5
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
GATE_A3 = 0.02
MARGIN = 0.01
ATTRIB = 0.005
SEED = 20261206
TARGETS = list(E.TARGETS)
# Amendment 1: pre_eda_late_change is never computable in a 6-s window (availability 0.0), so it is dropped.
PRE_X = [f"pre_{c}" for c in TARGETS if c != "eda_late_change"] + ["pre_heart_rate", "pre_eda_level"]
MODS, MOD_IDX = R.MODS, R.MOD_IDX


# ----------------------------------------------------------------------------------------------- data
def load():
    blob = CACHE.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if sha != CACHE_SHA256:
        raise SystemExit("unexpected cache contents")
    d = pickle.loads(blob)   # team-generated local cache (extract_day1.py); only the pinned bytes are unpickled
    clip, _ = E.strip_eye(d["clip"])
    clip = clip.copy()
    assert clip.groupby("participant_id").day.nunique().max() == 1, "one local session per participant"
    clip["day_source"] = clip["day"]
    clip["day"] = 2   # Freeze §1: day relabel so that M18's day-2 rules apply
    pre = d["pre"].copy()
    pre = pre.set_index(["participant_id", "marker"])
    keys = pd.MultiIndex.from_frame(clip[["participant_id", "marker"]])
    P = pre.reindex(keys)[PRE_X].to_numpy(float)
    P = pd.DataFrame(P, index=clip.index, columns=PRE_X)
    assert np.isfinite(P.to_numpy()).any(axis=1).mean() >= 0.90, "pre-onset join coverage"   # Amendment 1
    clip = clip.reset_index(drop=True)
    P.index = clip.index
    return clip, P, sha


# ----------------------------------------------------------------------------------------------- records
def records(pop, test: pd.DataFrame, P: pd.DataFrame) -> list[dict]:
    residual, _ = pop.residualize(test)
    stim = pd.Series(True, index=test.index)
    out = []
    for support, q in sm.sessions(test, stim, stim, True):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        prior = rr.predict_rest(pop.rest_m, {rc: rr.rest_value_from(q, rc) for rc in E.REST})
        sup = support.sort_values("order")
        S = residual.loc[sup.index].to_numpy(float)
        order = sup.order.to_numpy()
        theta = R.m18_from(S[order <= K], prior, pop.rules)
        ref = rr.apply_eb(support, residual, K, prior, pop.rules)
        assert np.allclose(ref, theta, equal_nan=True), "apply_eb parity"
        sess = test[(test.participant_id == q.participant_id.iloc[0])].sort_values("order")
        by_order = dict(zip(sess.order.to_numpy(), sess.index.to_numpy()))
        prev_idx = {o: by_order[o - 1] for o in sess.order.to_numpy() if o - 1 in by_order}   # Amendment 1: exact lag 1
        sup_pre = P.loc[sup.index[order <= K]].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            centre = np.nanmean(sup_pre, axis=0) if sup_pre.size else np.full(len(PRE_X), np.nan)
        qp = P.loc[q.index].to_numpy(float)
        lag = np.array([P.loc[prev_idx[o]].to_numpy(float) if o in prev_idx else np.full(len(PRE_X), np.nan)
                        for o in q.order.to_numpy()])
        qo = q.order.to_numpy(float) / 54.0
        out.append({"pid": str(q.participant_id.iloc[0]), "prior": prior, "S": S, "order": order,
                    "Q": residual.loc[q.index].to_numpy(float), "rules": pop.rules, "theta": theta,
                    "chrono": np.column_stack([qo, qo ** 2]), "pre": qp - centre, "pre_lag": lag - centre,
                    "pre_avail": np.isfinite(qp).mean(axis=0),
                    "keys": [f"{q.participant_id.iloc[0]}|{v}|{o}" for v, o in zip(q.video, q.order)]})
    return out


def design(recs, kind, rng=None):
    """Feature matrix per record for an arm (rows = queries)."""
    out = []
    for r in recs:
        if kind == "A1":
            X = r["chrono"]
        elif kind in ("A2", "A3"):   # Amendment 1: a missing deviation is 0 ("no deviation") before standardising
            X = np.column_stack([r["chrono"], np.nan_to_num(r["pre"], nan=0.0)])
        elif kind == "N1":
            perm = rng.permutation(r["pre"].shape[0])
            X = np.column_stack([r["chrono"], np.nan_to_num(r["pre"][perm], nan=0.0)])
        elif kind == "N2":
            X = np.column_stack([r["chrono"], np.nan_to_num(r["pre_lag"], nan=0.0)])
        out.append(X)
    return out


class Residual:
    """Per-coordinate model of the M18@5 residual on standardised features."""

    def __init__(self, kind, alpha=None):
        self.kind, self.alpha = kind, alpha

    def fit(self, Xs, recs):
        X = np.vstack(Xs)
        Y = np.vstack([r["Q"] - r["theta"] for r in recs])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mu, self.sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        self.mu, self.sd = np.nan_to_num(self.mu), np.where(np.isfinite(self.sd) & (self.sd > 1e-9), self.sd, 1.0)
        Z = self._z(X)
        self.models = []
        for j in range(Y.shape[1]):
            ok = np.isfinite(Y[:, j])
            if ok.sum() < 30:
                self.models.append(None)
                continue
            lo, hi = np.quantile(Y[ok, j], [.01, .99])
            y = np.clip(Y[ok, j], lo, hi)
            if self.kind == "A3":
                from sklearn.ensemble import HistGradientBoostingRegressor
                m = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=200, learning_rate=0.05,
                                                  l2_regularization=1.0, random_state=SEED)
            else:
                from sklearn.linear_model import Ridge
                m = Ridge(alpha=self.alpha)
            self.models.append(m.fit(Z[ok], y))
        return self

    def _z(self, X):
        Z = (X - self.mu) / self.sd
        return np.clip(np.nan_to_num(Z, nan=0.0), -5, 5)

    def predict(self, X):
        Z = self._z(X)
        return np.column_stack([m.predict(Z) if m is not None else np.zeros(len(Z)) for m in self.models])


def session_mae(recs, Xs, model):
    return np.array([R.em_mae(r["Q"], r["theta"] + model.predict(X)) for r, X in zip(recs, Xs)])


def select_alpha(by_fold, kind, rng_seed):
    """Inner leave-one-inner-fold-out choice of alpha (training records only)."""
    folds = sorted(by_fold)
    scores = {}
    for a in ALPHAS:
        tot = []
        for i in folds:
            tr = [r for f in folds if f != i for r in by_fold[f]]
            te = by_fold[i]
            m = Residual(kind, a).fit(design(tr, kind, np.random.default_rng(rng_seed)), tr)
            tot.append(session_mae(te, design(te, kind, np.random.default_rng(rng_seed + 1)), m))
        scores[a] = float(np.nanmean(np.concatenate(tot)))
    best = min(scores, key=scores.get)
    base = float(np.nanmean(np.concatenate([[R.em_mae(r["Q"], r["theta"]) for r in by_fold[i]] for i in folds])))
    return best, scores, (base - scores[best]) / base


# ----------------------------------------------------------------------------------------------- one outer fold
def outer_fold(args):
    f, frame, P, cfg = args
    from threadpoolctl import threadpool_limits
    t0 = time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outer = sm.folds(frame, 4, "session-outer", cfg["seed"])
        train, test = frame[outer != f], frame[outer == f]
        inner = sm.folds(train, 3, "dyn-inner", cfg["seed"])
        by_fold = {}
        for i in sorted(inner.unique()):
            pop_i = E.Population(train[inner != i], cfg)
            by_fold[int(i)] = records(pop_i, train[inner == i], P)
        pop = E.Population(train, cfg)
        held = records(pop, test, P)
        tr_all = [r for v in by_fold.values() for r in v]
        info, preds = {"fold": int(f)}, {}
        for kind, seed in (("A1", 11), ("A2", 13), ("N1", 17), ("N2", 19)):
            a, scores, gain = select_alpha(by_fold, kind, SEED + seed)
            m = Residual(kind, a).fit(design(tr_all, kind, np.random.default_rng(SEED + seed)), tr_all)
            Xh = design(held, kind, np.random.default_rng(SEED + seed + 100))
            preds[kind] = [r["theta"] + m.predict(X) for r, X in zip(held, Xh)]
            info[kind] = {"alpha": a, "inner_cv_gain_vs_m18": gain}
        info["A3_run"] = bool(info["A2"]["inner_cv_gain_vs_m18"] >= GATE_A3)
        if info["A3_run"]:
            m = Residual("A3").fit(design(tr_all, "A3"), tr_all)
            preds["A3"] = [r["theta"] + m.predict(X) for r, X in zip(held, design(held, "A3"))]
        else:
            preds["A3"] = preds["A2"]
        est_f, est_d = jeb.estimate(tr_all), jeb.estimate(tr_all, diagonal=True)
        info["cov"] = {"lambda_b": est_f["lambda_b"], "lambda_w": est_f["lambda_w"], "n_sessions": est_f["n_sessions"]}
        rows, coord = [], []
        for n, r in enumerate(held):
            Q = r["Q"]
            row = {"group": r["pid"], "fold": int(f), "POP": R.em_mae(Q, r["prior"]),
                   "ORACLE_CONST": R.em_mae(Q, R.oracle_const(Q)), "M18@5": R.em_mae(Q, r["theta"])}
            for k in (1, 3):
                row[f"M18@{k}"] = R.em_mae(Q, R.m18_from(r["S"][r["order"] <= k], r["prior"], r["rules"]))
            for kind in ("A1", "A2", "A3", "N1", "N2"):
                row[kind] = R.em_mae(Q, preds[kind][n])
            S5 = r["S"][r["order"] <= K]
            row["J0@5"] = R.em_mae(Q, jeb.posterior(S5, r["prior"], est_d))
            row["J1@5"] = R.em_mae(Q, jeb.posterior(S5, r["prior"], est_f))
            for name, th in (("M18@5", r["theta"]), ("A2", preds["A2"][n]), ("A1", preds["A1"][n])):
                for m_, v in R.per_mod(Q, th).items():
                    row[f"{name}|{m_}"] = v
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                coord.append({"M18@5": np.nanmean(np.abs(Q - r["theta"]), axis=0),
                              "ORACLE_CONST": np.nanmean(np.abs(Q - R.oracle_const(Q)), axis=0),
                              "A2": np.nanmean(np.abs(Q - preds["A2"][n]), axis=0)})
            rows.append(row)
        keys = [k for r in held for k in r["keys"]]
        avail = np.vstack([np.isfinite(r["pre"]) for r in held]).mean(axis=0)
        info["held_sessions"], info["held_queries"] = len(held), len(keys)
        info["lag1_missing_share_held"] = float(np.mean(np.concatenate(
            [~np.isfinite(r["pre_lag"]).any(axis=1) for r in held])))
        info["train_records"] = len(tr_all)
        info["pre_feature_availability_held"] = dict(zip(PRE_X, map(float, avail)))
        info["seconds"] = round(time.perf_counter() - t0, 1)
    return rows, coord, keys, info


def finite(o):
    """Amendment 1: non-finite numbers become null instead of crashing the single run."""
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def main():
    started = HERE / "RUN_STARTED.json"
    if OUT.exists() or started.exists():
        raise SystemExit("one run only: a run was already started")
    started.write_text(json.dumps({"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                   "run_dynamics_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
                       + "\n", encoding="utf-8")   # Amendment 1: a crashed run stays visible
    t0 = time.perf_counter()
    frame, P, sha = load()
    cfg = E.config()
    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(outer_fold, [(f, frame, P, cfg) for f in range(4)])
    rows = [x for p in parts for x in p[0]]
    coord = [x for p in parts for x in p[1]]
    keys = sorted(k for p in parts for k in p[2])
    infos = [p[3] for p in parts]
    g = np.array([r["group"] for r in rows])

    def vs(arm, ref="M18@5"):
        b = np.array([r[ref] for r in rows], float)
        a = np.array([r[arm] for r in rows], float)
        return R.boot(b - a, b, g)

    arms = ["POP", "M18@1", "M18@3", "M18@5", "ORACLE_CONST", "A1", "A2", "A3", "N1", "N2", "J0@5", "J1@5"]
    pm = {a: float(np.nanmean([r[a] for r in rows])) for a in arms}
    res = {a: vs(a) for a in arms if a != "M18@5"}
    a2, n1, n2 = res["A2"]["rel_gain"], res["N1"]["rel_gain"], res["N2"]["rel_gain"]
    if a2 >= MARGIN and res["A2"]["mean_diff_ci95"][0] > 0:
        label = "dev_gain_meaningful"
    elif res["A2"]["rel_gain_ci95"][1] < MARGIN:
        label = "dev_gain_excluded"
    else:
        label = "inconclusive"
    doc = {
        "freeze": "FREEZE_PHYSIO_DYNAMICS.md",
        "freeze_sha256": hashlib.sha256((HERE / "FREEZE_PHYSIO_DYNAMICS.md").read_bytes()).hexdigest(),
        "code_sha256": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                        for n in ("run_dynamics.py", "extract_day1.py", "population.py")},
        "omega_code_sha256": {n: hashlib.sha256((HERE.parent / "omega_predict" / n).read_bytes()).hexdigest()
                              for n in ("run_omega.py", "joint_eb.py")},
        "engine_sha256": hashlib.sha256((REPO / "physiotrust" / "engine.py").read_bytes()).hexdigest(),
        "method_sha256": {n: hashlib.sha256((REPO / "physiotrust" / "method" / n).read_bytes()).hexdigest()
                          for n in ("session_models.py", "robust_rest_eb.py", "calibration.py", "protocol.json")},
        "amendment_1_sha256": hashlib.sha256((HERE / "AMENDMENT_1.md").read_bytes()).hexdigest(),
        "cache_sha256": sha, "query_key_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest(),
        "rows": len(frame), "participants": int(frame.participant_id.nunique()),
        "entries": len(rows), "entry_participants": int(np.unique(g).size), "queries": len(keys),
        "population_mean": pm, "vs_M18@5": res,
        "A2_vs_A1": vs("A2", "A1"), "POP_vs_M18@1": vs("POP", "M18@1"), "POP_vs_M18@3": vs("POP", "M18@3"),
        "per_modality": {a: {m: float(np.nanmean([r[f"{a}|{m}"] for r in rows])) for m in MODS}
                         for a in ("M18@5", "A1", "A2")},
        "per_coordinate_mae": {a: dict(zip(TARGETS, map(float, np.nanmean(np.vstack([c[a] for c in coord]), axis=0))))
                               for a in ("M18@5", "ORACLE_CONST", "A2")},
        "decision": {"label": label, "shuffle_explains": bool(n1 >= a2 - ATTRIB),
                     "drift_explains": bool(n2 >= a2 - ATTRIB), "reaches_5pct": bool(a2 >= 0.05)},
        "folds": infos, "seconds_total": round(time.perf_counter() - t0, 1),
    }
    OUT.write_bytes((json.dumps(finite(doc), indent=1, allow_nan=False) + "\n").encode("utf-8"))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
    print(json.dumps({"decision": doc["decision"], "A2": res["A2"], "population_mean": pm}, indent=1))


if __name__ == "__main__":
    main()
