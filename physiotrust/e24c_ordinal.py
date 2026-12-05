"""E24C: response-scale-invariant individual stimulus ordering (FREEZE_E24C.md).

Target per participant i, session s, query pair (a, b) with pos_a < pos_b, different themes:
    Q = 1[R_a > R_b]   (ties |R_a - R_b| <= TIE_TOL are counted and excluded identically for every arm)
Q is invariant to any strictly increasing map of the participant's ratings within the session.

Information boundary ("pair time"): every feature of pair (a, b) uses only rows with pos < c = pos_a of the same
session (plus training-participant stimulus norms). Neither target rating can enter any feature; for the
physiology arms (Part M) the clip physiology of a and b is additionally available (retrospective-conditional).

Pure functions over a trial frame with columns: pid, day, video, theme, pos, fold, r (+ physiology columns).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

QUERY_FROM = 10
POS_UNIT = 10.0
KAPPA_TASTE = 1.0     # shrinkage pseudo-count of theme deviations toward the personal mean
LAMBDA_SCALE = 5.0    # shrinkage of the personal slope toward 1
LAMBDA_TREND = 1.0    # shrinkage of the personal trend toward 0 (t in units of POS_UNIT positions)
L2 = 1e-6             # numerical ridge in the logistic fits (not tuned)
TIE_TOL = 1e-9
MARGIN = 0.01         # practical margin on ordering accuracy
CTRL_TOL = 0.005      # donor control passes if mean(acc_ctrl - acc_REF) <= CTRL_TOL
N_BOOT = 1000
SEED_BOOT = 20261208
N_CTRL = 100
SEED_CTRL = 20261209
INNER_FOLDS = 5

BASE_ARMS: dict[str, list[str]] = {
    "B0": ["x_norm"],
    "B1": ["x_norm", "x_pos"],
    "B2": ["x_norm", "x_pos", "x_scale"],
    "REF": ["x_norm", "x_pos", "x_scale", "x_trend"],
    "LAG": ["x_norm", "x_pos", "x_scale", "x_trend", "x_lag"],
    "T": ["x_norm", "x_pos", "x_scale", "x_trend", "x_taste"],
}
PHYS_ARMS: dict[str, list[str]] = {
    "PH0": ["x_norm", "x_pos", "x_scale", "x_trend", "x_phys"],
    "PH1": ["x_norm", "x_pos", "x_scale", "x_trend", "x_taste", "x_phys"],
    "PH1S": ["x_norm", "x_pos", "x_scale", "x_trend", "x_taste", "x_physlag"],
}


class InsufficientData(ValueError):
    """Empty pair design (reported as a status, never silently scored)."""


# ------------------------------------------------------------------------------------------------- norms
def fold_norms(f: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training-participant stimulus means. Held rows: mean over all training participants. Training rows:
    leave-own-participant-out mean (no target self-inclusion; same estimator family as held rows)."""
    tr, te = f[f.fold != fold].copy(), f[f.fold == fold].copy()
    s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
    g = float(tr.r.mean())
    te["norm"] = te.video.map(s / n).fillna(g).to_numpy(float)
    sv, nv = tr.video.map(s).to_numpy(float), tr.video.map(n).to_numpy(float)
    rr = tr.r.to_numpy(float)
    tr["norm"] = np.where(nv > 1, (sv - rr) / np.maximum(nv - 1, 1), g)
    for d in (tr, te):
        d["dev"] = d.r - d.norm
    return tr, te


# ------------------------------------------------------------------------------------------------- sessions
class Sessions:
    """Per-session cumulative statistics at every cutoff c (rows with pos < c), stacked with offsets so that
    the value for (session k, cutoff c) is at row off[k] + c of every cumulative array."""

    def __init__(self, d: pd.DataFrame, theme_ix: dict[str, int], phys_score: dict[str, np.ndarray] | None = None):
        d = d.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        self.d = d
        nT = len(theme_ix)
        keys = list(d.groupby(["pid", "day"], sort=False).indices.items())
        self.key = [k for k, _ in keys]
        self.idx = [np.asarray(ix) for _, ix in keys]
        self.sid_of = {k: s for s, k in enumerate(self.key)}
        lens = np.array([len(ix) for ix in self.idx])
        self.n = lens
        self.off = np.r_[0, np.cumsum(lens + 1)[:-1]]
        tot = int((lens + 1).sum())
        self.cS = np.zeros((tot, nT)); self.cN = np.zeros((tot, nT))
        self.cSL = np.zeros((tot, nT)); self.cNL = np.zeros((tot, nT))
        self.sc = {k: np.zeros(tot) for k in ("D", "X", "Y", "XX", "XY", "T", "TT", "TD")}
        th = d.theme.map(theme_ix).to_numpy()
        self.th = th
        dev, nrm, r = d.dev.to_numpy(float), d.norm.to_numpy(float), d.r.to_numpy(float)
        pos = d.pos.to_numpy()
        t = pos / POS_UNIT
        lag = np.full(len(d), np.nan)
        for s, ix in enumerate(self.idx):
            assert np.array_equal(pos[ix], np.arange(len(ix))), "session positions must be 0..n-1"
            # nearest earlier row with a different theme (time-matched non-theme information)
            hist: list[tuple[int, float]] = []
            for k in ix:
                for th_k, dv_k in reversed(hist):
                    if th_k != th[k]:
                        lag[k] = dv_k
                        break
                hist.append((th[k], dev[k]))
            o = self.off[s]
            m = len(ix)
            onehot = np.zeros((m, nT)); onehot[np.arange(m), th[ix]] = 1.0
            self.cN[o + 1:o + m + 1] = np.cumsum(onehot, 0)
            self.cS[o + 1:o + m + 1] = np.cumsum(onehot * dev[ix, None], 0)
            lv = np.isfinite(lag[ix])
            self.cNL[o + 1:o + m + 1] = np.cumsum(onehot * lv[:, None], 0)
            self.cSL[o + 1:o + m + 1] = np.cumsum(onehot * np.where(lv, lag[ix], 0.0)[:, None], 0)
            for nm, v in (("D", dev[ix]), ("X", nrm[ix]), ("Y", r[ix]), ("XX", nrm[ix] ** 2), ("XY", nrm[ix] * r[ix]),
                          ("T", t[ix]), ("TT", t[ix] ** 2), ("TD", t[ix] * dev[ix])):
                self.sc[nm][o + 1:o + m + 1] = np.cumsum(v)
        self.lag = lag
        self.phys = phys_score or {}

    def at(self, sid: np.ndarray, c: np.ndarray) -> np.ndarray:
        return self.off[sid] + np.minimum(c, self.n[sid])


def _personal(S: Sessions, g: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    sc = {k: v[g] for k, v in S.sc.items()}
    cc = np.maximum(c, 1).astype(float)
    sxx = sc["XX"] - sc["X"] ** 2 / cc
    sxy = sc["XY"] - sc["X"] * sc["Y"] / cc
    stt = sc["TT"] - sc["T"] ** 2 / cc
    std = sc["TD"] - sc["T"] * sc["D"] / cc
    return {"mbar": sc["D"] / cc, "slope": (sxy + LAMBDA_SCALE) / (sxx + LAMBDA_SCALE),
            "trend": std / (stt + LAMBDA_TREND)}


def _shrunk(Ssum: np.ndarray, N: np.ndarray, mbar: np.ndarray) -> np.ndarray:
    return (Ssum - N * mbar) / (N + KAPPA_TASTE)


def pairs(S: Sessions) -> pd.DataFrame:
    """All within-session query pairs (pos >= QUERY_FROM), different themes, oriented earlier -> later."""
    d = S.d
    pos, r, nrm, th = d.pos.to_numpy(), d.r.to_numpy(float), d.norm.to_numpy(float), S.th
    A, B, SID = [], [], []
    for s, ix in enumerate(S.idx):
        q = ix[pos[ix] >= QUERY_FROM]
        if len(q) < 2:
            continue
        a, b = np.triu_indices(len(q), 1)
        ia, ib = q[a], q[b]
        keep = th[ia] != th[ib]
        A.append(ia[keep]); B.append(ib[keep]); SID.append(np.full(int(keep.sum()), s))
    if not A:
        raise InsufficientData("no within-session different-theme query pairs")
    ia, ib, sid = np.concatenate(A), np.concatenate(B), np.concatenate(SID)
    c = pos[ia]
    g = S.at(sid, c)
    p = _personal(S, g, c)
    ta, tb = th[ia], th[ib]
    taste = _shrunk(S.cS[g, ta], S.cN[g, ta], p["mbar"]) - _shrunk(S.cS[g, tb], S.cN[g, tb], p["mbar"])
    lagd = _shrunk(S.cSL[g, ta], S.cNL[g, ta], p["mbar"]) - _shrunk(S.cSL[g, tb], S.cNL[g, tb], p["mbar"])
    xn = nrm[ia] - nrm[ib]
    xp = (pos[ia] - pos[ib]) / POS_UNIT
    out = pd.DataFrame({
        "ia": ia, "ib": ib, "sid": sid, "c": c, "pid": d.pid.to_numpy()[ia], "day": d.day.to_numpy()[ia],
        "fold": d.fold.to_numpy()[ia], "va": d.video.to_numpy()[ia], "vb": d.video.to_numpy()[ib],
        "tha": ta, "thb": tb, "dr": r[ia] - r[ib],
        "x_norm": xn, "x_pos": xp, "x_scale": (p["slope"] - 1.0) * xn, "x_trend": p["trend"] * xp,
        "x_taste": taste, "x_lag": lagd,
        "n_taste_a": S.cN[g, ta], "n_taste_b": S.cN[g, tb],
    })
    for nm, sc in S.phys.items():
        out[nm] = sc[ia] - sc[ib]
    return out


# ------------------------------------------------------------------------------------------------- logistic
def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray, iters: int = 50) -> np.ndarray:
    """Weighted logistic regression without intercept (antisymmetric pair model), Newton-Raphson."""
    w = w / w.sum()
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        gr = X.T @ (w * (y - p)) - L2 * beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + L2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, gr)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))


def participant_weights(pid: np.ndarray) -> np.ndarray:
    """Equal weight per participant; equal per pair within participant."""
    _, inv, cnt = np.unique(pid, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    return w / w.sum()


# ------------------------------------------------------------------------------------------------- physiology
def _phys_matrix(d: pd.DataFrame, phys: list[str], lagged: bool) -> np.ndarray:
    """Support-centred clip physiology (support = pos < QUERY_FROM of the same session). lagged=True uses the
    previous clip's physiology (pos - 1; non-wrapping, causal), centred on the same support mean."""
    key = [d.pid, d.day]
    sup = d.pos < QUERY_FROM
    cols = []
    for c in phys:
        x = d[c].astype(float)
        mu = x.where(sup).groupby(key).transform("mean")
        if lagged:
            x = x.groupby(key).shift(1)
        cols.append((x - mu).to_numpy(float))
    return np.column_stack(cols) if cols else np.zeros((len(d), 0))


def _ridge_scores(Xtr: np.ndarray, ytr: np.ndarray, vtr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    from . import e20_temporal as E20T
    Xtr, Xte = Xtr.copy(), Xte.copy()
    alln = np.all(~np.isfinite(Xtr), axis=0)
    Xtr[:, alln], Xte[:, alln] = 0.0, 0.0
    return E20T._fit_ridge_predict(Xtr, ytr, vtr, Xte)


def phys_scores(tr: pd.DataFrame, te: pd.DataFrame, phys: list[str], lagged: bool,
                seed: int = 20261210) -> tuple[np.ndarray, np.ndarray]:
    """Per-row physiology score g = ridge(support-centred physiology -> doubly centred deviation), fitted on
    training query rows. Training-row scores are cross-fitted over INNER_FOLDS participant folds (stacking
    without in-sample optimism); held rows use the model fitted on all training query rows."""
    Ztr, Zte = _phys_matrix(tr, phys, lagged), _phys_matrix(te, phys, lagged)
    ydc = (tr.dev - tr.groupby(["pid", "day"]).dev.transform("mean")).to_numpy(float)
    qtr = (tr.pos >= QUERY_FROM).to_numpy()
    vid = tr.video.to_numpy()
    g_te = _ridge_scores(Ztr[qtr], ydc[qtr], vid[qtr], Zte)
    pids = np.array(sorted(tr.pid.unique()))
    rng = np.random.default_rng(seed)
    inner = dict(zip(pids, rng.permutation(len(pids)) % INNER_FOLDS))
    ifold = tr.pid.map(inner).to_numpy()
    g_tr = np.zeros(len(tr))
    for k in range(INNER_FOLDS):
        fit = qtr & (ifold != k)
        out = ifold == k
        g_tr[out] = _ridge_scores(Ztr[fit], ydc[fit], vid[fit], Ztr[out])
    return g_tr, g_te


# ------------------------------------------------------------------------------------------------- pipeline
def build(f: pd.DataFrame, phys: list[str] | None = None) -> dict[str, Any]:
    """Cross-fitted pair predictions for every arm. Returns held pairs (all folds) with p_<arm> columns,
    plus fitted coefficients and the per-fold session objects needed by the donor control."""
    theme_ix = {t: i for i, t in enumerate(sorted(f.theme.astype(str).unique()))}
    f = f.assign(theme=f.theme.astype(str))
    arms = dict(BASE_ARMS)
    if phys:
        arms.update(PHYS_ARMS)
    held, coefs, ctx = [], {}, {}
    for fold in sorted(f.fold.unique()):
        tr, te = fold_norms(f, fold)
        tr = tr.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        te = te.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        ps_tr, ps_te = {}, {}
        if phys:
            for nm, lagged in (("x_phys", False), ("x_physlag", True)):
                ps_tr[nm], ps_te[nm] = phys_scores(tr, te, phys, lagged)
        Str, Ste = Sessions(tr, theme_ix, ps_tr), Sessions(te, theme_ix, ps_te)
        try:
            ptr, pte = pairs(Str), pairs(Ste)
        except InsufficientData:
            continue
        ptr = ptr[np.abs(ptr.dr) > TIE_TOL]
        ytr = (ptr.dr > 0).to_numpy(float)
        wtr = participant_weights(ptr.pid.to_numpy())
        coefs[int(fold)] = {}
        for arm, cols in arms.items():
            beta = fit_logistic(ptr[cols].to_numpy(float), ytr, wtr)
            coefs[int(fold)][arm] = dict(zip(cols, beta.tolist()))
            pte["p_" + arm] = predict(pte[cols].to_numpy(float), beta)
        held.append(pte)
        ctx[int(fold)] = Ste
    if not held:
        raise InsufficientData("no fold produced held pairs")
    return {"pairs": pd.concat(held, ignore_index=True), "coefs": coefs, "sessions": ctx, "arms": arms,
            "theme_ix": theme_ix}


def _scores(P: pd.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    p = P["p_" + arm].to_numpy(float)
    y = (P.dr > 0).to_numpy(float)
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    nll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    acc = np.where(np.abs(p - 0.5) < 1e-12, 0.5, ((p > 0.5) == (y > 0.5)).astype(float))
    return acc, nll


class Design:
    """Untied held pairs, participant-equal weights, crossed participant x video bootstrap indices."""

    def __init__(self, P: pd.DataFrame):
        self.n_all = int(len(P))
        tie = np.abs(P.dr.to_numpy(float)) <= TIE_TOL
        self.n_ties = int(tie.sum())
        self.P = P[~tie].reset_index(drop=True)
        P = self.P
        pid_ix = {p: i for i, p in enumerate(sorted(P.pid.unique()))}
        vids = sorted(set(P.va) | set(P.vb))
        vid_ix = {v: i for i, v in enumerate(vids)}
        self.pi = P.pid.map(pid_ix).to_numpy()
        self.va = P.va.map(vid_ix).to_numpy()
        self.vb = P.vb.map(vid_ix).to_numpy()
        self.nP, self.nV = len(pid_ix), len(vid_ix)
        self.w0 = participant_weights(P.pid.to_numpy())
        self.n_themes = int(len(set(P.tha) | set(P.thb)))

    def summary(self) -> dict:
        return {"pairs_total": self.n_all, "rating_ties_excluded": self.n_ties, "untied_pairs": int(len(self.P)),
                "n_participants": self.nP, "n_videos": self.nV, "n_themes": self.n_themes,
                "n_sessions": int(self.P.groupby(["pid", "day"]).ngroups),
                "pairs_with_taste_a": float((self.P.n_taste_a > 0).mean()),
                "pairs_with_taste_b": float((self.P.n_taste_b > 0).mean())}


def crossed(dz: Design, diffs: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = SEED_BOOT) -> dict:
    """Weighted mean of each per-pair difference with a crossed participant x video bootstrap CI
    (conditional on the fitted predictions)."""
    means = {k: float(np.sum(dz.w0 * v)) for k, v in diffs.items()}
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    for _ in range(n_boot):
        wp = np.bincount(rng.integers(0, dz.nP, dz.nP), minlength=dz.nP).astype(float)
        wv = np.bincount(rng.integers(0, dz.nV, dz.nV), minlength=dz.nV).astype(float)
        wb = dz.w0 * wp[dz.pi] * wv[dz.va] * wv[dz.vb]
        sb = wb.sum()
        if sb > 0:
            for k, v in diffs.items():
                boots[k].append(float(np.sum(wb * v) / sb))
    return {k: {"mean": means[k], "ci95": [float(np.quantile(boots[k], .025)), float(np.quantile(boots[k], .975))]
                if len(boots[k]) > 1 else [None, None], "valid_draws": len(boots[k])} for k in diffs}


def calibration(p: np.ndarray, y: np.ndarray, w: np.ndarray, bins: int = 10) -> float:
    b = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            e += w[m].sum() * abs(np.average(p[m], weights=w[m]) - np.average(y[m], weights=w[m]))
    return float(e / w.sum())


# ------------------------------------------------------------------------------------------------- donor control
def donor_control(B: dict[str, Any], dz: Design, n_draws: int = N_CTRL, seed: int = SEED_CTRL) -> dict:
    """History-matched wrong-person TASTE: the recipient's theme profile is replaced by a donor's profile at the
    SAME cutoff c (donor rows with pos < c of the donor's same-day session), donor ratings of the pair's two
    videos excluded. Donor = random non-self cyclic derangement within fold x day groups. T's fitted
    coefficients are applied unchanged; neither recipient target rating can enter (they are at pos >= c of
    the recipient's own session, and donor rows are a different participant's)."""
    P = dz.P
    rng = np.random.default_rng(seed)
    acc_ref, _ = _scores(P, "REF")
    y = (P.dr > 0).to_numpy(float)
    folds = P.fold.to_numpy()
    prep = {}
    for fold, S in B["sessions"].items():
        m = folds == fold
        if not m.any():
            continue
        sub = P[m]
        vids = sorted(set(S.d.video) | set(sub.va) | set(sub.vb))
        vix = {v: i for i, v in enumerate(vids)}
        rsid = np.array([S.sid_of[(p, d)] for p, d in zip(sub.pid, sub.day)])
        # (session, video) -> (pos, dev) lookup via sorted integer keys
        nv = len(vids)
        sid_row = np.empty(len(S.d), dtype=np.int64)
        for s_, ix in enumerate(S.idx):
            sid_row[ix] = s_
        keys = sid_row * nv + S.d.video.map(vix).to_numpy()
        o = np.argsort(keys)
        groups = defaultdict(list)
        for s_, (pid, day) in enumerate(S.key):
            groups[day].append(s_)
        groups = {d: sorted(ss, key=lambda s_: S.key[s_][0]) for d, ss in groups.items()}
        prep[fold] = dict(m=m, rsid=rsid, c=sub.c.to_numpy(), tha=sub.tha.to_numpy(), thb=sub.thb.to_numpy(),
                          va=sub.va.map(vix).to_numpy(), vb=sub.vb.map(vix).to_numpy(), nv=nv,
                          keys=keys[o], kpos=S.d.pos.to_numpy()[o], kdev=S.d.dev.to_numpy(float)[o], groups=groups)
    res, no_donor = [], 0
    for _ in range(n_draws):
        acc_c = np.zeros(len(P))
        for fold, S in B["sessions"].items():
            if fold not in prep:
                continue
            q = prep[fold]
            donor = np.full(len(S.key), -1)
            for ss in q["groups"].values():
                if len(ss) < 2:
                    continue
                perm = rng.permutation(len(ss))
                for k in range(len(ss)):
                    donor[ss[perm[k]]] = ss[perm[(k + 1) % len(ss)]]
            dsid = donor[q["rsid"]]
            ok = dsid >= 0
            no_donor += int((~ok).sum())
            dd = np.where(ok, dsid, 0)
            c = q["c"]
            cut = np.minimum(c, S.n[dd])
            g = S.at(dd, cut)
            pers = _personal(S, g, cut)
            Sa, Na = S.cS[g, q["tha"]].copy(), S.cN[g, q["tha"]].copy()
            Sb, Nb = S.cS[g, q["thb"]].copy(), S.cN[g, q["thb"]].copy()
            Dsum = pers["mbar"] * np.maximum(cut, 1)
            ncut = cut.astype(float)
            for vv, SS, NN in ((q["va"], Sa, Na), (q["vb"], Sb, Nb)):
                key = dd.astype(np.int64) * q["nv"] + vv
                j = np.searchsorted(q["keys"], key)
                j = np.minimum(j, len(q["keys"]) - 1)
                hit = ok & (q["keys"][j] == key) & (q["kpos"][j] < cut)
                dv = np.where(hit, q["kdev"][j], 0.0)
                SS -= dv; NN -= hit; Dsum -= dv; ncut -= hit
            mbar = Dsum / np.maximum(ncut, 1)
            xt = np.where(ok, _shrunk(Sa, Na, mbar) - _shrunk(Sb, Nb, mbar), 0.0)
            m = q["m"]
            beta = B["coefs"][fold]["T"]
            X = P.loc[m, list(beta)].to_numpy(float).copy()
            X[:, list(beta).index("x_taste")] = xt
            p = predict(X, np.array(list(beta.values())))
            acc_c[m] = np.where(np.abs(p - 0.5) < 1e-12, 0.5, ((p > 0.5) == (y[m] > 0.5)).astype(float))
        res.append(float(np.sum(dz.w0 * (acc_c - acc_ref))))
    v = np.asarray(res)
    return {"draws": n_draws, "seed": seed, "mean_acc_minus_REF": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "q025": float(np.quantile(v, .025)), "q975": float(np.quantile(v, .975)),
            "pairs_without_donor_per_draw": no_donor / max(n_draws, 1), "passes": bool(v.mean() <= CTRL_TOL)}


# ------------------------------------------------------------------------------------------------- evaluation
CONTRASTS_L = {"T_vs_REF": ("T", "REF"), "T_vs_LAG": ("T", "LAG"), "B2_vs_B1": ("B2", "B1"),
               "REF_vs_B1": ("REF", "B1"), "B1_vs_B0": ("B1", "B0"), "T_vs_B0": ("T", "B0"),
               "LAG_vs_REF": ("LAG", "REF")}
CONTRASTS_M = {"PH1_vs_T": ("PH1", "T"), "PH1_vs_PH1S": ("PH1", "PH1S"), "PH0_vs_REF": ("PH0", "REF")}


def evaluate(f: pd.DataFrame, phys: list[str] | None = None, *, n_boot: int = N_BOOT, n_ctrl: int = N_CTRL,
             with_control: bool = True) -> dict[str, Any]:
    try:
        B = build(f, phys)
        dz = Design(B["pairs"])
    except InsufficientData as e:
        return {"status": "insufficient_pairs", "reason": str(e)}
    if len(dz.P) == 0:
        return {"status": "insufficient_pairs", "reason": "all pairs tied"}
    P = dz.P
    y = (P.dr > 0).to_numpy(float)
    arms = list(B["arms"])
    sc = {a: _scores(P, a) for a in arms}
    per_arm = {}
    for a in arms:
        acc, nll = sc[a]
        p = P["p_" + a].to_numpy(float)
        conf = np.abs(p - 0.5) >= 0.1
        per_arm[a] = {"accuracy": float(np.sum(dz.w0 * acc)), "log_loss": float(np.sum(dz.w0 * nll)),
                      "ece10": calibration(p, y, dz.w0),
                      "confident_coverage": float(np.sum(dz.w0 * conf)),
                      "confident_accuracy": float(np.sum(dz.w0 * conf * acc) / max(np.sum(dz.w0 * conf), 1e-12)),
                      "tie_inclusive_accuracy": float(np.sum(dz.w0 * acc) * len(P) / dz.n_all)}
    contrasts = dict(CONTRASTS_L)
    if phys:
        contrasts.update(CONTRASTS_M)
    diffs = {}
    for k, (a, b) in contrasts.items():
        diffs[k + ":acc"] = sc[a][0] - sc[b][0]
        diffs[k + ":ll_reduction"] = sc[b][1] - sc[a][1]
    out = {"status": "computed", "design": dz.summary(), "arms": per_arm, "contrasts": crossed(dz, diffs, n_boot),
           "coefficients": B["coefs"]}
    if with_control:
        out["donor_control"] = donor_control(B, dz, n_ctrl)
    return out


def _c(res: dict, name: str) -> tuple[dict, dict]:
    return res["contrasts"][name + ":acc"], res["contrasts"][name + ":ll_reduction"]


def decide_l(res: dict[str, Any]) -> dict[str, Any]:
    if res.get("status") != "computed":
        return {"status": "not_computed", "label": res.get("status")}
    acc, ll = _c(res, "T_vs_REF")
    lag_acc, _ = _c(res, "T_vs_LAG")
    ctrl = res.get("donor_control", {})
    if acc["ci95"][1] is not None and acc["ci95"][1] < MARGIN:
        label = "individual_ordering_meaningful_gain_excluded"
    elif ll["ci95"][0] > 0 and acc["mean"] >= MARGIN and lag_acc["ci95"][0] > 0:
        label = "individual_ordering_supported" if ctrl.get("passes") else "control_failed"
    else:
        label = "inconclusive"
    return {"status": "decided", "label": label, "nonzero_below_margin": bool(
                label.endswith("excluded") and acc["ci95"][0] > 0 and ll["ci95"][0] > 0),
            "T_vs_REF_acc": acc, "T_vs_REF_ll_reduction": ll,
            "T_vs_LAG_acc": lag_acc, "donor_control_passes": ctrl.get("passes")}


def decide_m(res: dict[str, Any]) -> dict[str, Any]:
    if res.get("status") != "computed":
        return {"status": "not_computed", "label": res.get("status")}
    acc, ll = _c(res, "PH1_vs_T")
    sacc, _ = _c(res, "PH1_vs_PH1S")
    if acc["ci95"][1] is not None and acc["ci95"][1] < MARGIN:
        label = "physiology_ordering_meaningful_gain_excluded"
    elif ll["ci95"][0] > 0 and acc["mean"] >= MARGIN:
        label = "physiology_ordering_gain_supported"
    else:
        label = "inconclusive"
    return {"status": "decided", "label": label, "nonzero_below_margin": bool(
                label.endswith("excluded") and acc["ci95"][0] > 0 and ll["ci95"][0] > 0),
            "PH1_vs_T_acc": acc, "PH1_vs_T_ll_reduction": ll,
            "trial_specific": bool(label == "physiology_ordering_gain_supported" and sacc["ci95"][0] > 0),
            "part_l_label_on_this_population": decide_l(res)["label"]}


# ------------------------------------------------------------------------------------------------- E23C scale challenge
def scale_rows(f: pd.DataFrame) -> pd.DataFrame:
    """Pure response-scale predictors in E23C row-time: pred = s_hat * norm_v, with the personal slope s_hat of
    rating on stimulus norm fitted on the session's rows before the row (SCALE_ROLL) or on the support window
    pos < QUERY_FROM only (SCALE_SUP). Norms: training-participant means (as E23C held rows). Any additive person
    or stimulus term cancels in DD; only scale heterogeneity (s_i - s_j)(norm_v - norm_w) remains."""
    theme_ix = {t: i for i, t in enumerate(sorted(f.theme.astype(str).unique()))}
    out = []
    for fold in sorted(f.fold.unique()):
        _, te = fold_norms(f.assign(theme=f.theme.astype(str)), fold)
        S = Sessions(te, theme_ix)
        d = S.d
        sid = np.empty(len(d), dtype=int)
        for s_, ix in enumerate(S.idx):
            sid[ix] = s_
        pos = d.pos.to_numpy()
        roll = _personal(S, S.at(sid, pos), pos)["slope"]
        sup_c = np.minimum(QUERY_FROM, S.n[sid])
        sup = _personal(S, S.at(sid, sup_c), sup_c)["slope"]
        nrm = d.norm.to_numpy(float)
        out.append(pd.DataFrame({"pid": d.pid, "day": d.day, "pos": pos, "SCALE_ROLL": roll * nrm,
                                 "SCALE_SUP": sup * nrm, "slope_roll": roll, "slope_sup": sup}))
    return pd.concat(out, ignore_index=True)


def e23c_scale_challenge(f: pd.DataFrame, ctx: list[str], n_boot: int = N_BOOT) -> dict[str, Any]:
    """Re-score E23C's DD estimand (same quadruples, weights, bootstrap seed) with pure-scale predictors."""
    from . import e23c_interaction as E
    q = E.predictions(f, ctx, None)
    if q.empty:
        return {"status": "insufficient_quadruples"}
    q = q.merge(scale_rows(f), on=["pid", "day", "pos"], how="left", validate="one_to_one")
    arms = ["T0", "T0DC", "CAL5", "DRIFT", "TASTE", "SCALE_ROLL", "SCALE_SUP"]
    q, avail = E.availability(q, arms)
    try:
        dd = E.DD(q)
    except E.InsufficientData as e:
        return {"status": "insufficient_quadruples", "reason": str(e)}
    S = {a: dd.scores(q[a].to_numpy(float)) for a in arms}
    con = {"SCALE_ROLL_vs_T0": ("SCALE_ROLL", "T0"), "SCALE_SUP_vs_T0": ("SCALE_SUP", "T0"),
           "TASTE_vs_SCALE_ROLL": ("TASTE", "SCALE_ROLL"), "TASTE_vs_T0": ("TASTE", "T0"),
           "SCALE_ROLL_vs_DRIFT": ("SCALE_ROLL", "DRIFT")}
    bs = E.crossed_bootstrap(dd, S, con, n_boot=n_boot)
    return {"status": "computed", "dd": dd.summary(), "availability": avail, **bs}


# ------------------------------------------------------------------------------------------------- mounted entry points
def evaluate_e24c(trials, *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Part M: E22/E23C mounted frame unchanged (first valid exposure, E20 folds); static X.FEATURES physiology."""
    from . import e22_calibration as E22
    from .raw import extract as X

    f = E22.frame(trials, seed=seed)
    return evaluate(f, list(X.FEATURES), n_boot=n_boot)


def decide_mounted(a: dict[str, Any]) -> dict[str, Any]:
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        return {"status": "rejected_stage0_gate", "label": "rejected_stage0_gate"}
    return decide_m(a)
