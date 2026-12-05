"""E25C: a fully rank-native individual-ordering pipeline (labels part). See FREEZE_E25C.md.

Every rating enters ONLY as a within-session dense rank. Population worths come from a participant-equal, tie-split,
hierarchically ridge-penalised Bradley-Terry fit on training participants' within-session orderings. Personal
consistency is the Kaplan-Damary-Oz-Stern multiplicative judge scale e^a (MAP, causal history only). Personal
ordering is a per-clip win-fraction residual pooled by theme. Hence any strictly increasing transform of any
participant-session's ratings leaves every prediction bit-identical (tested exactly).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from physiotrust import e24c_ordinal as O  # noqa: E402  (fit_logistic, predict, participant_weights, crossed)

QUERY_FROM = 10
POS_UNIT = 10.0
LAMBDA_VIDEO = 1.0     # ridge on video deviations from theme worth (participant-equal total weight = #participants)
LAMBDA_THEME = 1.0     # ridge on theme worths
SIGMA_LOGALPHA = 0.5   # prior SD of the personal log consistency a (alpha = e^a)
KAPPA = 1.0            # shrinkage pseudo-count of per-theme residual means
NEWTON_ITERS = 15
INNER_FOLDS = 5
SEED_INNER = 20261211
MARGIN = 0.01
CTRL_TOL = 0.005
N_BOOT = 1000
SEED_BOOT = 20261212
N_PERM = 20
SEED_PERM = 20261213
ABSTAIN_COST = 0.35

ARMS = {
    "R0": ["z_pop", "z_pos"],                   # rank-native population reference
    "RC": ["z_cons", "z_pos"],                  # consistency only (cannot reverse the population order)
    "RL": ["z_cons", "z_pos", "z_lag"],         # time-matched non-theme history (drift / carry-over control)
    "RT": ["z_cons", "z_pos", "z_taste"],       # candidate: personal ordinal theme history
}


# ------------------------------------------------------------------------------------------ representation
class Ranked:
    """Sessions as integer arrays; ratings replaced by within-session dense ranks (the only rating input)."""

    def __init__(self, f: pd.DataFrame, vid_ix: dict, th_ix: dict):
        d = f.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        self.sessions = []
        for (pid, day), g in d.groupby(["pid", "day"], sort=True):
            pos = g.pos.to_numpy()
            assert np.array_equal(pos, np.arange(len(g))), "positions must be 0..n-1"
            self.sessions.append({
                "pid": pid, "day": day, "fold": int(g.fold.iloc[0]),
                "v": g.video.map(vid_ix).to_numpy(), "t": g.theme.astype(str).map(th_ix).to_numpy(),
                "pos": pos.astype(float), "rk": rankdata(g.r.to_numpy(), method="dense").astype(np.int64),
                "va_name": g.video.to_numpy()})


def _Y(rk: np.ndarray) -> np.ndarray:
    """Pair outcome matrix Y[j,k] = 1 if j ranked above k, 0.5 tie, 0 below."""
    s = np.sign(rk[:, None] - rk[None, :]).astype(float)
    return 0.5 * (s + 1.0)


# ------------------------------------------------------------------------------------------ population (BT)
def fit_bt(sessions: list[dict], nV: int, nT: int, th_of_v: np.ndarray) -> dict:
    """Participant-equal, tie-split, hierarchical ridge Bradley-Terry with a shared position term."""
    rows_a, rows_b, ys, dps, ws = [], [], [], [], []
    npairs = {}
    for s in sessions:
        m = len(s["v"])
        npairs[s["pid"]] = npairs.get(s["pid"], 0) + m * (m - 1) // 2
    for s in sessions:
        m = len(s["v"])
        a, b = np.triu_indices(m, 1)
        keep = s["v"][a] != s["v"][b]
        a, b = a[keep], b[keep]
        Y = _Y(s["rk"])
        rows_a.append(s["v"][a]); rows_b.append(s["v"][b]); ys.append(Y[a, b])
        dps.append((s["pos"][a] - s["pos"][b]) / POS_UNIT)
        ws.append(np.full(len(a), 1.0 / npairs[s["pid"]]))
    va, vb, y, dp, w = (np.concatenate(x) for x in (rows_a, rows_b, ys, dps, ws))
    n = len(y)
    # columns: video deviations (nV) | theme worths (nT) | position
    r = np.arange(n)
    Xv = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[r, r], np.r_[va, vb])), shape=(n, nV))
    Xt = sparse.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[r, r], np.r_[th_of_v[va], th_of_v[vb]])),
                           shape=(n, nT))
    X = sparse.hstack([Xv, Xt, sparse.csr_matrix(dp[:, None])]).tocsr()
    pen = np.r_[np.full(nV, LAMBDA_VIDEO), np.full(nT, LAMBDA_THEME), 0.0]

    def fun(beta):
        z = X @ beta
        lp, lq = -np.logaddexp(0, -z), -np.logaddexp(0, z)
        p = np.exp(lp)
        loss = -np.sum(w * (y * lp + (1 - y) * lq)) + 0.5 * np.sum(pen * beta ** 2)
        grad = X.T @ (w * (p - y)) + pen * beta
        return loss, grad

    res = minimize(fun, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-9})
    beta = res.x
    theta = beta[:nV] + beta[nV:nV + nT][th_of_v]
    return {"theta": theta, "beta_pos": float(beta[-1]), "converged": bool(res.success), "n_pairs": int(n)}


# ------------------------------------------------------------------------------------------ personal history
def session_pairs(s: dict, theta: np.ndarray, beta_pos: float, hist_shuffle: np.ndarray | None = None
                  ) -> pd.DataFrame:
    """All query pairs (a earlier, b later, different themes, both pos >= QUERY_FROM) with features computed from
    rows pos < pos_a only. hist_shuffle (negative control): a fixed permutation of the session's rows whose theme
    labels are used to POOL history residuals (target themes stay true), destroying the history-theme mapping while
    keeping the person's residuals, consistency and theme-count structure."""
    v, t, pos, rk = s["v"], s["t"], s["pos"], s["rk"]
    m = len(v)
    th = theta[v]
    D = th[:, None] - th[None, :]
    Pp = beta_pos * (pos[:, None] - pos[None, :]) / POS_UNIT
    Y = _Y(rk)
    th_pool = t if hist_shuffle is None else t[hist_shuffle]
    nT = int(t.max()) + 1
    prev_other = np.full(m, -1)                      # nearest earlier row with a different (true) theme
    for j in range(m):
        for k in range(j - 1, -1, -1):
            if t[k] != t[j]:
                prev_other[j] = k
                break
    out = []
    a = 0.0
    for c in range(QUERY_FROM, m - 1):
        bs = np.arange(c + 1, m)
        bs = bs[t[bs] != t[c]]
        Dh, Ph, Yh = D[:c, :c], Pp[:c, :c], Y[:c, :c]
        iu = np.triu_indices(c, 1)
        d, pp, yy = Dh[iu], Ph[iu], Yh[iu]
        wpair = 2.0 / c
        for _ in range(NEWTON_ITERS):               # Fisher scoring for the MAP of a (warm-started)
            ea = np.exp(a)
            p = 1 / (1 + np.exp(-(ea * d + pp)))
            g = np.sum(wpair * (p - yy) * ea * d) + a / SIGMA_LOGALPHA ** 2
            h = np.sum(wpair * p * (1 - p) * (ea * d) ** 2) + 1 / SIGMA_LOGALPHA ** 2
            step = g / h
            a -= step
            if abs(step) < 1e-10:
                break
        if len(bs) == 0:
            continue
        alpha = float(np.exp(a))
        Pfull = 1 / (1 + np.exp(-(alpha * Dh + Ph)))
        np.fill_diagonal(Pfull, 0.5)
        e = (Yh - Pfull).sum(1) / max(c - 1, 1)     # per-clip win-fraction residual (one value per clip)
        thh = th_pool[:c]
        S = np.bincount(thh, weights=e, minlength=nT)
        N = np.bincount(thh, minlength=nT).astype(float)
        po = prev_other[:c]
        lv = po >= 0
        SL = np.bincount(thh[lv], weights=e[po[lv]], minlength=nT)
        NL = np.bincount(thh[lv], minlength=nT).astype(float)
        tau, tauL = S / (N + KAPPA), SL / (NL + KAPPA)
        ta, tb = t[c], t[bs]
        out.append(pd.DataFrame({
            "pid": s["pid"], "day": s["day"], "fold": s["fold"], "c": c,
            "va": s["va_name"][c], "vb": s["va_name"][bs],
            "y": Y[c, bs], "z_pop": D[c, bs], "z_pos": (pos[c] - pos[bs]) / POS_UNIT,
            "alpha": alpha, "z_cons": alpha * D[c, bs],
            "z_taste": tau[ta] - tau[tb], "z_lag": tauL[ta] - tauL[tb],
            "n_hist_theme_a": N[ta], "n_hist_theme_b": N[tb]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _pairs(sessions, theta, beta_pos, perm_seed=None) -> pd.DataFrame:
    parts = []
    for s in sessions:
        sh = None
        if perm_seed is not None:   # deterministic per session, identical whichever fold role the session has
            key = f"{perm_seed}:{s['pid']}:{s['day']}".encode()
            sh = np.random.default_rng(int.from_bytes(__import__("hashlib").sha256(key).digest()[:8], "little")
                                       ).permutation(len(s["v"]))
        parts.append(session_pairs(s, theta, beta_pos, sh))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------ pipeline
def build(f: pd.DataFrame, *, perm_seed: int | None = None) -> dict[str, Any]:
    """Outer person-disjoint folds (f.fold). Held: outer-training BT. Training pairs for the stacker: inner
    participant-cross-fitted BT (no self-inclusion). Returns held pairs with p_<arm> columns."""
    vids = sorted(f.video.unique())
    themes = sorted(f.theme.astype(str).unique())
    vid_ix, th_ix = {v: i for i, v in enumerate(vids)}, {t: i for i, t in enumerate(themes)}
    th_of_v = np.array([th_ix[str(x)] for x in f.drop_duplicates("video").set_index("video").loc[vids].theme])
    R = Ranked(f, vid_ix, th_ix)
    nV, nT = len(vids), len(themes)
    held, info = [], {}
    for fold in sorted({s["fold"] for s in R.sessions}):
        tr = [s for s in R.sessions if s["fold"] != fold]
        te = [s for s in R.sessions if s["fold"] == fold]
        bt = fit_bt(tr, nV, nT, th_of_v)
        pids = np.array(sorted({s["pid"] for s in tr}))
        inner = dict(zip(pids, np.random.default_rng(SEED_INNER + int(fold)).permutation(len(pids)) % INNER_FOLDS))
        ptr = []
        for k in range(INNER_FOLDS):
            fit_s = [s for s in tr if inner[s["pid"]] != k]
            out_s = [s for s in tr if inner[s["pid"]] == k]
            bk = fit_bt(fit_s, nV, nT, th_of_v)
            ptr.append(_pairs(out_s, bk["theta"], bk["beta_pos"], perm_seed))
        ptr = pd.concat(ptr, ignore_index=True)
        pte = _pairs(te, bt["theta"], bt["beta_pos"], perm_seed)
        w = O.participant_weights(ptr.pid.to_numpy())
        coefs = {}
        for arm, cols in ARMS.items():
            beta = O.fit_logistic(ptr[cols].to_numpy(float), ptr.y.to_numpy(float), w)
            coefs[arm] = dict(zip(cols, beta.tolist()))
            pte["p_" + arm] = O.predict(pte[cols].to_numpy(float), beta)
        held.append(pte)
        info[int(fold)] = {"bt_converged": bt["converged"], "bt_pairs": bt["n_pairs"], "beta_pos": bt["beta_pos"],
                           "coefs": coefs}
    return {"pairs": pd.concat(held, ignore_index=True), "folds": info}


# ------------------------------------------------------------------------------------------ evaluation
def scores(P: pd.DataFrame, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Tie-split proper log loss over ALL eligible pairs; accuracy with ties = 0.5 and p = 0.5 -> 0.5."""
    p = np.clip(P["p_" + arm].to_numpy(float), 1e-12, 1 - 1e-12)
    y = P.y.to_numpy(float)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    hit = np.where(y == 0.5, 0.5, np.where(np.abs(p - 0.5) < 1e-12, 0.5, ((p > 0.5) == (y > 0.5)).astype(float)))
    return hit, ll


def decision_loss(P: pd.DataFrame, arm: str, cost: float = ABSTAIN_COST) -> tuple[np.ndarray, np.ndarray]:
    """Prespecified policy: choose the more likely clip iff max(p,1-p) >= 1-cost, else abstain (loss = cost).
    Loss: wrong 1, correct 0, tied outcome 0.5."""
    p = P["p_" + arm].to_numpy(float)
    y = P.y.to_numpy(float)
    act = np.maximum(p, 1 - p) >= 1 - cost
    choose_a = p >= 0.5
    loss_choice = np.where(y == 0.5, 0.5, np.where(choose_a == (y > 0.5), 0.0, 1.0))
    return np.where(act, loss_choice, cost), act.astype(float)


class _D:
    def __init__(self, P: pd.DataFrame):
        pid_ix = {p: i for i, p in enumerate(sorted(P.pid.unique()))}
        vids = sorted(set(P.va) | set(P.vb))
        vix = {v: i for i, v in enumerate(vids)}
        self.pi, self.va, self.vb = P.pid.map(pid_ix).to_numpy(), P.va.map(vix).to_numpy(), P.vb.map(vix).to_numpy()
        self.nP, self.nV = len(pid_ix), len(vix)
        self.w0 = O.participant_weights(P.pid.to_numpy())


CONTRASTS = {"RT_vs_RC": ("RT", "RC"), "RT_vs_RL": ("RT", "RL"), "RC_vs_R0": ("RC", "R0"), "RL_vs_RC": ("RL", "RC")}


def evaluate(f: pd.DataFrame, *, n_boot: int = N_BOOT, n_perm: int = N_PERM, numeric: pd.DataFrame | None = None
             ) -> dict[str, Any]:
    B = build(f)
    P = B["pairs"]
    dz = _D(P)
    S = {a: scores(P, a) for a in ARMS}
    arms = {a: {"accuracy_tie_half": float(np.sum(dz.w0 * S[a][0])), "log_loss_tie_split": float(np.sum(dz.w0 * S[a][1]))}
            for a in ARMS}
    diffs = {}
    for name, (x, yv) in CONTRASTS.items():
        diffs[name + ":acc"] = S[x][0] - S[yv][0]
        diffs[name + ":ll_reduction"] = S[yv][1] - S[x][1]
    dec = {a: decision_loss(P, a) for a in ARMS}
    for a in ARMS:
        arms[a]["decision_loss"] = float(np.sum(dz.w0 * dec[a][0]))
        arms[a]["decision_coverage"] = float(np.sum(dz.w0 * dec[a][1]))
    diffs["RT_vs_RC:decision_loss_reduction"] = dec["RC"][0] - dec["RT"][0]
    # decision changes RT vs RC (unconditional, all eligible pairs)
    sRT, sRC = P.p_RT.to_numpy() > .5, P.p_RC.to_numpy() > .5
    y = P.y.to_numpy()
    flip = sRT != sRC
    untied = y != 0.5
    changes = {"share_pairs_ordering_changed": float(np.sum(dz.w0 * flip)),
               "correct_changes_share": float(np.sum(dz.w0 * (flip & untied & (sRT == (y > .5))))),
               "incorrect_changes_share": float(np.sum(dz.w0 * (flip & untied & (sRT != (y > .5))))),
               "changes_on_ties_share": float(np.sum(dz.w0 * (flip & ~untied)))}
    llg = S["RC"][1] - S["RT"][1]
    changes["ll_gain_from_changed_pairs"] = float(np.sum(dz.w0 * llg * flip))
    changes["ll_gain_from_unchanged_pairs"] = float(np.sum(dz.w0 * llg * ~flip))
    if numeric is not None:   # strong historical numerical references on matched untied+tied keys
        k = ["pid", "day", "va", "vb"]
        M = P.merge(numeric[k + ["p_REF", "p_T", "p_B0"]], on=k, how="left")
        assert M.p_T.notna().all(), "numeric references must cover every rank-native pair"
        for nm in ("REF", "T", "B0"):
            P["p_N" + nm] = M["p_" + nm].to_numpy()
            S["N" + nm] = scores(P, "N" + nm)
            arms["N" + nm] = {"accuracy_tie_half": float(np.sum(dz.w0 * S["N" + nm][0])),
                              "log_loss_tie_split": float(np.sum(dz.w0 * S["N" + nm][1]))}
        for name, (x, yv) in {"RT_vs_NT": ("RT", "NT"), "R0_vs_NB0": ("R0", "NB0"), "RC_vs_NREF": ("RC", "NREF")}.items():
            diffs[name + ":acc"] = S[x][0] - S[yv][0]
            diffs[name + ":ll_reduction"] = S[yv][1] - S[x][1]
    con = O.crossed(dz, diffs, n_boot=n_boot, seed=SEED_BOOT)
    # history-theme shuffle control (full refit; history residuals pooled under shuffled theme labels)
    ctrl = []
    for i in range(n_perm):
        Pc = build(f, perm_seed=SEED_PERM + i)["pairs"]
        assert len(Pc) == len(P)
        ctrl.append(float(np.sum(_D(Pc).w0 * (scores(Pc, "RT")[0] - scores(Pc, "RC")[0]))))
    control = {"draws": n_perm, "mean_acc_RTperm_minus_RC": float(np.mean(ctrl)) if ctrl else None,
               "range_2.5_97.5": [float(np.quantile(ctrl, .025)), float(np.quantile(ctrl, .975))] if ctrl else None,
               "passes": bool(np.mean(ctrl) <= CTRL_TOL) if ctrl else None}
    design = {"pairs_total": int(len(P)), "ties": int((P.y == 0.5).sum()), "n_participants": dz.nP, "n_videos": dz.nV,
              "n_sessions": int(P.groupby(["pid", "day"]).ngroups),
              "pairs_with_theme_history_a": float((P.n_hist_theme_a > 0).mean()),
              "pairs_with_theme_history_b": float((P.n_hist_theme_b > 0).mean()),
              "alpha_quantiles": [float(q) for q in np.quantile(P.drop_duplicates(["pid", "day", "c"]).alpha,
                                                                 [.05, .25, .5, .75, .95])]}
    return {"design": design, "arms": arms, "contrasts": con, "decision_changes": changes, "control": control,
            "folds": B["folds"]}


def decide(res: dict) -> dict:
    acc, ll = res["contrasts"]["RT_vs_RC:acc"], res["contrasts"]["RT_vs_RC:ll_reduction"]
    lag = res["contrasts"]["RT_vs_RL:acc"]
    cp = res["control"]["passes"]
    if acc["ci95"][1] < MARGIN:
        lab = "practical_personal_ordering_increment_excluded"
    elif ll["ci95"][0] > 0 and acc["mean"] >= MARGIN and lag["ci95"][0] > 0 and cp:
        lab = "personal_ordering_increment_supported"
    else:
        lab = "inconclusive"
    return {"label": lab, "RT_vs_RC_acc": acc, "RT_vs_RC_ll_reduction": ll, "RT_vs_RL_acc": lag, "control_passes": cp}
