"""E23C analysis: person x stimulus interaction evidence via double-difference (DD) concordance, plus the exact
clarification C1 of E22's wrong-person control (FREEZE_E23C.md incl. Amendment A1). Pure functions over a trial frame.

Frame columns required: pid, day, video, theme, pos, fold, r, plus the context columns passed in `ctx`
(and physiology columns in `phys` for the mounted part).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import e20_temporal as E20T
from . import e22_calibration as E22

SUPPORT_K = 5
QUERY_FROM = 10
MARGIN = 0.01
N_BOOT = 1000
SEED_BOOT = 20261206
SEED_CTRL = 20261207
N_CTRL = 200
MAX_UNAVAILABLE = 0.005
TIE_TOL = 1e-9  # Amendment A2: |predicted DD| <= 1e-9 is a prediction tie (floating-point rounding)
CTX_M = list(E22.CTX)
CTX_L = ["ctx_order", "ctx_day", "ctx_norm"]


# --------------------------------------------------------------------------------------------------- predictions
def _phys_center(d: pd.DataFrame, phys: list[str]) -> pd.DataFrame:
    """Centre physiology on the session's support-window (pos < QUERY_FROM) mean; also a 1-step cyclic surrogate."""
    key = [d.pid, d.day]
    sup = d.pos < QUERY_FROM
    new = {}
    for c in phys:
        x = d[c].astype(float)
        mu = x.where(sup).groupby(key).transform("mean")
        new["c_" + c] = x - mu
        s = x.groupby(key).transform(lambda z: np.roll(z.to_numpy(), 1))
        mus = s.where(sup).groupby(key).transform("mean")
        new["s_" + c] = s - mus
    return pd.concat([d, pd.DataFrame(new, index=d.index)], axis=1)


def _history(te: pd.DataFrame) -> None:
    """TASTE (earlier same-theme dev - off) and DRIFT (same count of most recent earlier devs - off). Rows of a session
    must be complete and consecutive in pos (true for the E22/E23C frame)."""
    g3 = te.groupby(["pid", "day", "theme"]).dev
    cs = g3.cumsum() - te.dev
    m = g3.cumcount().astype(int)
    te["m_hist"] = m
    te["TASTE"] = np.where(m > 0, cs / m.where(m > 0, 1) - te.off, 0.0)
    pref = te.groupby(["pid", "day"]).dev.cumsum() - te.dev  # sum of devs at positions < pos
    drift = np.zeros(len(te))
    pos = te.pos.to_numpy()
    pre = pref.to_numpy()
    mm = m.to_numpy()
    # sum over positions [pos-m, pos-1] = pref[pos] - pref[pos-m]; locate the row at pos-m within the same session
    sess = te.groupby(["pid", "day"]).ngroup().to_numpy()
    lookup = {(s_, p_): pr for s_, p_, pr in zip(sess, pos, pre)}
    off = te.off.to_numpy()
    for k in np.flatnonzero(mm > 0):
        lo = lookup[(sess[k], pos[k] - mm[k])]
        drift[k] = (pre[k] - lo) / mm[k] - off[k]
    te["DRIFT"] = drift


def predictions(f: pd.DataFrame, ctx: list[str], phys: list[str] | None = None) -> pd.DataFrame:
    out = []
    for fold in sorted(f.fold.unique()):
        tr, te = f[f.fold != fold].copy(), f[f.fold == fold].copy()
        s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
        g = float(tr.r.mean())
        te["ctx_norm"] = te.video.map(s / n).fillna(g)
        tr["ctx_norm"] = tr.video.map(s / n).fillna(g)
        tr_loo = np.array([((s[v] - r) / (n[v] - 1)) if n.get(v, 0) > 1 else g for v, r in zip(tr.video, tr.r)])
        tr["dev"] = tr.r - tr_loo
        te["dev"] = te.r - te.ctx_norm
        for d in (tr, te):
            off = d[d.pos < SUPPORT_K].groupby(["pid", "day"]).dev.mean()
            d["off"] = [off.get((p, dd), np.nan) for p, dd in zip(d.pid, d.day)]
        tr["y_dc"] = tr.dev - tr.groupby(["pid", "day"]).dev.transform("mean")
        if phys:
            tr = _phys_center(tr, phys)
            te = _phys_center(te, phys)
        _history(te)
        trq = tr[(tr.pos >= QUERY_FROM) & tr.off.notna()]
        teq = te[(te.pos >= QUERY_FROM) & te.off.notna()].copy()
        if trq.empty or teq.empty:
            continue
        y, ydc, v = trq.r.to_numpy(float), trq.y_dc.to_numpy(float), trq.video.to_numpy()
        specs = {"T0": (ctx, y), "T0DC": (ctx, ydc)}
        if phys:
            specs["T1"] = (ctx + list(phys), y)
            specs["T1DC"] = (ctx + ["c_" + c for c in phys], ydc)
            specs["T1DC_SURR"] = (ctx + ["s_" + c for c in phys], ydc)
        for arm, (cc, yy) in specs.items():
            Xtr = np.array(trq[cc], dtype=float, copy=True)
            Xte = np.array(teq[cc], dtype=float, copy=True)
            alln = np.all(~np.isfinite(Xtr), axis=0)
            Xtr[:, alln], Xte[:, alln] = 0.0, 0.0
            teq[arm] = E20T._fit_ridge_predict(Xtr, yy, v, Xte)
        teq["CAL5"] = teq.ctx_norm + teq.off
        out.append(teq)
    return pd.concat(out) if out else pd.DataFrame()


def availability(q: pd.DataFrame, arms: list[str]) -> tuple[pd.DataFrame, dict]:
    """Explicit model availability: a row with any non-finite arm prediction is dropped for ALL arms."""
    ok = np.ones(len(q), dtype=bool)
    per = {}
    for a in arms:
        fin = np.isfinite(q[a].to_numpy(float))
        per[a] = int((~fin).sum())
        ok &= fin
    rep = {"query_rows": int(len(q)), "unavailable_rows": int((~ok).sum()), "unavailable_by_arm": per,
           "unavailable_fraction": float((~ok).mean()) if len(q) else 1.0}
    return q[ok].copy(), rep


# --------------------------------------------------------------------------------------------- DD concordance
class InsufficientData(ValueError):
    """The quadruple design is empty (reported as a status, never silently scored)."""


class DD:
    """Quadruple structure for the double-difference estimand (built once, scored for any prediction vector)."""

    def __init__(self, q: pd.DataFrame):
        q = q.reset_index(drop=True)
        self.q = q
        pid_ix = {p: i for i, p in enumerate(sorted(q.pid.unique()))}
        vid_ix = {v: i for i, v in enumerate(sorted(q.video.unique()))}
        th_ix = {t: i for i, t in enumerate(sorted(q.theme.unique()))}
        self.nP, self.nV = len(pid_ix), len(vid_ix)
        ra, rb, flag = [], [], []
        vid_all = q.video.map(vid_ix).to_numpy()
        th_all = q.theme.map(th_ix).to_numpy()
        pos_all, m_all = q.pos.to_numpy(), q.m_hist.to_numpy()
        for _, g in q.groupby(["pid", "day"], sort=False):
            idx = g.index.to_numpy()
            if len(idx) < 2:
                continue
            a, b = np.triu_indices(len(idx), 1)
            ia, ib = idx[a], idx[b]
            keep = th_all[ia] != th_all[ib]
            ia, ib = ia[keep], ib[keep]
            # canonical orientation: smaller video id first
            swap = vid_all[ia] > vid_all[ib]
            ia2, ib2 = np.where(swap, ib, ia), np.where(swap, ia, ib)
            # DRIFT-window contamination flag: later row's window [pos-m, pos-1] contains the earlier row
            pa, pb = pos_all[ia2], pos_all[ib2]
            ma, mb = m_all[ia2], m_all[ib2]
            later_is_b = pb > pa
            fl = np.where(later_is_b, pb - mb <= pa, pa - ma <= pb)
            ra.append(ia2); rb.append(ib2); flag.append(fl)
        if not ra:
            raise InsufficientData("no within-session different-theme query video pairs")
        ra, rb, flag = np.concatenate(ra), np.concatenate(rb), np.concatenate(flag)
        vid = q.video.map(vid_ix).to_numpy()
        fold = q.fold.to_numpy()
        pid = q.pid.map(pid_ix).to_numpy()
        key = (fold[ra].astype(np.int64) * len(vid_ix) + vid[ra]) * len(vid_ix) + vid[rb]
        order = np.argsort(key, kind="stable")
        ra, rb, flag, key = ra[order], rb[order], flag[order], key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        ends = np.r_[starts[1:], len(key)]
        K, L = [], []
        cache: dict[int, tuple] = {}
        for s0, e0 in zip(starts, ends):
            n = e0 - s0
            if n < 2:
                continue
            if n not in cache:
                cache[n] = np.triu_indices(n, 1)
            a, b = cache[n]
            K.append(a + s0); L.append(b + s0)
        if not K:
            raise InsufficientData("no fold x video-pair group with two participants")
        K, L = np.concatenate(K), np.concatenate(L)
        assert np.all(pid[ra[K]] != pid[ra[L]]), "a participant appears twice in one fold x video-pair group"
        excl = flag[K] | flag[L]
        r = q.r.to_numpy(float)
        D = (r[ra[K]] - r[rb[K]]) - (r[ra[L]] - r[rb[L]])
        self.n_candidates = int(len(K))
        self.n_drift_window_excluded = int(excl.sum())
        keep = ~excl
        self.n_rating_ties = int((keep & (D == 0)).sum())
        keep &= D != 0
        self.K, self.L, self.ra, self.rb = K[keep], L[keep], ra, rb
        self.sD = np.sign(D[keep])
        self.P1, self.P2 = pid[ra[self.K]], pid[ra[self.L]]
        self.V1, self.V2 = vid[ra[self.K]], vid[rb[self.K]]
        vp = self.V1.astype(np.int64) * len(vid_ix) + self.V2
        _, inv, cnt = np.unique(vp, return_inverse=True, return_counts=True)
        w0 = 1.0 / cnt[inv]
        self.w0 = w0 / w0.sum()
        self.n_video_pairs = int(len(cnt))

    def scores(self, pred: np.ndarray) -> np.ndarray:
        e = pred[self.ra] - pred[self.rb]
        Dh = e[self.K] - e[self.L]
        return np.where(np.abs(Dh) <= TIE_TOL, 0.5, (self.sD * Dh > 0).astype(float))

    def summary(self) -> dict:
        return {"untied_quadruples": int(len(self.sD)), "candidate_quadruples": self.n_candidates,
                "drift_window_excluded": self.n_drift_window_excluded, "rating_ties_excluded": self.n_rating_ties,
                "n_participants": self.nP, "n_videos": self.nV, "n_video_pairs": self.n_video_pairs}


def crossed_bootstrap(dd: DD, S: dict[str, np.ndarray], contrasts: dict, n_boot: int = N_BOOT,
                      seed: int = SEED_BOOT) -> dict:
    means = {a: float(np.sum(dd.w0 * s)) for a, s in S.items()}
    rng = np.random.default_rng(seed)
    boots = defaultdict(list)
    diffs = {c: S[a] - S[b] for c, (a, b) in contrasts.items()}
    for _ in range(n_boot):
        wp = np.bincount(rng.integers(0, dd.nP, dd.nP), minlength=dd.nP).astype(float)
        wv = np.bincount(rng.integers(0, dd.nV, dd.nV), minlength=dd.nV).astype(float)
        wb = dd.w0 * wp[dd.P1] * wp[dd.P2] * wv[dd.V1] * wv[dd.V2]
        sb = wb.sum()
        if sb > 0:
            for c, d in diffs.items():
                boots[c].append(float(np.sum(wb * d) / sb))
    ci = {c: {"mean": means[a] - means[b],
              "ci95": [float(np.quantile(boots[c], .025)), float(np.quantile(boots[c], .975))]
              if len(boots[c]) > 1 else [None, None], "valid_draws": len(boots[c])}
          for c, (a, b) in contrasts.items()}
    return {"arm_mean_dd_concordance": means, "contrasts": ci}


# ----------------------------------------------------------------------------------------- wrong-person TASTE
def _groups(q: pd.DataFrame) -> dict:
    """fold x day groups of sessions (pid sorted)."""
    s = q.drop_duplicates(["pid", "day"])[["pid", "day", "fold"]].sort_values(["fold", "day", "pid"])
    return {k: list(g.pid) for k, g in s.groupby(["fold", "day"])}


def wp_taste_control(q: pd.DataFrame, full: pd.DataFrame, dd: DD, n_draws: int = N_CTRL, seed: int = SEED_CTRL) -> dict:
    """Donor support-only theme profile (pos < QUERY_FROM, dev - off_donor), random joint non-self cyclic shifts."""
    sup = full[full.pos < QUERY_FROM]
    prof = (sup.dev - sup.off).groupby([sup.pid, sup.day, sup.theme]).mean().to_dict()
    groups = _groups(q)
    rng = np.random.default_rng(seed)
    vals = []
    qp, qd, qt = q.pid.to_numpy(), q.day.to_numpy(), q.theme.to_numpy()
    usable = np.ones(len(q), dtype=bool)
    for (fo, dy), mem in groups.items():
        if len(mem) < 2:
            usable &= ~((q.fold.to_numpy() == fo) & (qd == dy))
    for _ in range(n_draws):
        donor = {}
        for (fo, dy), mem in groups.items():
            n = len(mem)
            if n < 2:
                continue
            sh = int(rng.integers(1, n))
            for k, p in enumerate(mem):
                donor[(p, dy)] = mem[(k - sh) % n]
        pred = np.array([prof.get((donor.get((p, d)), d, t), 0.0) if (p, d) in donor else 0.0
                         for p, d, t in zip(qp, qd, qt)], dtype=float)
        s = dd.scores(pred)
        vals.append(float(np.sum(dd.w0 * s)))
    vals = np.asarray(vals)
    return {"mean_over_draws": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "q025_q50_q975": [float(x) for x in np.quantile(vals, [.025, .5, .975])], "draws": int(len(vals)),
            "rows_in_singleton_groups_predict_zero": int((~usable).sum())}


# ----------------------------------------------------------------------------- E22 wrong-person CAL5, clarification C1
def _e22_pairs(p: pd.DataFrame):
    """E22's statistic structure: same video, same fold, distinct pid, untied ratings; equal weight per video."""
    pids = {x: i for i, x in enumerate(sorted(p.pid.unique()))}
    vids = {x: i for i, x in enumerate(sorted(p.video.unique()))}
    I, J, SY = [], [], []
    p = p.reset_index(drop=True)
    for (_, _), g in p.groupby(["video", "fold"]):
        idx = g.index.to_numpy()
        a, b = np.triu_indices(len(idx), 1)
        ia, ib = idx[a], idx[b]
        y = p.r.to_numpy()
        pi = p.pid.map(pids).to_numpy()
        keep = (pi[ia] != pi[ib]) & (y[ia] != y[ib])
        I.append(ia[keep]); J.append(ib[keep]); SY.append(np.sign(y[ia[keep]] - y[ib[keep]]))
    if not I or sum(len(x) for x in I) == 0:
        raise InsufficientData("no E22 same-video same-fold untied pairs")
    I, J, SY = np.concatenate(I), np.concatenate(J), np.concatenate(SY)
    V = p.video.map(vids).to_numpy()[I]
    w0 = 1.0 / np.bincount(V, minlength=len(vids)).astype(float)[V]
    return p, I, J, SY, w0 / w0.sum()


def e22_control_c1(f: pd.DataFrame, n_draws: int = N_CTRL, seed: int = SEED_CTRL) -> dict:
    """Exact expectation of wrong-person CAL5 under independent uniform non-self cyclic shifts per fold x day group."""
    p = E22.predictions(f)
    p, I, J, SY, w0 = _e22_pairs(p)
    # group membership and offsets exactly as E22's predictions(): sessions of the held fold (all positions)
    fold_groups: dict = {}
    # rebuild E22's donor pool: all sessions of the held fold (te), with their support offsets
    offs = {}
    for fo in sorted(f.fold.unique()):
        tr, te = f[f.fold != fo], f[f.fold == fo].copy()
        s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
        g = float(tr.r.mean())
        te["dev"] = te.r - te.video.map(s / n).fillna(g)
        off = te[te.pos < SUPPORT_K].groupby(["pid", "day"]).dev.mean()
        src = te.drop_duplicates(["pid", "day"]).sort_values(["day", "pid"])
        for dy, grp in src.groupby("day"):
            mem = list(grp.pid)
            fold_groups[(fo, dy)] = (mem, np.array([off.get((m, dy), np.nan) for m in mem], dtype=float))
            for m in mem:
                offs[(m, dy)] = (fo, dy)
    pid, day = p.pid.to_numpy(), p.day.to_numpy()
    pos_in = {}
    for key, (mem, _) in fold_groups.items():
        for k, m in enumerate(mem):
            pos_in[(m, key[1])] = k
    gi = [offs[(pid[i], day[i])] for i in I]
    gj = [offs[(pid[j], day[j])] for j in J]

    def sc(d, sy):
        return np.where(d == 0, 0.5, (sy * d > 0).astype(float))

    exp = np.full(len(I), np.nan)
    pre = {}
    for n_, (a_key, b_key, ki, kj, sy) in enumerate(zip(gi, gj, [pos_in[(pid[i], day[i])] for i in I],
                                                         [pos_in[(pid[j], day[j])] for j in J], SY)):
        ma, oa = fold_groups[a_key]
        mb, ob = fold_groups[b_key]
        if len(ma) < 2 or len(mb) < 2:
            continue
        if a_key == b_key:
            n = len(ma)
            sh = np.arange(1, n)
            da = oa[(ki - sh) % n]
            db = oa[(kj - sh) % n]
            exp[n_] = float(np.mean(sc(da - db, sy)))
        else:
            ck = (a_key, b_key)
            if ck not in pre:
                diff = oa[:, None] - ob[None, :]
                pre[ck] = (diff > 0, diff == 0, diff < 0)
            gt, eq, lt = pre[ck]
            msk = np.ones_like(gt)
            msk[ki, :] = False
            msk[:, kj] = False
            tot = msk.sum()
            pos_ = (gt & msk).sum() if sy > 0 else (lt & msk).sum()
            exp[n_] = float((pos_ + 0.5 * (eq & msk).sum()) / tot)
    ok = np.isfinite(exp)
    w = w0[ok] / w0[ok].sum()
    exact = float(np.sum(w * exp[ok]))
    # Monte Carlo spread of single joint draws
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_draws):
        donor_off = {}
        for (fo, dy), (mem, ov) in fold_groups.items():
            n = len(mem)
            if n < 2:
                continue
            sh = int(rng.integers(1, n))
            rolled = np.roll(ov, sh)
            for m, o in zip(mem, rolled):
                donor_off[(m, dy)] = o
        oi = np.array([donor_off.get((pid[i], day[i]), np.nan) for i in I])
        oj = np.array([donor_off.get((pid[j], day[j]), np.nan) for j in J])
        okk = np.isfinite(oi) & np.isfinite(oj)
        ww = w0[okk] / w0[okk].sum()
        vals.append(float(np.sum(ww * sc(oi[okk] - oj[okk], SY[okk]))))
    vals = np.asarray(vals)
    shifts = [E22.concordance(E22.predictions(f, wrong_person=k), ["CAL5"], {}, n_boot=0)["arm_mean_concordance"]["CAL5"]
              for k in range(1, 6)]
    sizes = sorted(len(m) for m, _ in fold_groups.values())
    return {"exact_expectation_all_nonself_shifts": exact, "pairs_used": int(ok.sum()), "pairs_total": int(len(I)),
            "mc_single_draw_sd": float(vals.std(ddof=1)), "mc_q025_q50_q975": [float(x) for x in np.quantile(vals, [.025, .5, .975])],
            "mc_draws": int(len(vals)), "e22_dispatched_shifts_1_5": shifts, "e22_dispatched_mean": float(np.mean(shifts)),
            "group_sizes": sizes, "passes_within_0.01": bool(abs(exact - 0.5) <= 0.01)}


def first_exposure_audit(trials: Sequence[dict[str, Any]]) -> dict:
    """Cells whose strict earliest exposure is invalid while a later exposure is valid (E20/E22 select first VALID)."""
    cells = defaultdict(list)
    for i, t in enumerate(trials):
        key = (int(t.get("exposure", 1)), int(t.get("day", 1)), int(t.get("order", 0)), i)
        valid = bool(np.isfinite(t.get("rating_arousal", np.nan)) and len(t.get("gfp_segments") or []) > 0)
        cells[(str(t["participant_id"]), str(t["video"]))].append((key, valid))
    multi = differ = 0
    for v in cells.values():
        v.sort()
        if len(v) > 1:
            multi += 1
        if not v[0][1] and any(x[1] for x in v[1:]):
            differ += 1
    return {"cells": len(cells), "cells_with_multiple_exposures": multi,
            "first_invalid_later_valid_cells": differ}


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate(f: pd.DataFrame, ctx: list[str], phys: list[str] | None, *, n_boot: int = N_BOOT,
             with_e22_c1: bool = False) -> dict[str, Any]:
    p = predictions(f, ctx, phys)
    arms = ["T0", "T0DC", "TASTE", "DRIFT", "CAL5"] + (["T1", "T1DC", "T1DC_SURR"] if phys else [])
    q, avail = availability(p, arms)
    res: dict[str, Any] = {"availability": avail, "support_k": SUPPORT_K, "query_from_position": QUERY_FROM,
                           "frame_rows": int(len(f))}
    if avail["unavailable_fraction"] > MAX_UNAVAILABLE:
        res["status"] = "availability_failure"
        return res
    try:
        dd = DD(q)
    except InsufficientData as err:
        res["status"] = "insufficient_quadruples"
        res["detail"] = str(err)
        return res
    if len(dd.sD) < 2:
        res["status"] = "insufficient_quadruples"
        return res
    S = {a: dd.scores(q[a].to_numpy(float)) for a in arms}
    contrasts = {"TASTE_minus_T0": ("TASTE", "T0"), "TASTE_minus_DRIFT": ("TASTE", "DRIFT"),
                 "TASTE_minus_T0DC": ("TASTE", "T0DC"), "DRIFT_minus_T0": ("DRIFT", "T0"),
                 "T0DC_minus_T0": ("T0DC", "T0")}
    if phys:
        contrasts.update({"T1DC_minus_T0DC": ("T1DC", "T0DC"), "T1_minus_T0": ("T1", "T0"),
                          "T1DC_minus_T1DC_SURR": ("T1DC", "T1DC_SURR")})
    res["dd"] = {**dd.summary(), **crossed_bootstrap(dd, S, contrasts, n_boot=n_boot)}
    res["dd"]["cal5_identity_max_abs_dev"] = float(np.max(np.abs(S["CAL5"] - 0.5)))
    res["dd"]["taste_nonzero_rows"] = int((q.TASTE != 0).sum())
    wv = E22.concordance(q, arms, {}, n_boot=0)
    res["within_video_same_rows"] = {"arm_mean_concordance": wv["arm_mean_concordance"],
                                     "untied_fold_matched_pairs": wv["untied_fold_matched_pairs"]}
    full = _full_with_dev(f)
    res["wp_taste_control"] = wp_taste_control(q, full, dd)
    if with_e22_c1:
        try:
            res["e22_closure"] = {"c1": e22_control_c1(f)}
        except InsufficientData as err:
            res["e22_closure"] = {"c1": {"status": "insufficient_pairs", "detail": str(err)}}
        r22 = E22.concordance(E22.predictions(f), ["T0", "T0C", "T1", "CAL5", "T1C"], {}, n_boot=0)
        res["e22_closure"]["reproduced_arm_mean_concordance"] = r22["arm_mean_concordance"]
    res["status"] = "computed"
    return res


def _full_with_dev(f: pd.DataFrame) -> pd.DataFrame:
    """All rows with held-fold dev (training-fold norm) and support offset, for donor profiles."""
    out = []
    for fold in sorted(f.fold.unique()):
        tr, te = f[f.fold != fold], f[f.fold == fold].copy()
        s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
        te["dev"] = te.r - te.video.map(s / n).fillna(float(tr.r.mean()))
        off = te[te.pos < SUPPORT_K].groupby(["pid", "day"]).dev.mean()
        te["off"] = [off.get((p, d), np.nan) for p, d in zip(te.pid, te.day)]
        out.append(te)
    return pd.concat(out)


def _label(primary: dict, specificity: dict | None, physiology: bool) -> str:
    m, ci = primary.get("mean"), primary.get("ci95") or [None, None]
    if m is None or ci[0] is None:
        return "insufficient_data"
    if physiology:
        if ci[0] > 0 and m >= MARGIN:
            return "interaction_gain_supported"
        if ci[1] < MARGIN:
            return "practical_interaction_gain_excluded"
        return "inconclusive"
    sp = (specificity or {}).get("ci95") or [None, None]
    if ci[0] > 0 and m >= MARGIN:
        return "interaction_gain_supported" if (sp[0] is not None and sp[0] > 0) else "history_gain_not_theme_specific"
    if ci[1] < MARGIN:
        return "practical_interaction_gain_excluded"
    return "inconclusive"


def decide(res: dict[str, Any], part: str) -> dict[str, Any]:
    if res.get("status") != "computed":
        return {"status": res.get("status", "not_computed")}
    dd = res["dd"]
    if dd["cal5_identity_max_abs_dev"] > 1e-9:
        return {"status": "implementation_failure"}
    wc = res["wp_taste_control"]["mean_over_draws"]
    c = dd["contrasts"]
    taste = _label(c["TASTE_minus_T0"], c["TASTE_minus_DRIFT"], physiology=False)
    out = {"wp_taste_control_mean": wc, "taste_status": taste}
    if abs(wc - 0.5) > 0.01:
        out["status"] = "control_failure"
        return out
    if part == "M":
        out["primary_e23c_status"] = _label(c["T1DC_minus_T0DC"], None, physiology=True)
    else:
        out["primary_e23c_status"] = taste
    out["status"] = "decided"
    return out


# ------------------------------------------------------------------------------------------ mounted entry points
def evaluate_e23c(trials: Sequence[dict[str, Any]], *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Part M: E22's frame unchanged; DD arms incl. physiology; E22 closure (reproduction, C1); first-exposure audit."""
    from .raw import extract as X

    f = E22.frame(trials, seed=seed)
    res = evaluate(f, CTX_M, list(X.FEATURES), n_boot=n_boot, with_e22_c1=True)
    res["first_exposure_audit"] = first_exposure_audit(trials)
    return res


def decide_m(a: dict[str, Any]) -> dict[str, Any]:
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        return {"status": "rejected_stage0_gate", "primary_e23c_status": "rejected_stage0_gate"}
    out = decide(a, "M")
    c1 = ((a.get("e22_closure") or {}).get("c1") or {})
    out["e22_c1_exact_wrong_person"] = c1.get("exact_expectation_all_nonself_shifts")
    out["e22_c1_passes_within_0.01"] = c1.get("passes_within_0.01")
    return out
