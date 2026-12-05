"""E22 analysis: static physiology beyond personal calibration (FREEZE_E22.md). Pure functions over extracted trials."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import e20_temporal as E20T
from .raw import extract as X

SUPPORT_K = 5
QUERY_FROM = 10
PRACTICAL_MARGIN = 0.01
N_BOOT = 1000
CTX = ["ctx_duration", "ctx_order", "ctx_exposure", "ctx_day", "ctx_norm"]


def frame(trials: Sequence[dict[str, Any]], seed: int = 20261204, n_folds: int = 5) -> pd.DataFrame:
    """E20 valid-trial rule and first-exposure policy; E20 person-disjoint folds; session positions."""
    valid = [t for t in trials if np.isfinite(t.get("rating_arousal", np.nan)) and len(t.get("gfp_segments") or []) > 0]
    best: dict[tuple[str, str], tuple[tuple, int]] = {}
    for i, t in enumerate(valid):
        cell = (str(t["participant_id"]), str(t["video"]))
        key = (int(t.get("exposure", 1)), int(t.get("day", 1)), int(t.get("order", 0)), i)
        if cell not in best or key < best[cell][0]:
            best[cell] = (key, i)
    keep = sorted(i for _, i in best.values())
    rows = []
    for i in keep:
        t = valid[i]
        r = {"pid": str(t["participant_id"]), "video": str(t["video"]), "theme": str(t.get("theme", "")),
             "day": int(t.get("day", 1)), "order": float(t.get("order", np.nan)), "r": float(t["rating_arousal"]),
             "ctx_duration": float(t.get("duration", np.nan)), "ctx_order": float(t.get("order", np.nan)),
             "ctx_exposure": float(t.get("exposure", np.nan)), "ctx_day": float(t.get("day", np.nan))}
        for c in X.FEATURES:
            r[c] = float(t.get(c, np.nan))
        rows.append(r)
    f = pd.DataFrame(rows)
    uniq = sorted(f.pid.unique())
    order = sorted(uniq, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
    fm = {p: i % n_folds for i, p in enumerate(order)}
    f["fold"] = f.pid.map(fm)
    f = f.sort_values(["pid", "day", "order"]).reset_index(drop=True)
    f["pos"] = f.groupby(["pid", "day"]).cumcount()
    return f


def predictions(f: pd.DataFrame, wrong_person: bool = False) -> pd.DataFrame:
    out = []
    for fold in sorted(f.fold.unique()):
        tr, te = f[f.fold != fold].copy(), f[f.fold == fold].copy()
        s, n = tr.groupby("video").r.sum(), tr.groupby("video").r.size()
        g = float(tr.r.mean())
        te["ctx_norm"] = te.video.map(s / n).fillna(g)
        tr["ctx_norm"] = tr.video.map(s / n).fillna(g)  # inclusive training mean as the model feature (as E20)
        # offsets: training participants use leave-own-participant-out norms (one rating per pid x video)
        tr_loo = np.array([((s[v] - r) / (n[v] - 1)) if n.get(v, 0) > 1 else g for v, r in zip(tr.video, tr.r)])
        tr["dev"] = tr.r - tr_loo
        te["dev"] = te.r - te.ctx_norm
        for d in (tr, te):
            off = d[d.pos < SUPPORT_K].groupby(["pid", "day"]).dev.mean().rename("off")
            d.drop(columns=[c for c in ("off",) if c in d], inplace=True)
            d["off"] = [off.get((p, dd), np.nan) for p, dd in zip(d.pid, d.day)]
        if wrong_person:  # shift `wrong_person` positions within the fold x day group (never self; size >= 2)
            src = te.drop_duplicates(["pid", "day"]).sort_values(["day", "pid"])
            mp = {}
            for dday, grp in src.groupby("day"):
                if len(grp) < 2:
                    continue
                sh = 1 + (int(wrong_person) - 1) % (len(grp) - 1)
                for (pp, ov) in zip(grp.pid, np.roll(grp.off.to_numpy(), sh)):
                    mp[(pp, dday)] = ov
            te["off"] = [mp.get((p, d), np.nan) for p, d in zip(te.pid, te.day)]
        trq, teq = tr[(tr.pos >= QUERY_FROM) & tr.off.notna()], te[(te.pos >= QUERY_FROM) & te.off.notna()].copy()
        if trq.empty or teq.empty:
            continue
        y, v = trq.r.to_numpy(float), trq.video.to_numpy()
        cols = {"T0": CTX, "T0C": CTX + ["off"], "T1": CTX + list(X.FEATURES), "T1C": CTX + list(X.FEATURES) + ["off"]}
        for arm, cc in cols.items():
            Xtr, Xte = np.array(trq[cc], dtype=float, copy=True), np.array(teq[cc], dtype=float, copy=True)
            alln = np.all(~np.isfinite(Xtr), axis=0)
            Xtr[:, alln], Xte[:, alln] = 0.0, 0.0
            teq[arm] = E20T._fit_ridge_predict(Xtr, y, v, Xte)
        teq["CAL5"] = teq.ctx_norm + teq.off
        out.append(teq)
    return pd.concat(out) if out else pd.DataFrame()


def concordance(p: pd.DataFrame, arms: list[str], contrasts: dict, n_boot: int = N_BOOT, seed: int = 20261205) -> dict:
    pids = {q: i for i, q in enumerate(sorted(p.pid.unique()))}
    vids = {x: i for i, x in enumerate(sorted(p.video.unique()))}
    P1, P2, V, S = [], [], [], {a: [] for a in arms}
    rating_ties, total_pairs, pred_ties = 0, 0, {a: 0 for a in arms}
    for (vid, _), g in p.groupby(["video", "fold"]):
        y, pi = g.r.to_numpy(), g.pid.map(pids).to_numpy()
        pr = {a: g[a].to_numpy(float) for a in arms}
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if pi[i] == pi[j]:
                    continue
                total_pairs += 1
                if y[i] == y[j]:
                    rating_ties += 1
                    continue
                sy = 1.0 if y[i] > y[j] else -1.0
                for a in arms:
                    d = pr[a][i] - pr[a][j]
                    pred_ties[a] += int(d == 0)
                    S[a].append(0.5 if d == 0 else (1.0 if sy * d > 0 else 0.0))
                P1.append(pi[i]); P2.append(pi[j]); V.append(vids[vid])
    if not V:
        return {"untied_fold_matched_pairs": 0, "status": "insufficient_fold_matched_pairs"}
    P1, P2, V = map(np.asarray, (P1, P2, V))
    w0 = 1.0 / np.bincount(V, minlength=len(vids)).astype(float)[V]
    w0 /= w0.sum()
    S = {a: np.asarray(x) for a, x in S.items()}
    means = {a: float(np.sum(w0 * S[a])) for a in arms}
    rng = np.random.default_rng(seed)
    nP, nV = len(pids), len(vids)
    boots = defaultdict(list)
    for _ in range(n_boot):
        wp = np.bincount(rng.integers(0, nP, nP), minlength=nP).astype(float)
        wv = np.bincount(rng.integers(0, nV, nV), minlength=nV).astype(float)
        wb = w0 * wv[V] * wp[P1] * wp[P2]
        sb = wb.sum()
        if sb > 0:
            for c, (a, b) in contrasts.items():
                boots[c].append(float(np.sum(wb * (S[a] - S[b])) / sb))
    ci = {c: {"mean": means[a] - means[b],
              "ci95": [float(np.quantile(boots[c], .025)), float(np.quantile(boots[c], .975))] if len(boots[c]) > 1 else [None, None]}
          for c, (a, b) in contrasts.items()}
    return {"untied_fold_matched_pairs": int(len(w0)), "n_participants": nP, "n_videos": nV,
            "n_themes": int(p.theme.nunique()), "unique_scored_observations": int(len(p)),
            "arm_mean_concordance": means, "contrasts": ci, "total_same_video_fold_pairs": int(total_pairs),
            "rating_ties_excluded": int(rating_ties), "prediction_ties_by_arm": pred_ties}


def evaluate_e22(trials: Sequence[dict[str, Any]], *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    f = frame(trials, seed=seed)
    p = predictions(f)
    prim = concordance(p, ["T0", "T0C", "T1", "CAL5", "T1C"],
                       {"T1C_minus_T0C": ("T1C", "T0C"), "T1C_minus_CAL5": ("T1C", "CAL5"),
                        "CAL5_minus_T1": ("CAL5", "T1"), "T1_minus_T0_query_subset": ("T1", "T0"),
                        "T0C_minus_T0": ("T0C", "T0")}, n_boot=n_boot)
    shifts = [concordance(predictions(f, wrong_person=k), ["CAL5"], {}, n_boot=0)["arm_mean_concordance"]["CAL5"]
              for k in range(1, 6)]
    wrong = {"wrong_person_cal5_mean_over_shifts": float(np.mean(shifts)), "per_shift": shifts}
    return {"valid_first_exposure_trials": int(len(f)), "query_rows": int(len(p)),
            "primary_person_disjoint_5fold": prim, "negative_control_wrong_person": wrong,
            "support_k": SUPPORT_K, "query_from_position": QUERY_FROM}


def decide(a: dict[str, Any]) -> dict[str, Any]:
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        return {"primary_e22_status": "rejected_stage0_gate"}
    prim = a.get("primary_person_disjoint_5fold") or {}
    node = (prim.get("contrasts") or {}).get("T1C_minus_T0C") or {}
    m, ci = node.get("mean"), node.get("ci95") or [None, None]
    wc = (a.get("negative_control_wrong_person") or {}).get("wrong_person_cal5_mean_over_shifts")
    if m is None or ci[0] is None:
        label = "insufficient_data"
    elif wc is None or abs(wc - 0.5) > 0.01:
        label = "control_failure"
    elif ci[0] > 0 and m >= PRACTICAL_MARGIN:
        label = "physiology_adds_beyond_calibration"
    elif ci[1] < PRACTICAL_MARGIN:
        label = "practical_gain_beyond_calibration_excluded"
    else:
        label = "inconclusive"
    return {"primary_e22_status": label, "wrong_person_cal5": wc}
