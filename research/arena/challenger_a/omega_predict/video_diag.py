"""OMEGA-P1 Amendment 2: corrected stimulus-headroom diagnostic (diagnostic only; no candidate, no GO decision).

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B video_diag.py
Writes VIDEO_DIAG.json (aggregates only).
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd

import run_omega as R
from run_omega import E, sm

SHRINK = R.VIDEO_SHRINK


def resid_insample(pop, rows: pd.DataFrame) -> pd.DataFrame:
    """Residuals of a Population's own training rows (same frame as its out-of-sample residuals)."""
    y, fit_scale, _ = pop.baseline(pop.pool, rows, pop.cfg, E.TASK, True)
    return pd.DataFrame((rows[E.TARGETS].to_numpy(float) - y * fit_scale) / pop.scale, columns=E.TARGETS,
                        index=rows.index)


def veff_from(resid: pd.DataFrame, videos: pd.Series) -> dict:
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for v, idx in videos.astype(str).groupby(videos.astype(str)).groups.items():
            a = resid.loc[idx].to_numpy(float)
            n = np.isfinite(a).sum(axis=0)
            med = np.where(n > 0, np.nanmedian(a, axis=0), 0.0)
            out[v] = np.nan_to_num(med) * n / (n + SHRINK)
    return out


def rows_for(recs, veff, tag):
    out = []
    for r in recs:
        Q = r["Q"]
        v = R.apply_video(r, veff)
        base5 = R.m18_from(R.sk(r, R.PRIMARY_K), r["prior"], r["rules"])
        out.append({"group": r["pid"], "M18@5": R.em_mae(Q, base5), "M18V": R.em_mae(Q - v, base5),
                    "ORACLE_CONST": R.em_mae(Q, R.oracle_const(Q)),
                    "ORACLE_VIDEO_CONST": R.em_mae(Q - v, R.oracle_const(Q - v)),
                    "covered": int(sum(q in veff for q in r["qvid"])), "queries": int(len(r["qvid"])), "tag": tag})
    return out


def main():
    from threadpoolctl import threadpool_limits
    t0 = time.perf_counter()
    frame = R.load_frame()
    cfg = E.config()
    res = {"B": [], "A": []}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outer = sm.folds(frame, 4, "session-outer", cfg["seed"])
        for f in sorted(outer.unique()):
            train = frame[outer != f]
            inner = sm.folds(train, 3, "omega-inner", cfg["seed"])
            ids = sorted(inner.unique())
            solo = {k: E.Population(train[inner == k], cfg) for k in ids}
            for i in ids:
                j, k = [x for x in ids if x != i]
                jk = train[inner != i]
                pop = E.Population(jk, cfg)
                recs = R.session_records(pop, train[inner == i])
                vb = veff_from(resid_insample(pop, jk), jk.video)
                ra = pd.concat([solo[k].residualize(train[inner == j])[0], solo[j].residualize(train[inner == k])[0]])
                va = veff_from(ra, train.loc[ra.index, "video"])
                res["B"] += rows_for(recs, vb, int(f))
                res["A"] += rows_for(recs, va, int(f))
    doc = {"amendment": "AMENDMENT_2.md", "amendment_sha256": hashlib.sha256(
        (R.HERE / "AMENDMENT_2.md").read_bytes()).hexdigest(), "cache_sha256": R.CACHE_SHA256}
    for name, rows in res.items():
        g = np.array([r["group"] for r in rows])
        base = np.array([r["M18@5"] for r in rows])
        pm = {a: float(np.mean([r[a] for r in rows])) for a in ("M18@5", "M18V", "ORACLE_CONST", "ORACLE_VIDEO_CONST")}
        hv = R.boot(base - np.array([r["M18V"] for r in rows]), base, g)
        hvc = R.boot(base - np.array([r["ORACLE_VIDEO_CONST"] for r in rows]), base, g)
        cov = sum(r["covered"] for r in rows) / sum(r["queries"] for r in rows)
        if hv["rel_gain"] >= 0.01 and hv["mean_diff_ci95"][0] > 0:
            read = "stimulus_lever_live"
        elif hv["rel_gain_ci95"][1] < 0.01:
            read = "no_deployable_stimulus_headroom_1pct"
        else:
            read = "inconclusive"
        doc["V_" + name] = {"population_mean": pm, "H_video": hv, "H_video_const": hvc,
                            "query_video_coverage": cov, "entries": len(rows), "reading": read}
    doc["primary"] = "V_B"
    doc["seconds"] = round(time.perf_counter() - t0, 1)
    out = R.HERE / "VIDEO_DIAG.json"
    out.write_bytes((json.dumps(doc, indent=1, allow_nan=False) + "\n").encode("utf-8"))
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
