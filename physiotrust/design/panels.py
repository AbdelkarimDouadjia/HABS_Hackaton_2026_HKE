"""ATLAS II: three-panel independent descriptor evaluation and robust design comparison (catalog only).

**Panels:** cohort 2–5 raters (cohort 1 and `testsubject` dropped in code) are partitioned at participant level into
three disjoint panels per replication. No participant is in two panels.

- **Panel A** selects designs.
- **Panels B and C** estimate the per-video descriptor independently.
- **Descriptor:** the participant-balanced mean arousal rating, on the **raw rating scale** (a common fixed scale;
  no per-panel standardization).

**Estimator:** I_cross(S) = sum over themes of sum_{i in S_t} (b_i - mean_t b)(c_i - mean_t c), that is
a_B^T P_S a_C.

- **Independent superpopulation samples (not this design):** if B and C were independent samples, then
  E[I_cross(S) | S] = mu^T P_S mu, with no squared-noise bias (as in cross-validated distance estimators).
- **What this design actually is (CONVERGENCE correction):** B and C are *complementary* random halves of the raters
  remaining after A, a fixed finite population of M complete vectors. Then Cov(mean_B, mean_C) = -S_R/M, so
  E[I_cross | S, A] = mu_R^T P_S mu_R - tr(P_S S_R)/M (verified by exact enumeration in `test_panels.py`).
  I_cross therefore *under*-estimates the remaining-population target.
- **With incomplete per-video assignment:** the off-diagonal terms involve co-rater covariances, and no exact
  correction is claimed. `bias_bound` gives D(S) = sum over themes of sum_v (P_S)_vv s²_v / N_v, using the B ∪ C
  raters of each video. If within-theme co-rater covariance is non-negative (participant effects), the bias
  magnitude is at most D(S), so the target lies in [I_cross, I_cross + D(S)]. That is an assumption, stated.
- **Negative values** are kept, never clipped.

**Robust designs:**

- **Uncertainty set:** per video, panel A's mean ± z·SE (z = 1), from A's raters only.
- **Robust value** of a within-theme subset: k · V_min, the minimum centered sum of squares over the boxes
  (`catalog_design.minimum_heterogeneity`).
- **Scope:** this is a conditional model-based robustness, **not** a simultaneous coverage certificate.

**Predeclared methods** (N = 50):

1. uniform;
2. random themes with A-extreme pair;
3. top-contrast (A);
4. exact optimum on A means;
5. robust top-contrast;
6. robust exact (DP over all 8 subsets per theme).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust.design import catalog_design as CD

METHODS = ("uniform", "random_theme_extreme_pair", "top_contrast", "exact_point", "robust_top_contrast", "robust_exact")


def load(labels: Path) -> pd.DataFrame:
    f = pd.read_csv(labels, usecols=["cohort", "participant_id", "video", "video_theme", "rating_arousal", "day"])
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f = f[f.cohort.isin([2, 3, 4, 5]) & f.video_theme.astype(str).ne("testsubject")].dropna(subset=["rating_arousal", "video"])
    assert not f.cohort.eq(1).any()
    f["pid"] = f.participant_id.astype(str)
    return f.groupby(["video", "pid"]).agg(r=("rating_arousal", "mean"), theme=("video_theme", "first")).reset_index()


def i_cross(b: np.ndarray, c: np.ndarray, themes: np.ndarray, sel) -> float:
    sel = np.asarray(sel, int)
    tot = 0.0
    for t in np.unique(themes[sel]):
        m = sel[themes[sel] == t]
        tot += float(((b[m] - b[m].mean()) * (c[m] - c[m].mean())).sum())
    return tot


def bias_bound(s2: np.ndarray, n: np.ndarray, themes: np.ndarray, sel) -> float:
    """Diagonal finite-population bias term D(S) = sum_t sum_{v in S_t} (1 - 1/k_t) s2_v / n_v (see module docstring)."""
    sel = np.asarray(sel, int)
    tot = 0.0
    for t in np.unique(themes[sel]):
        m = sel[themes[sel] == t]
        k = len(m)
        if k < 2:
            continue
        ok = n[m] > 1
        tot += float(((1 - 1 / k) * s2[m][ok] / n[m][ok]).sum())
    return tot


def validate_inputs(values: np.ndarray, themes: np.ndarray, keys, n: int) -> None:
    """Explicit failure states instead of silent estimand changes."""
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate canonical clip keys")
    if not np.isfinite(values).all():
        raise ValueError("non-finite descriptor values")
    if n % 2:
        raise ValueError("odd budget: pair-based comparators are defined for even budgets only")
    eligible = sum(c for c in np.unique(themes, return_counts=True)[1] if c >= 2)
    if n > eligible:
        raise ValueError(f"budget {n} exceeds clips in themes with >= 2 clips ({eligible})")
    if (np.unique(themes, return_counts=True)[1] >= 2).sum() < n // 2:
        raise ValueError("fewer eligible themes than budget/2")


def robust_value(mean: np.ndarray, se: np.ndarray, sub) -> float:
    sub = list(sub)
    if len(sub) < 2:
        return 0.0
    r = CD.minimum_heterogeneity(mean[sub] - se[sub], mean[sub] + se[sub])
    return len(sub) * r["v_min"]


def robust_exact(mean, se, themes, n) -> list[int]:
    groups = [np.flatnonzero(themes == u) for u in np.unique(themes)]
    NEG = -np.inf
    dp = np.full(n + 1, NEG)
    dp[0] = 0.0
    back = []
    for g in groups:
        opts = {0: (0.0, ())}
        for k in range(1, len(g) + 1):
            for sub in itertools.combinations(g.tolist(), k):
                v = robust_value(mean, se, sub)
                if k not in opts or v > opts[k][0]:
                    opts[k] = (v, sub)
        new = np.full(n + 1, NEG)
        arg = np.full(n + 1, -1)
        for b in range(n + 1):
            if dp[b] == NEG:
                continue
            for k, (v, _) in opts.items():
                if b + k <= n and dp[b] + v > new[b + k]:
                    new[b + k], arg[b + k] = dp[b] + v, k
        back.append((opts, arg))
        dp = new
    sel, b = [], n
    for opts, arg in reversed(back):
        k = int(arg[b])
        sel += list(opts[k][1])
        b -= k
    return sorted(sel)


def top_pairs(score_fn, themes, n) -> list[int]:
    best = []
    for u in np.unique(themes):
        g = np.flatnonzero(themes == u)
        if len(g) < 2:  # singleton themes cannot carry within-theme information
            continue
        pair = max(itertools.combinations(g.tolist(), 2), key=score_fn)
        best.append((score_fn(pair), pair))
    best.sort(key=lambda x: -x[0])
    return sorted(c for _, p in best[: n // 2] for c in p)


def run(labels: Path, reps: int = 200, n: int = 50, seed: int = 20261202, uniform_draws: int = 50) -> dict:
    pm = load(labels)
    videos = np.array(sorted(pm.video.unique()))
    themes = pm.groupby("video").theme.first().reindex(videos).astype(str).to_numpy()
    people = pm.pid.unique()
    rng = np.random.default_rng(seed)
    rows, missing = [], []
    for _ in range(reps):
        lab = dict(zip(rng.permutation(people), np.arange(len(people)) % 3))
        p = pm.pid.map(lab)
        stats = {k: pm[p == k].groupby("video").r.agg(["mean", "std", "count"]).reindex(videos) for k in range(3)}
        A, B, C = stats[0], stats[1], stats[2]
        okA = A["count"].fillna(0).to_numpy() >= 2
        okBC = (B["count"].fillna(0).to_numpy() >= 1) & (C["count"].fillna(0).to_numpy() >= 1)
        missing.append({"videos_without_2_A_raters": int((~okA).sum()), "videos_without_B_or_C_rater": int((~okBC).sum())})
        keep = okA & okBC  # designs may use only videos estimable in every panel (availability, not outcomes)
        idx = np.flatnonzero(keep)
        a = A["mean"].to_numpy()
        se = (A["std"] / np.sqrt(A["count"])).to_numpy()
        b, c = B["mean"].to_numpy(), C["mean"].to_numpy()
        th = themes[idx]
        ah, seh = a[idx], se[idx]
        validate_inputs(ah, th, videos[idx].tolist(), n)
        bc = pm[(p == 1) | (p == 2)].groupby("video").r.agg(["var", "count"]).reindex(videos)
        s2, nbc = bc["var"].fillna(0).to_numpy()[idx], bc["count"].fillna(0).to_numpy()[idx]
        cat = CD.Catalog.make(ah, th)
        sel = {
            "top_contrast": top_pairs(lambda pr: CD._ss(ah[list(pr)]), th, n),
            "exact_point": CD.solve_exact(cat, n, exact=True)["selection"],
            "robust_top_contrast": top_pairs(lambda pr: robust_value(ah, seh, pr), th, n),
            "robust_exact": robust_exact(ah, seh, th, n),
        }
        for m, s_ in sel.items():  # matched clip count for every comparator
            if len(s_) != n:
                raise RuntimeError(f"{m} selected {len(s_)} clips, expected {n}")
        row = {m: i_cross(b[idx], c[idx], th, s) for m, s in sel.items()}
        row.update({f"{m}_upper": row[m] + bias_bound(s2, nbc, th, s) for m, s in sel.items()})
        row["in_panel_A_exact_point"] = CD.information(cat, sel["exact_point"])  # noise-biased reference
        uni = [i_cross(b[idx], c[idx], th, rng.choice(len(idx), n, replace=False)) for _ in range(uniform_draws)]
        groups = [np.flatnonzero(th == u) for u in np.unique(th)]
        ext = []
        for _ in range(uniform_draws):
            s = []
            for gi in rng.choice(len(groups), n // 2, replace=False):
                g = groups[gi]
                s += list(max(itertools.combinations(g.tolist(), 2), key=lambda pr: CD._ss(ah[list(pr)])))
            ext.append(i_cross(b[idx], c[idx], th, s))
        row["uniform"], row["random_theme_extreme_pair"] = float(np.mean(uni)), float(np.mean(ext))
        row["jaccard_exact_vs_top"] = len(set(sel["exact_point"]) & set(sel["top_contrast"])) / len(set(sel["exact_point"]) | set(sel["top_contrast"]))
        rows.append(row)
    d = pd.DataFrame(rows)
    q = lambda x: {"mean": float(np.mean(x)), "q10": float(np.quantile(x, .1)), "median": float(np.median(x)),
                   "q90": float(np.quantile(x, .9)), "share_le_zero": float(np.mean(np.asarray(x) <= 0))}
    out = {"schema": "physiotrust.atlas2.independent_descriptor/2", "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
           "reps": reps, "budget": n, "panels": "3 disjoint participant panels per replication (random partition)",
           "scale": "raw arousal rating units (common fixed scale)",
           "i_cross_by_method": {m: q(d[m]) for m in METHODS},
           "in_panel_A_exact_point_noise_biased": q(d.in_panel_A_exact_point),
           "paired_vs_top_contrast": {m: q(d[m] - d.top_contrast) for m in METHODS if m != "top_contrast"},
           "finite_population_upper_end": {m: q(d[f"{m}_upper"]) for m in ("top_contrast", "exact_point", "robust_top_contrast", "robust_exact")},
           "paired_vs_top_contrast_upper_end": {m: q(d[f"{m}_upper"] - d.top_contrast_upper) for m in ("exact_point", "robust_top_contrast", "robust_exact")},
           "estimand": "remaining-population within-theme information given panel A; I_cross is its lower end, I_cross + D(S) "
                       "an upper end assuming non-negative within-theme co-rater covariance (complementary panels)",
           "jaccard_exact_vs_top_contrast": q(d.jaccard_exact_vs_top),
           "missingness_per_rep": {k: q([r[k] for r in missing]) for k in missing[0]},
           "reading": "replications share raters across partitions, so quantiles describe partition variability, not "
                      "independent confidence intervals"}
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    r = run(a.labels, reps=a.reps)
    a.out.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"i_cross_median": {m: round(v["median"], 4) for m, v in r["i_cross_by_method"].items()},
                      "paired_vs_top_median": {m: round(v["median"], 4) for m, v in r["paired_vs_top_contrast"].items()}}))
