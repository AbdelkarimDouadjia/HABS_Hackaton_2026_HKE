"""E25C deterministic synthetic fixtures (software / mathematical validation only; never evidence about HABS).

Latent L_iv = mu_v + gamma_i[theme_v] + drift_i * t + eps / c_i   with person consistency c_i > 0.
Observed R = f_is(L) with f_is strictly increasing per session (affine / nonlinear), optional quantization (ties).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make(n_people: int = 50, n_themes: int = 20, per_theme: int = 3, *, seed: int = 0, scale: bool = False,
         nonlinear: bool = False, taste_sd: float = 0.0, consistency_sd: float = 0.0, drift_sd: float = 0.0,
         missing: float = 0.0, quantize: float | None = None, noise: float = 0.7, n_folds: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nv = n_themes * per_theme
    theme = np.repeat(np.arange(n_themes), per_theme)
    mu = rng.normal(0, 0.8, n_themes)[theme] + rng.normal(0, 0.5, nv)
    rows = []
    for i in range(n_people):
        gam = rng.normal(0, taste_sd, n_themes) if taste_sd > 0 else np.zeros(n_themes)
        cons = float(np.exp(rng.normal(0, consistency_sd))) if consistency_sd > 0 else 1.0
        drift = rng.normal(0, drift_sd)
        order = rng.permutation(nv)
        keep = order[rng.random(nv) >= missing] if missing > 0 else order
        t = np.arange(len(keep)) / 10.0
        L = mu[keep] + gam[theme[keep]] + drift * t + rng.normal(0, noise, len(keep)) / cons
        if scale:
            L = rng.normal(0, 2) + float(np.exp(rng.normal(0, 0.7))) * L
        if nonlinear:
            k = float(np.exp(rng.normal(0, 0.5)))
            L = np.tanh(k * L / 2) * 4 + 0.1 * L
        if quantize:
            L = np.round(L / quantize) * quantize
        for p_, (v, r) in enumerate(zip(keep, L)):
            rows.append({"pid": f"s{i:03d}", "day": 1, "pos": p_, "video": f"v{v:03d}", "theme": f"t{theme[v]:02d}",
                         "r": float(r), "fold": i % n_folds})
    return pd.DataFrame(rows)


def monotone_transform(f: pd.DataFrame, seed: int, sessions: str = "all", fold: int | None = None) -> pd.DataFrame:
    """Arbitrary strictly increasing per-session transform (random positive-slope piecewise-linear map composed with
    exp/cubic), applied to all sessions or to one fold's sessions only."""
    rng = np.random.default_rng(seed)
    g = f.copy()
    for (pid, day), ix in g.groupby(["pid", "day"]).groups.items():
        if fold is not None and int(g.loc[ix, "fold"].iloc[0]) != fold:
            continue
        r = g.loc[ix, "r"].to_numpy(float)
        knots = np.sort(np.unique(np.r_[r.min() - 1, r.max() + 1, rng.uniform(r.min(), r.max(), 5)]))
        vals = np.cumsum(rng.uniform(0.05, 3.0, len(knots)))
        y = np.interp(r, knots, vals)
        kind = rng.integers(0, 3)
        y = np.exp(y / vals.max() * 3) if kind == 0 else (y ** 3 + y if kind == 1 else 7 * y - 100)
        g.loc[ix, "r"] = y
    return g
