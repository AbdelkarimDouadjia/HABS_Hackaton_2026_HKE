"""Synthetic frames for E26C software validation only. They carry no HABS evidential weight.

These build on e24c_synth.make: shared stimulus, personal theme taste, drift and noise. They then add E24C static body
columns and E26C columns under one of three physiology regimes:

| Regime | What the physiology carries |
|---|---|
| `null` | person-level offsets and noise only |
| `temporal` | the trial's individual latent deviation (L - mu) planted in a zero-mean onset-locked bin pattern, so pooled features carry nothing |
| `pooled` | the same deviation planted only in pooled/static features, never in bin shape |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import e24c_synth as S24
from . import e26c_temporal as E

PATTERN = np.array([-1, -1, -1, 1, 1, 1]) / np.sqrt(6)


def make(regime: str = "null", *, n_people: int = 60, n_themes: int = 20, seed: int = 0, kappa: float = 1.0,
         taste_sd: float = 0.4, noise: float = 0.6, missing_phys: float = 0.0) -> pd.DataFrame:
    f = S24.make(n_people=n_people, n_themes=n_themes, seed=seed, taste_sd=taste_sd, noise=noise)
    rng = np.random.default_rng([seed, 26])
    n = len(f)
    person = f.pid.map({p: rng.normal(0, 1) for p in f.pid.unique()}).to_numpy(float)
    dev = (f.L - f.mu).to_numpy(float)
    dev = (dev - dev.mean()) / dev.std()
    f["order"] = f.pos.astype(float)
    f["e26_window_seconds"] = 30.0
    for c in E.STATIC_BODY + E.POOL_COLS:
        f[c] = person + rng.normal(0, 1, n)
    for k in E.BIN_KINDS:
        for i in range(E.N_BINS):
            f[f"e26_{k}_{i}"] = 0.5 * person + rng.normal(0, 1, n)
    if regime == "temporal":
        for k in E.BIN_KINDS:
            for i in range(E.N_BINS):
                f[f"e26_{k}_{i}"] += kappa * PATTERN[i] * dev
    elif regime == "pooled":
        for c in E.POOL_COLS + E.STATIC_BODY[:4]:
            f[c] += kappa * dev
    elif regime != "null":
        raise ValueError(regime)
    if missing_phys > 0:
        m = rng.random(n) < missing_phys
        f.loc[m, E.E26_COLS] = np.nan
    return f
