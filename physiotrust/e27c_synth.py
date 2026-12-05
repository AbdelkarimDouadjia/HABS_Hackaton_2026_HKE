"""Synthetic frames for E27C software validation only. No HABS evidential weight.

The frames build on e24c_synth.make: shared stimulus, personal theme taste and noise. Each adds E27C row
features with realistic short-window metadata: windows of about 10 s, with per-modality validity at roughly the
outcome-blind audit rates.

Regimes for the individual latent deviation dev = (L - mu), standardised:

| Regime | Where dev is planted |
|---|---|
| null | nowhere (person offsets and noise only) |
| static | the order-free summaries only (S, O and P all carry it) |
| distribution | the *maximum* EDA bin of a clip, at a random bin position. The sorted representation (O) sees it at a fixed slot; chronology carries nothing. |
| temporal | a zero-mean monotone EDA bin pattern whose *sign* follows dev. A permutation-symmetric (sorted) view loses the sign; P keeps it. |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import e24c_synth as S24
from . import e27c_samehorizon as E

PATTERN = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) / np.sqrt(10.0)


def make(regime: str = "null", *, n_people: int = 60, n_themes: int = 20, seed: int = 0, kappa: float = 1.0,
         taste_sd: float = 0.4, noise: float = 0.6, eda_valid: float = 0.82, ecg_valid: float = 0.98,
         rsp_valid: float = 1.0, short_share: float = 0.05) -> pd.DataFrame:
    f = S24.make(n_people=n_people, n_themes=n_themes, seed=seed, taste_sd=taste_sd, noise=noise)
    rng = np.random.default_rng([seed, 27])
    n = len(f)
    person = f.pid.map({p: rng.normal(0, 1) for p in f.pid.unique()}).to_numpy(float)
    dev = (f.L - f.mu).to_numpy(float)
    dev = (dev - dev.mean()) / dev.std()
    f["order"] = f.pos.astype(float)
    win = np.where(rng.random(n) < short_share, rng.uniform(7.0, 9.4, n), np.minimum(10.0, rng.normal(10.2, .05, n)))
    f["e27_window_seconds"] = win
    for c in E.STATIC_COLS:
        f[c] = person + rng.normal(0, 1, n)
    for g in E.BIN_GROUPS:
        for c in g:
            f[c] = 0.5 * person + rng.normal(0, 1, n)
    if regime == "static":
        for c in E.STATIC_COLS:
            f[c] += kappa * dev
    elif regime == "distribution":
        slot = rng.integers(0, E.N_EDA_BINS, n)
        lvl = f[E.EDA_LVL].to_numpy(float)
        lvl[np.arange(n), slot] = np.max(lvl, axis=1) + 1.0 + kappa * dev
        f[E.EDA_LVL] = lvl
    elif regime == "temporal":
        for k, c in enumerate(E.EDA_LVL):
            f[c] += kappa * PATTERN[k] * dev
        for k, c in enumerate(E.EDA_DRV):
            f[c] += kappa * PATTERN[k] * dev
    elif regime != "null":
        raise ValueError(regime)
    long = win >= E.MIN_TEMPORAL_S
    f["e27_eda_valid"] = ((rng.random(n) < eda_valid) & long).astype(float)
    f["e27_ecg_valid"] = ((rng.random(n) < ecg_valid) & long).astype(float)
    f["e27_rsp_valid"] = ((rng.random(n) < rsp_valid) & (win >= E.MIN_STATIC_S)).astype(float)
    for k, block in (("eda", E.EDA_BLOCK), ("ecg", E.ECG_BLOCK), ("rsp", E.RSP_BLOCK)):
        f.loc[f[f"e27_{k}_valid"] == 0, block] = np.nan
    return f
