"""Synthetic frames for E28C software validation only. No HABS evidential weight.

Built on `e27c_synth.make`. One extra regime makes the *value* of physiology depend on observable signal quality,
so that a selective evidence-use policy can beat both T_ONLY and P_ALWAYS:

| Regime | Construction |
|---|---|
| null, static, temporal | `e27c_synth.make` unchanged |
| quality_hetero | the static HR and respiration summaries carry +kappa*dev on rows with valid EDA and ECG, and -1.5*kappa*dev on the other rows. A pooled linear model learns a positive net coefficient, so P helps on complete-quality pairs and hurts elsewhere. |
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import e27c_synth as S27


def make(regime: str = "null", *, n_people: int = 60, seed: int = 0, kappa: float = 0.6, **kw) -> pd.DataFrame:
    if regime != "quality_hetero":
        return S27.make(regime, n_people=n_people, seed=seed, kappa=kappa, **kw)
    f = S27.make("null", n_people=n_people, seed=seed, kappa=kappa, **kw)
    dev = (f.L - f.mu).to_numpy(float)
    dev = (dev - dev.mean()) / dev.std()
    good = (f.e27_eda_valid.to_numpy(float) > 0) & (f.e27_ecg_valid.to_numpy(float) > 0)
    s = np.where(good, 1.0, -1.5)
    for c in ("e27_hr_median", "e27_rsp_excursion"):
        f[c] = f[c] + kappa * s * dev   # NaN (invalid block) stays NaN
    return f
