"""Adversarial synthetic generators for E24C (software/mathematical validation only; no HABS evidential weight).

Latent model:  L_iv = mu_v + gamma_{i,theme(v)} + delta_i(t) + eps_iv,   rating = f_i(L_iv)
  mu_v      = theme mean + within-theme deviation (shared stimulus response)
  gamma     = planted individual theme preference (ordinal interaction)       -> Simulation C
  delta_i   = within-session random-walk drift                                -> Simulation D
  f_i       = a_i + b_i * L (affine scale; Sim A) or a strictly increasing nonlinear map (Sim B)
Physiology columns (Simulation E): person identity, person scale, or (positive control) person x theme.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make(n_people: int = 60, n_themes: int = 20, per_theme: int = 3, *, seed: int = 0, offset_sd: float = 1.0,
         scale_sd: float = 0.0, nonlinear: bool = False, taste_sd: float = 0.0, drift_sd: float = 0.0,
         noise: float = 0.6, missing: float = 0.0, phys: str | None = None, n_folds: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nv = n_themes * per_theme
    theme = np.repeat(np.arange(n_themes), per_theme)
    mu = rng.normal(0, 0.8, n_themes)[theme] + rng.normal(0, 0.5, nv)
    rows = []
    for i in range(n_people):
        a = rng.normal(0, offset_sd)
        b = float(np.exp(rng.normal(0, scale_sd)))
        gam = rng.normal(0, taste_sd, n_themes) if taste_sd > 0 else np.zeros(n_themes)
        order = rng.permutation(nv)
        keep = order[rng.random(nv) >= missing]
        drift = np.cumsum(rng.normal(0, drift_sd, len(keep))) if drift_sd > 0 else np.zeros(len(keep))
        pid_c = rng.normal(0, 1)
        for t, v in enumerate(keep):
            L = mu[v] + gam[theme[v]] + drift[t] + rng.normal(0, noise)
            r = 5 + 3 * np.tanh(b * (L - a) / 2) if nonlinear else 5 + a + b * L
            row = {"pid": f"p{i:03d}", "day": 1, "video": f"v{v:03d}", "theme": f"t{theme[v]:02d}", "pos": t,
                   "fold": i % n_folds, "r": float(r), "ctx_order": float(t), "ctx_day": 1.0, "L": L, "mu": mu[v],
                   "b_true": b}
            if phys == "identity":
                row.update({f"ph{k}": pid_c + rng.normal(0, 0.3) for k in range(4)})
            elif phys == "scale":
                row.update({f"ph{k}": b + rng.normal(0, 0.3) for k in range(4)})
            elif phys == "scale_x_stimulus":
                row.update({f"ph{k}": b * mu[v] + rng.normal(0, 0.3) for k in range(4)})
            elif phys == "interaction":
                row.update({f"ph{k}": gam[theme[v]] + rng.normal(0, 0.3) for k in range(4)})
            rows.append(row)
    return pd.DataFrame(rows)


PHYS = [f"ph{k}" for k in range(4)]
