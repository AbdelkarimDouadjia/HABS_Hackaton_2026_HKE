"""Synthetic four-modality cohort for demonstrations and tests. NOT participant data and NOT a model of HABS data.

Generative story (all parameters below are invented for the demo; none was estimated from HABS recordings):
  target = video effect + person level + order drift + person-specific noise
- Person levels are partly visible in the resting features (so rest priors can help).
- Person noise scales differ (so a session's own support residuals carry reliability information).
- A share of people lack EDA, and a few values are missing at random (so missing-coordinate handling is exercised).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import REST, TARGETS

SYNTHETIC_COHORT = "SYNTHETIC"
REST_SOURCE = {"rest_clean_0_1_relative": "clean_0_1_relative", "rest_clean_2_2_relative": "clean_2_2_relative",
               "rest_clean_1_3_relative": "clean_1_3_relative", "rest_rr_mad": "rr_mad",
               "rest_resp_log_amplitude": "resp_log_amplitude"}


def _person(rng, j_count):
    level = rng.normal(0.0, 1.0, j_count)
    noise = float(np.exp(rng.normal(0.0, 0.45)))
    return level, noise


def cohort(n_people=40, n_videos=60, clips=24, seed=20261125, id_prefix="syn"):
    """One Day-2 session per synthetic person; returns a training table with the engine's schema."""
    rng = np.random.default_rng(seed)
    themes = [f"theme_{i:02d}" for i in range(10)]
    video_theme = {f"video_{v:03d}": themes[v % len(themes)] for v in range(n_videos)}
    category = {t: ("A" if i % 2 else "B") for i, t in enumerate(themes)}
    vrng = np.random.default_rng(7)  # video effects fixed across calls, so separate cohorts share the same stimuli
    effect = {v: vrng.normal(0.0, 0.7, len(TARGETS)) for v in video_theme}
    rows = []
    for p in range(n_people):
        pid = f"{id_prefix}{p:03d}"
        level, noise = _person(rng, len(TARGETS))
        has_eda = rng.random() > 0.2
        videos = rng.choice(list(video_theme), size=clips, replace=False)
        t = 30.0
        rest = {c: np.nan for c in REST}
        for c, src in REST_SOURCE.items():
            rest[c] = 0.8 * level[TARGETS.index(src)] + rng.normal(0.0, 0.5)
        rest["rest_eda_std"] = float(np.exp(0.3 * level[TARGETS.index("eda_rise")] + rng.normal(0, 0.2)))
        for order, v in enumerate(videos, start=1):
            duration = 10.0
            y = effect[v] + level + 0.01 * order + noise * rng.normal(0.0, 0.8, len(TARGETS))
            row = {"participant_id": pid, "day": 2, "cohort": SYNTHETIC_COHORT, "order": float(order), "video": v,
                   "theme": video_theme[v], "category": category[video_theme[v]], "start_s": t,
                   "end_s": t + duration, "duration": duration, "exposure": 1.0}
            for j, name in enumerate(TARGETS):
                missing = (name.startswith("eda") and not has_eda) or rng.random() < 0.03
                row[name] = np.nan if missing else float(y[j])
            rows.append(row | rest)
            t += duration + 6.0
    return pd.DataFrame(rows)


def request_from(frame: pd.DataFrame, person: str, budget: int, queries=4) -> dict:
    """Turn one synthetic person's session into an engine request (support = first 10 clips; targets of queries
    are withheld). Used by the studio's demo cases; never applied to real participant data."""
    s = frame[frame.participant_id.eq(person)].sort_values("order")
    clip = lambda r: {f: (r[f] if f in ("video", "theme", "category") else float(r[f]))
                      for f in ("order", "video", "theme", "category", "start_s", "end_s", "duration", "exposure")}
    support = []
    for _, r in s[s.order.le(10)].iterrows():
        support.append(clip(r) | {"observed": {t: (None if pd.isna(r[t]) else float(r[t])) for t in TARGETS}})
    later = s[s.order.gt(10)].head(queries)
    first = s.iloc[0]
    return {"budget": budget, "cohort": SYNTHETIC_COHORT,
            "rest": {c: (None if pd.isna(first[c]) else float(first[c])) for c in REST},
            "support": support, "queries": [clip(r) for _, r in later.iterrows()]}
