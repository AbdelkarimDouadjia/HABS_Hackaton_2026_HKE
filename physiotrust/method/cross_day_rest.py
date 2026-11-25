# Generated from research/h100/cross_day_rest.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""Cross-visit rest inputs for the M15-M17 mechanism arms (see CROSS_DAY_REST_FREEZE.md).

Only pre-video rest features of whole recordings are read; no outcome, rating or quality value is touched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ratings import fraction
from .robust_rest_eb import MATCHED_LEVEL_SPECS, REST_FEATURE_COLS, rest_value_from

MATCHED_COLS = tuple(sorted(set(MATCHED_LEVEL_SPECS.values())))


def session_rest_table(rows: pd.DataFrame) -> dict:
    """(participant_id, day) -> {rest column: value} for every recording in `rows` (rest is constant per recording)."""
    table = {}
    for (pid, day), s in rows.groupby(["participant_id", "day"], sort=True):
        table[(str(pid), float(day))] = {c: rest_value_from(s, c) for c in REST_FEATURE_COLS}
    return table


def complete(rest: dict | None) -> bool:
    return rest is not None and all(np.isfinite(rest.get(c, np.nan)) for c in MATCHED_COLS)


def previous_visit(table: dict, pid: str, day: float) -> dict | None:
    """Rest of the same participant's most recent earlier day, or None."""
    earlier = [d for (p, d) in table if p == pid and d < day]
    return table[(pid, max(earlier))] if earlier else None


def donor_map(table: dict, seed) -> dict:
    """Deterministic other-person donor for every session with complete matched rest (cyclic, different participant)."""
    keys = sorted((k for k, v in table.items() if complete(v)),
                  key=lambda k: (fraction(k[0], seed, "cross-day-donor"), k[0], k[1]))
    out = {}
    for i, key in enumerate(keys):
        for step in range(1, len(keys)):
            cand = keys[(i + step) % len(keys)]
            if cand[0] != key[0]:
                out[key] = cand
                break
    return out
