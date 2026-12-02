"""ATLAS II: descriptor-and-availability feasibility audit for a retrospective physiological design experiment.

**What is read (no physiological target values, no eye data):**

- **From the local restricted cohort-2 and cohort-3 feature archives:** participant, day, video, theme, status,
  exposure, and per-target *availability* (non-missing counts only).
- **Not read:** pupil columns. They are eye data, excluded by policy, and never loaded.

**Descriptor:** the participant-balanced mean arousal rating per video from cohort 2–5 raters, **excluding every
participant in the audited archives** (participant-disjoint), z-scored (ddof = 1).

**Pre-declared go / no-go rule** (written before computing): under the homoscedastic fixed-effect model,
SE(within-theme slope)/sigma = 1/sqrt(I). A designed-vs-baseline physiological comparison is scientifically
meaningful only if the median session's achievable within-theme information at the full recorded session reaches
I >= 4 (SE/sigma <= 0.5). Otherwise any physiological difference between designs would be dominated by noise.

    python -B -m physiotrust.design.availability_audit --labels L --archive A1 --archive A2 --out OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust.design import catalog_design as CD

TARGETS = ("clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative", "clean_2_2_change", "heart_rate_change",
           "rr_mad", "eda_rise", "eda_late_change", "resp_log_amplitude", "resp_late_amp_ratio")
META = ("participant_id", "day", "video", "canonical_video", "theme", "status", "cohort")
GO_INFORMATION = 4.0


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def disjoint_descriptor(labels: Path, exclude: set[str]) -> pd.Series:
    f = pd.read_csv(labels, usecols=["cohort", "participant_id", "video", "video_theme", "rating_arousal", "day"])
    f["rating_arousal"] = pd.to_numeric(f.rating_arousal, errors="coerce")
    f["pid"] = f.participant_id.astype(str)
    f = f[f.cohort.isin([2, 3, 4, 5]) & f.video_theme.astype(str).ne("testsubject") & ~f.pid.isin(exclude)]
    f = f.dropna(subset=["rating_arousal", "video"])
    m = f.groupby(["video", "pid"]).rating_arousal.mean().groupby("video").mean()
    return (m - m.mean()) / m.std()


QUALITY = {"clean_0_1_relative": "clean_eeg_quality", "clean_2_2_relative": "clean_eeg_quality",
           "clean_1_3_relative": "clean_eeg_quality", "clean_2_2_change": "clean_eeg_quality",
           "heart_rate_change": "ecg_quality", "rr_mad": "ecg_quality", "eda_rise": "clean_gsr_quality",
           "eda_late_change": "clean_gsr_quality", "resp_log_amplitude": "resp_quality", "resp_late_amp_ratio": "resp_quality"}


def audit(labels: Path, archives: list[Path]) -> dict:
    """CONVERGENCE contract.

    1. Read metadata columns only.
    2. Restrict to the authoritative allowlist (the pinned exclusion proof; see assignment_graph) before any target
       column is read.
    3. Read target and quality columns for allowlisted rows only, converting immediately to availability booleans
       (finite; finite and quality > 0). Missing columns are reported, not assumed.
    4. Canonical trial key (participant, day, start_marker): duplicates are dropped and counted. The first exposure
       is kept when an exposure column exists.

    The pre-declared go rule is unchanged."""
    from physiotrust.design.assignment_graph import load_allowlisted
    g, auth = load_allowlisted(labels)
    allow = set(g.pid)
    frames, missing_cols = [], {}
    for a in archives:
        cols = set(pd.read_csv(a, nrows=0).columns)
        meta = [c for c in META + ("start_marker", "observed_exposure") if c in cols]
        x = pd.read_csv(a, usecols=meta)
        x["pid"] = x.participant_id.astype(str)
        keep = x.pid.isin(allow) & x.cohort.ne(1)
        tq = [c for c in TARGETS if c in cols] + sorted({QUALITY[t] for t in TARGETS if t in cols and QUALITY[t] in cols})
        missing_cols[a.name] = sorted(set(TARGETS) - cols)
        y = pd.read_csv(a, usecols=tq).loc[keep.to_numpy()]  # targets read for allowlisted rows only
        x = x.loc[keep].reset_index(drop=True)
        y = y.reset_index(drop=True)
        for t in TARGETS:
            v = pd.to_numeric(y[t], errors="coerce") if t in y else pd.Series(np.nan, index=y.index)
            fin = np.isfinite(v.to_numpy(dtype=float))
            qc = QUALITY[t]
            qv = pd.to_numeric(y[qc], errors="coerce").to_numpy(dtype=float) if qc in y else np.full(len(y), np.nan)
            x[t] = fin
            x[f"{t}_qok"] = fin & np.isfinite(qv) & (qv > 0)
        x["source"] = a.name
        frames.append(x)
        del y
    d = pd.concat(frames, ignore_index=True)
    n0 = len(d)
    if "start_marker" in d:
        d = d.drop_duplicates(["pid", "day", "start_marker"])
    dup = n0 - len(d)
    if "observed_exposure" in d:
        d = d[pd.to_numeric(d.observed_exposure, errors="coerce").fillna(1).eq(1)]
    A = disjoint_descriptor(labels, set(d.pid))
    d["key"] = d.canonical_video.astype(str).where(d.canonical_video.astype(str).isin(A.index), d.video.astype(str))
    d["A"] = d.key.map(A)
    sessions = []
    for (pid, day), s_ in d.groupby(["pid", "day"]):
        ok = s_[s_.status.astype(str).str.lower().eq("ok") & s_.A.notna()].drop_duplicates("key")
        def info(mask):
            sub = ok[mask] if mask is not None else ok
            if len(sub) < 2:
                return 0.0
            return CD.information(CD.Catalog.make(sub.A.to_numpy(), sub.theme.astype(str).to_numpy()), range(len(sub)))
        row = {"cohort": int(s_.cohort.iloc[0]), "valid_distinct_clips": int(len(ok)),
               "themes_with_2plus": int((ok.groupby("theme").size() >= 2).sum()) if len(ok) else 0,
               "within_theme_information": info(None)}
        for t in TARGETS:
            row[f"info_{t}"] = info(ok[t].to_numpy(bool))
            row[f"info_q_{t}"] = info(ok[f"{t}_qok"].to_numpy(bool))
        sessions.append(row)
    S = pd.DataFrame(sessions)
    q = lambda x: [float(np.quantile(x, .1)), float(np.median(x)), float(np.quantile(x, .9))]
    return {
        "schema": "physiotrust.atlas2.availability_audit/2",
        "archives": [{"file": a.name, "sha256": _sha(a)} for a in archives], "labels_sha256": _sha(labels),
        "authorization": auth, "missing_target_columns": missing_cols, "duplicate_canonical_trials_dropped": int(dup),
        "people": int(d.pid.nunique()), "sessions": int(len(S)),
        "per_session_q10_median_q90": {k: q(S[k]) for k in ("valid_distinct_clips", "themes_with_2plus", "within_theme_information")},
        "per_target_information_median": {t: {"finite": float(S[f"info_{t}"].median()), "finite_and_quality": float(S[f"info_q_{t}"].median())} for t in TARGETS},
        "sessions_meeting_go_information": int((S.within_theme_information >= GO_INFORMATION).sum()),
        "go_rule": f"median full-session within-theme information >= {GO_INFORMATION} (SE/sigma <= 0.5); unchanged from ATLAS II",
        "go": bool(float(S.within_theme_information.median()) >= GO_INFORMATION),
        "scope": "one proposed individual within-theme design comparison; not a theorem about every physiological analysis",
        "exposure": "cohorts 2-3 were evaluated in E-series campaigns: any outcome analysis is retrospective development",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--archive", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = audit(a.labels, a.archive)
    a.out.write_text(json.dumps(r, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: r[k] for k in ("people", "sessions", "per_session_q10_median_q90", "sessions_meeting_go_information",
                                        "go", "duplicate_canonical_trials_dropped", "missing_target_columns")}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
