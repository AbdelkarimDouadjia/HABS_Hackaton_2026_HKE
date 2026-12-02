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


def audit(labels: Path, archives: list[Path]) -> dict:
    frames = []
    for a in archives:
        cols = pd.read_csv(a, nrows=0).columns
        if any("pupil" in c for c in META + TARGETS):
            raise AssertionError("eye columns requested")
        use = [c for c in META if c in cols] + [c for c in TARGETS if c in cols]
        x = pd.read_csv(a, usecols=use)
        x[list(TARGETS)] = x[list(TARGETS)].notna()  # availability only: values discarded immediately
        x["source"] = a.name
        frames.append(x)
    d = pd.concat(frames, ignore_index=True)
    d["pid"] = d.participant_id.astype(str)
    if (d.cohort == 1).any():
        raise AssertionError("cohort 1 (protected) present")
    A = disjoint_descriptor(labels, set(d.pid))
    d["key"] = d.canonical_video.astype(str).where(d.canonical_video.astype(str).isin(A.index), d.video.astype(str))
    d["A"] = d.key.map(A)
    sessions = []
    for (pid, day), s in d.groupby(["pid", "day"]):
        ok = s[s.status.astype(str).str.lower().isin(["ok", "valid", "usable"]) & s.A.notna()].drop_duplicates("key")
        cat = CD.Catalog.make(ok.A.to_numpy(), ok.theme.astype(str).to_numpy()) if len(ok) else None
        info = CD.information(cat, range(len(ok))) if cat is not None else 0.0
        two = int((ok.groupby("theme").size() >= 2).sum()) if len(ok) else 0
        sessions.append({"cohort": int(s.cohort.iloc[0]), "day": int(day), "valid_distinct_clips": int(len(ok)),
                         "themes_with_2plus": two, "within_theme_information": info,
                         "slope_se_over_sigma": float(1 / np.sqrt(info)) if info > 0 else None,
                         "information_budget_20": CD.frontier(cat, [min(20, len(ok))])[min(20, len(ok))] if cat is not None and len(ok) >= 2 else 0.0,
                         **{f"avail_{t}": int(ok[t].sum()) for t in TARGETS}})
    S = pd.DataFrame(sessions)
    q = lambda x: [float(np.quantile(x, .1)), float(np.median(x)), float(np.quantile(x, .9))]
    go = float(S.within_theme_information.median()) >= GO_INFORMATION
    statuses = d.status.astype(str).value_counts().to_dict()
    return {
        "schema": "physiotrust.atlas2.availability_audit/1",
        "archives": [{"file": a.name, "sha256": _sha(a)} for a in archives], "labels_sha256": _sha(labels),
        "people": int(d.pid.nunique()), "sessions": int(len(S)), "by_cohort_people": d.drop_duplicates("pid").cohort.value_counts().to_dict(),
        "status_values": {str(k): int(v) for k, v in statuses.items()},
        "descriptor": "cohort 2-5 raters excluding all audited participants; participant-balanced; z ddof=1",
        "descriptor_coverage_of_rows": float(d.A.notna().mean()),
        "per_session_q10_median_q90": {k: q(S[k]) for k in ("valid_distinct_clips", "themes_with_2plus",
                                                              "within_theme_information", "information_budget_20")},
        "slope_se_over_sigma_median": float(1 / np.sqrt(S.within_theme_information.median())),
        "target_availability_median": {t: float(S[f"avail_{t}"].median()) for t in TARGETS},
        "sessions_meeting_go_information": int((S.within_theme_information >= GO_INFORMATION).sum()),
        "go_rule": f"median full-session within-theme information >= {GO_INFORMATION} (SE/sigma <= 0.5)",
        "go": go,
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
    print(json.dumps({k: r[k] for k in ("people", "sessions", "per_session_q10_median_q90", "slope_se_over_sigma_median",
                                        "sessions_meeting_go_information", "go", "status_values")}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
