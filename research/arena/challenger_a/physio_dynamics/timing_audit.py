"""PHYSIO-DYNAMICS step 1: outcome-blind timing audit of pre-onset windows (annotations and metadata only).

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B timing_audit.py
Reads no signal sample and no rating value. Writes TIMING_AUDIT.json (aggregates only).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

import population as P
from population import X
from physiotrust.raw.guard import allowed_streams, open_reader

HERE = Path(__file__).resolve().parent


def main():
    recs, pop = P.recordings()
    types, before = collections.Counter(), collections.Counter()
    gaps, cohorts = [], collections.Counter()
    for r in recs:
        pid, day = r.trials[0]["participant_id"], r.trials[0]["day"]
        cohorts[r.trials[0]["cohort"]] += 1
        m = json.loads(r.metadata.read_text(encoding="utf-8-sig"))
        events = X.metadata_events(m, pid, day, P.CFG)
        origin = float(m["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"])
        mev = sorted((float(x["onset_s"]) - origin, float(x.get("duration") or 0), x["trial_type"]) for x in m["events"])
        for _, _, ty in mev:
            types[ty] += 1
        streams = allowed_streams(json.loads(r.bdf.with_suffix(".record_map").read_text(encoding="utf-8-sig"))["stream_map"])
        with open_reader(r.bdf, streams) as reader:
            t, _, codes = reader.readAnnotations()
            windows = X.placements(reader, {x["marker"]: x["end_marker"] for x in r.trials})
        t = np.asarray(t, float)
        ends = sorted(w[1] for w in windows.values())
        for marker, (onset, end) in windows.items():
            if marker not in events:
                continue
            prev_end = max([e for e in ends if e <= onset], default=0.0)
            prior_ann = t[t < onset - 1e-6]
            last_ann = prior_ann.max() if prior_ann.size else 0.0
            prior = [(o, d, ty) for o, d, ty in mev if o < onset - 0.5]
            last_meta_end = max([o + d for o, d, _ in prior], default=0.0)
            if prior:
                before[prior[-1][2]] += 1
            gaps.append({"to_prev_video_end": onset - prev_end, "to_last_annotation": onset - last_ann,
                         "to_last_metadata_event_end": onset - last_meta_end,
                         "clean_gap": onset - max(prev_end, last_ann, last_meta_end),
                         "order": events[marker][2]})
    out = {"population": pop, "cohorts": dict(cohorts), "trials": len(gaps), "metadata_event_types": dict(types),
           "metadata_event_type_before_onset": dict(before)}
    for k in ("to_prev_video_end", "to_last_annotation", "to_last_metadata_event_end", "clean_gap"):
        v = np.array([g[k] for g in gaps])
        out[k] = {"q05_q25_q50_q75_q95": [round(float(np.quantile(v, q)), 3) for q in (.05, .25, .5, .75, .95)],
                  **{f"share_ge_{w}s": round(float((v >= w).mean()), 4) for w in (2, 4, 6, 8, 10)}}
    (HERE / "TIMING_AUDIT.json").write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "population"}, indent=1, default=str))
    print("eligible_recordings", pop["eligible_recordings"])


if __name__ == "__main__":
    main()
