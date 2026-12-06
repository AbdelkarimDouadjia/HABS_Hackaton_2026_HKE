"""Reference-integrity feasibility: do annotated 'artefact' metadata events touch the calibration clips?

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B integrity_feasibility.py
Outcome-blind: reads metadata events and BDF annotations only (no signal sample, no rating, no target). Same local
Day-1 non-C1 population as TIMING_AUDIT.json. Writes INTEGRITY_FEASIBILITY.json (aggregates only).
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


def overlap(a0, a1, b0, b1):
    """True when event [a0, a1] touches window [b0, b1]. Artefact events are point markers (duration 0), so this is a
    closed-interval test, not a positive-length overlap."""
    return a0 <= b1 and a1 >= b0


def main():
    recs, pop = P.recordings()
    dur, place = [], collections.Counter()
    sessions_with_support_artefact = {5: 0, 10: 0}
    support_windows = {5: 0, 10: 0}
    support_windows_hit = {5: 0, 10: 0}
    align = collections.Counter()  # time-base check: emotion_video metadata onsets should fall inside video windows
    for r in recs:
        pid, day = r.trials[0]["participant_id"], r.trials[0]["day"]
        m = json.loads(r.metadata.read_text(encoding="utf-8-sig"))
        events = X.metadata_events(m, pid, day, P.CFG)
        origin = float(m["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"])
        art = [(float(x["onset_s"]) - origin, float(x.get("duration") or 0)) for x in m["events"]
               if x["trial_type"] == "artefact"]
        streams = allowed_streams(json.loads(r.bdf.with_suffix(".record_map").read_text(encoding="utf-8-sig"))["stream_map"])
        with open_reader(r.bdf, streams) as reader:
            windows = X.placements(reader, {x["marker"]: x["end_marker"] for x in r.trials})
        vids = [(events[mk][2], on, end) for mk, (on, end) in windows.items() if mk in events]
        first = min((on for _, on, _ in vids), default=np.inf)
        for x in m["events"]:
            if x["trial_type"] == "emotion_video":
                o = float(x["onset_s"]) - origin
                align["inside" if any(on - 1.0 <= o <= end for _, on, end in vids) else "outside"] += 1
        for o, d in art:
            dur.append(d)
            hit = [order for order, on, end in vids if overlap(o, o + d, on, end)]
            if hit:
                place["inside_a_video_window"] += 1
                place["inside_support_order_le_5" if min(hit) <= 5 else
                      "inside_support_order_6_10" if min(hit) <= 10 else "inside_query_order_gt_10"] += 1
            elif o + d <= first:
                place["before_first_video"] += 1
            else:
                place["between_videos"] += 1
        for k in (5, 10):
            sup = [(on, end) for order, on, end in vids if order <= k]
            hits = sum(any(overlap(o, o + d, on, end) for o, d in art) for on, end in sup)
            support_windows[k] += len(sup)
            support_windows_hit[k] += hits
            sessions_with_support_artefact[k] += int(hits > 0)
    d = np.asarray(dur)
    out = {"recordings": pop["eligible_recordings"] if "eligible_recordings" in pop else len(recs),
           "artefact_events": int(d.size),
           "artefact_duration_s_q05_q50_q95": [round(float(np.quantile(d, q)), 2) for q in (.05, .5, .95)] if d.size else None,
           "artefact_event_placement": dict(place),
           "support_windows": support_windows, "support_windows_overlapping_an_artefact_event": support_windows_hit,
           "sessions_with_an_artefact_event_in_support": sessions_with_support_artefact,
           "time_base_check_emotion_video_onsets_within_1s_of_a_window": dict(align),
           "reads": "metadata events and BDF annotations only; no signal samples, ratings or targets"}
    (HERE / "INTEGRITY_FEASIBILITY.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
