"""PHYSIO-DYNAMICS step 2: extract day-1 clip features (unchanged mounted pipeline, cloud.measure) plus guarded
pre-onset features, for the local non-C1 population. Writes a private local cache outside Git (participant-level).

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B extract_day1.py [--limit N]

Pre-onset window (frozen from TIMING_AUDIT.json before any signal was read): [onset - 6 s, onset).
EDA reads [onset - 8 s, onset) because its feature function uses a 2-s lead, as the clip extractor does.
A window is used only if (a) it lies inside the recording, (b) the previous labelled video ended at or before the
window start, (c) no BDF annotation and no metadata event (start or end) falls inside the window. Eye streams are
never opened (guarded reader).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import population as P
from population import X

from physiotrust import cloud, engine as E
from physiotrust.raw import definitions as d, duration_physiology as sig, guard
from physiotrust.raw.guard import allowed_streams, eeg_block, open_reader

HERE = Path(__file__).resolve().parent
W = 6.0
EDA_LEAD = 2.0
PRIVATE = Path("F:/HABS_Competition_Sprint_2026/arena-claude-private")
CACHE = PRIVATE / "physio_dynamics_day1_cache.pkl"
PRE_COLS = {"EEG": d.E_COLS, "ECG": d.ECG_COLS, "EDA": d.G_COLS, "Respiration": d.RESP_COLS}


def preonset(rec, cfg):
    trials = rec.trials
    pid, day = trials[0]["participant_id"], trials[0]["day"]
    meta = json.loads(rec.metadata.read_text(encoding="utf-8-sig"))
    events = X.metadata_events(meta, pid, day, cfg)
    origin = float(meta["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"])
    marks = []
    for x in meta["events"]:
        o = float(x["onset_s"]) - origin
        marks += [o, o + float(x.get("duration") or 0)]
    marks = np.asarray(marks)
    streams = allowed_streams(json.loads(rec.bdf.with_suffix(".record_map").read_text(encoding="utf-8-sig"))["stream_map"])
    out, counts = [], Counter()
    with open_reader(rec.bdf, streams) as reader:
        labels = reader.getSignalLabels()
        eeg = X.indices(streams["eeg"])
        fs = float(reader.getSampleFrequency(eeg[0]))
        n = int(reader.getNSamples()[eeg[0]])
        names = [labels[k] for k in eeg]
        signals = {}
        for key, label in (("ECG", "ecg"), ("EDA", "gsr"), ("Respiration", "resp")):
            if label not in streams:
                continue
            ch, = X.indices(streams[label])
            unit = reader.getPhysicalDimension(ch)
            rate = float(reader.getSampleFrequency(ch))
            signals[key] = (ch, rate, min(int(reader.getNSamples()[ch]), round(n / fs * rate)),
                            1000. if key == "ECG" and unit == "mV" else 1.)

        def window(key, start, duration):
            ch, rate, count, factor = signals[key]
            first, length = round(start * rate), round(duration * rate)
            if first < 0 or first + length > count:
                return None, rate
            return reader.readSignal(ch, first, length) * factor, rate

        windows = X.placements(reader, {x["marker"]: x["end_marker"] for x in trials})
        ann, _, _ = reader.readAnnotations()
        ann = np.asarray(ann, float)
        ends = sorted(w[1] for w in windows.values())
        with eeg_block(reader, eeg, names) as raw:
            for trial in trials:
                m = trial["marker"]
                if m not in windows or m not in events:
                    counts["missing"] += 1
                    continue
                onset, _ = windows[m]
                prev_end = max([e for e in ends if e <= onset], default=-1.0)
                row = {"participant_id": pid, "day": day, "marker": m,
                       "pre_gap_s": float(onset - max(prev_end, ann[ann < onset - 1e-6].max(initial=0.0)))}
                for mod, lead in (("EEG", 0.0), ("ECG", 0.0), ("EDA", EDA_LEAD), ("Respiration", 0.0)):
                    a = onset - W - lead
                    inside = ((ann > a) & (ann < onset - 1e-6)).any() or ((marks > a) & (marks < onset - 1e-6)).any()
                    ok = a >= 0 and prev_end <= a and not inside
                    vals, q = np.full(len(PRE_COLS[mod]), np.nan), 0.0
                    if ok and mod == "EEG":
                        first = round(a * fs)
                        vals, q = sig.eeg(raw.get_data(picks=names, start=first, stop=first + round(W * fs), units="uV"),
                                          names, fs, W)
                    elif ok and mod in signals:
                        y, rate = window(mod, a, W + lead)
                        if y is not None:
                            vals, q = {"ECG": sig.ecg, "EDA": sig.eda, "Respiration": sig.respiration}[mod](y, rate, W)
                    counts[f"{mod}_{'eligible' if ok else 'guard_refused'}"] += 1
                    row[f"q_pre_{mod}"] = float(q)
                    row.update({f"pre_{c}": float(v) for c, v in zip(PRE_COLS[mod], vals, strict=True)})
                out.append(row)
    return out, counts


def task(rec):
    cfg = cloud.config()
    t0 = time.perf_counter()
    rows, counts, _ = cloud.measure(rec, cfg)
    guard.reset_violations()
    try:
        pre, pc = preonset(rec, cfg)
    except Exception as e:  # noqa: BLE001  (type only; messages can contain paths)
        pre, pc = [], Counter({"preonset_error_" + type(e).__name__: 1})
    pc["pre_eye_access_violations"] = guard.violations()
    return rows, dict(counts), pre, dict(pc), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    recs, pop = P.recordings()
    recs = sorted(recs, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    if a.limit:
        recs = recs[:a.limit]
    t0 = time.perf_counter()
    rows, pre, counts, secs = [], [], Counter(), []
    with get_context("spawn").Pool(a.workers) as pool:
        for r, c, p, pc, s in pool.imap_unordered(task, recs):
            rows += r
            pre += p
            counts.update(c)
            counts.update(pc)
            secs.append(s)
            print(f"{len(secs)}/{len(recs)} {s:.1f}s", flush=True)
    import pandas as pd
    frame = pd.DataFrame(rows)
    pref = pd.DataFrame(pre)
    PRIVATE.mkdir(exist_ok=True)
    blob = pickle.dumps({"clip": frame, "pre": pref}, protocol=5)
    if not a.limit:
        CACHE.write_bytes(blob)
    receipt = {"recordings": len(recs), "clip_rows": len(frame), "pre_rows": len(pref),
               "counts": {k: int(v) for k, v in counts.items()}, "cache_sha256": hashlib.sha256(blob).hexdigest(),
               "wall_seconds": round(time.perf_counter() - t0, 1), "workers": a.workers,
               "session_seconds_q50_q95": [float(np.quantile(secs, .5)), float(np.quantile(secs, .95))],
               "window_s": W, "eda_lead_s": EDA_LEAD, "limit": a.limit,
               "extract_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (HERE / ("EXTRACT_RECEIPT.json" if not a.limit else "EXTRACT_SMOKE.json")).write_text(
        json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "counts"}, indent=1))
    print(json.dumps(receipt["counts"], indent=1)[:2500])


if __name__ == "__main__":
    main()
