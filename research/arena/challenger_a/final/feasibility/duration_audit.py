"""E26C duration feasibility audit: outcome-blind and aggregate-only.

What it reads:
- BDF annotations (physical onset and end markers), through the existing guarded, eye-free reader.
- From the metadata sidecar, only `onset_s`, `duration_s`, `trial_type`, `marker_id` and `media_file`.
- The body channels ECG, GSR and Resp, within each trial crop only.

What it never reads: EEG data, eye streams, or the masked or C1-protected populations. No rating value enters a
computation. The pre-existing eligibility filter (`inventory(prospective=False)`, as in E24C) checks only that a
rating is present and lies in 1-9; this script drops the rating fields immediately after inventory.

Output: a single aggregate JSON with quantiles and counts. It contains no participant IDs, no per-trial rows and no
signal values.

The six duration notions:

| Code | Duration |
|---|---|
| A | nominal stimulus length (from the stimulus catalog, if available; not read here) |
| B | metadata-declared `duration_s` (source recorded) |
| C | physical onset-to-end annotation interval in the BDF |
| D | usable crop after the 0.05 s end guard: D26 = min(C - 0.05, 120) (E26C freeze); D20 = min(10, C - 0.05) (E20/E24C) |
| E | per-modality available duration inside the crop (channel length; EDA also needs 2 s pre-onset) |
| F | quality-valid duration: the existing static extractors (`duration_physiology.eda/ecg/respiration`) return quality > 0 on the D20 crop; beat and breath counts come from the same detectors |
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, find_peaks, resample_poly, sosfiltfilt

HERE = Path(__file__).resolve()
REPO = HERE.parents[5]
sys.path.insert(0, str(REPO))

from physiotrust.raw import cohort_filter as CF  # noqa: E402
from physiotrust.raw import duration_physiology as SIG  # noqa: E402
from physiotrust.raw import extract as X  # noqa: E402
from physiotrust.raw import guard as G  # noqa: E402

CFG = json.loads((REPO / "physiotrust/method/protocol.json").read_text(encoding="utf-8"))
END_GUARD = 0.05
QUERY_FROM = 10
THRESHOLDS = [4.0, 6.0, 8.0, 9.0, 9.5, 9.9, 9.95, 10.0, 12.0, 15.0, 20.0, 30.0]
Q = [0.0, 0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 1.0]
QN = ["min", "p01", "p05", "p10", "median", "p90", "p95", "max"]
BODY = (("ECG", "ecg"), ("EDA", "gsr"), ("Respiration", "resp"))


def beats(signal, fs, duration):
    """Valid RR intervals, from the same detector as duration_physiology.ecg. Counting only; no values leave."""
    n = round(duration * 250)
    if duration < 4 or len(signal) != round(duration * fs) or not np.isfinite(signal).all() or np.std(signal) < 1e-8:
        return 0, np.array([])
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(signal - np.median(signal), ratio.numerator, ratio.denominator, padtype="line")[:n]
    f = sosfiltfilt(butter(3, (5, 20), fs=250, btype="bandpass", output="sos"), x)
    env = np.convolve(f ** 2, np.ones(25) / 25, mode="same")
    pk, _ = find_peaks(env, distance=round(.33 * 250), prominence=.5 * np.std(env[125:-125]))
    pk = pk[(pk > 62) & (pk < n - 62)]
    pk = np.unique(np.asarray([p - 20 + np.argmax(abs(f[p - 20:p + 21])) for p in pk], dtype=int))
    rr = np.diff(pk) / 250
    good = (rr >= .33) & (rr <= 1.8)
    return int(good.sum()), (pk[1:][good] / 250.0)


def breaths(signal, fs, duration):
    """Breath peaks from the same detector as duration_physiology.respiration (counting only)."""
    s = np.asarray(signal, float)
    if duration < 6 or len(s) != round(duration * fs) or not np.isfinite(s).all() or np.std(s) < 1e-8:
        return -1
    n = round(duration * 20)
    ratio = Fraction(20 / fs).limit_denominator(10000)
    x = resample_poly(s - np.median(s), ratio.numerator, ratio.denominator, padtype="line")[:n]
    y = sosfiltfilt(butter(2, (.05, 1.), btype="bandpass", fs=20, output="sos"), detrend(x), padlen=min(100, n - 1))
    spread = max(float(np.quantile(y, .9) - np.quantile(y, .1)), 1e-8)
    pk, _ = find_peaks(y, distance=16, prominence=.25 * spread)
    return int(len(pk))


def audit_recording(rec):
    G.reset_violations()
    out = []
    status = Counter()
    trials = rec.trials
    pid, day = trials[0]["participant_id"], trials[0]["day"]
    meta = json.loads(rec.metadata.read_text(encoding="utf-8-sig"))
    events = X.metadata_events(meta, pid, day, CFG)
    declared = {int(e["marker_id"]): (float(e["duration_s"]), str(e.get("duration_source")))
                for e in meta["events"] if e.get("trial_type") == "emotion_video"}
    maps = json.loads(rec.bdf.with_suffix(".record_map").read_text(encoding="utf-8-sig"))
    streams = G.allowed_streams(maps["stream_map"])
    with G.open_reader(rec.bdf, streams) as reader:
        labels = reader.getSignalLabels()
        eeg = X.indices(streams["eeg"]) if "eeg" in streams else []
        fs = float(reader.getSampleFrequency(eeg[0]))
        n = int(reader.getNSamples()[eeg[0]])
        sig = {}
        for key, name in BODY:
            if name not in streams:
                continue
            ch, = X.indices(streams[name])
            if labels[ch].casefold() != name:
                continue
            rate = float(reader.getSampleFrequency(ch))
            factor = 1000. if key == "ECG" and reader.getPhysicalDimension(ch) == "mV" else 1.
            sig[key] = (ch, rate, min(int(reader.getNSamples()[ch]), round(n / fs * rate)), factor)

        def read(key, start, dur):
            ch, rate, count, factor = sig[key]
            a, ln = round(start * rate), round(dur * rate)
            if a < 0 or a + ln > count:
                return None, rate
            return reader.readSignal(ch, a, ln) * factor, rate

        windows = X.placements(reader, {x["marker"]: x["end_marker"] for x in trials})
        for t in trials:
            m = t["marker"]
            row = {"cohort": t["cohort"], "day": int(day), "theme": t["theme"], "sid": f"{pid}|{day}"}
            if m not in windows or m not in events:
                status["missing_marker_or_metadata_event"] += 1
                continue
            onset, end = windows[m]
            video, reported, order, _ = events[m]
            if video != t["video"]:
                status["video_join_mismatch"] += 1
                continue
            row["order"] = order
            row["B"], row["B_source"] = declared.get(m, (np.nan, "absent"))
            row["C"] = end - onset
            row["timing_residual"] = onset - reported
            row["timing_ok"] = bool(abs(onset - reported) <= CFG["timing_tolerance_seconds"])
            row["D26"] = min(row["C"] - END_GUARD, 120.0)
            row["D20"] = min(10.0, row["C"] - END_GUARD)
            rec_end = n / fs
            for key in ("ECG", "EDA", "Respiration"):
                if key not in sig:
                    row[f"E_{key}"] = 0.0
                    continue
                ch, rate, count, _ = sig[key]
                avail = max(0.0, min(count / rate, end - END_GUARD, rec_end) - onset)
                if key == "EDA" and onset - 2 < 0:
                    avail = 0.0
                row[f"E_{key}"] = min(avail, row["D26"])
            d = row["D20"]
            if not row["timing_ok"] or d < 4:
                status["not_aligned"] += 1
                row.update(F_ECG=False, F_EDA=False, F_Respiration=False, beats=0, breaths=-1)
                out.append(row)
                continue
            status["aligned"] += 1
            y, r = read("ECG", onset, d) if "ECG" in sig else (None, 0)
            row["F_ECG"] = bool(y is not None and SIG.ecg(y, r, d)[1] > 0)
            nb, times = beats(y, r, d) if y is not None else (0, np.array([]))
            row["beats"] = nb
            for k in (2, 3, 5, 6):
                e = np.linspace(0, d, k + 1)
                row[f"min_beats_bin{k}"] = int(min(((times >= e[i]) & (times < e[i + 1])).sum() for i in range(k))) if nb else 0
            y, r = read("EDA", onset - 2, d + 2) if "EDA" in sig else (None, 0)
            row["F_EDA"] = bool(y is not None and SIG.eda(y, r, d)[1] > 0)
            y, r = read("Respiration", onset, d) if "Respiration" in sig else (None, 0)
            row["F_Respiration"] = bool(y is not None and SIG.respiration(y, r, d)[1] > 0)
            row["breaths"] = breaths(y, r, d) if y is not None else -1
            out.append(row)
    return pid, out, dict(status), G.violations()


def qs(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), **{k: round(float(np.quantile(v, q)), 4) for k, q in zip(QN, Q)},
            "mean": round(float(v.mean()), 4)}


def balanced(groups, pred):
    """Per-group share of rows satisfying pred; summary across groups (each group weighted equally)."""
    shares = np.array([np.mean([pred(r) for r in rows]) for rows in groups.values() if rows])
    if not len(shares):
        return {"groups": 0}
    return {"groups": int(len(shares)), "mean_share": round(float(shares.mean()), 4),
            "min_share": round(float(shares.min()), 4), "p10_share": round(float(np.quantile(shares, .1)), 4),
            "groups_with_share_ge_0.5": int((shares >= .5).sum()), "groups_with_any": int((shares > 0).sum())}


def pair_support(sessions, ok):
    """Candidate pairs under the E24C rule (pos >= 10 by aligned order, different themes); ties not yet removed."""
    total = both = 0
    for rows in sessions.values():
        rows = sorted([r for r in rows if r.get("timing_ok") and r["D20"] >= CFG["minimum_window_seconds"]],
                      key=lambda r: r["order"])
        q = rows[QUERY_FROM:]
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if q[i]["theme"] != q[j]["theme"]:
                    total += 1
                    both += bool(ok(q[i]) and ok(q[j]))
    return {"candidate_pairs": total, "pairs_both_ok": both, "share": round(both / total, 4) if total else 0.0}


def main(root: Path, out: Path, workers: int = 8):
    t0 = time.perf_counter()
    excluded, evidence = CF.mounted_exclusions(root)
    recordings, inv, _ = X.inventory(root, excluded, prospective=False)
    for r in recordings:  # drop rating values immediately: the audit is outcome-blind
        for t in r.trials:
            for k in X.RATINGS:
                t.pop(k, None)
    with Pool(workers) as pool:
        results = pool.map(audit_recording, recordings, chunksize=1)
    rows, status, viol = [], Counter(), 0
    by_pid, by_sess = defaultdict(list), defaultdict(list)
    for pid, rr, st, v in results:
        status.update(st)
        viol += v
        for r in rr:
            rows.append(r)
            by_pid[pid].append(r)
            by_sess[r["sid"]].append(r)
    aligned = [r for r in rows if r.get("timing_ok") and r["D20"] >= 4]
    thr = {}
    for th in THRESHOLDS:
        thr[f"C_minus_guard_ge_{th}"] = int(sum(r["C"] - END_GUARD >= th for r in aligned))
    e26_ok = lambda r: r.get("timing_ok") and r["D26"] >= 12.0  # noqa: E731  E26C freeze: any E26C feature possible
    complete = lambda r: r.get("timing_ok") and r["F_ECG"] and r["F_EDA"] and r["F_Respiration"]  # noqa: E731
    report = {
        "audit": "e26_duration_feasibility/1",
        "outcome_blind": True,
        "data_root_role": "local organizer starter release (pinned non-C1 policy; table hashes verified by mounted_exclusions)",
        "cohort_policy_evidence": {k: v for k, v in evidence.items() if isinstance(v, (int, bool, str))},
        "inventory": {k: v for k, v in inv.items() if isinstance(v, (int, dict))},
        "recordings_audited": len(recordings),
        "status": dict(status),
        "eye_access_violations": int(viol),
        "B_declared_duration_s": qs([r["B"] for r in rows]),
        "B_sources": dict(Counter(r["B_source"] for r in rows)),
        "C_physical_annotation_s": qs([r["C"] for r in rows]),
        "C_minus_B_s": qs([r["C"] - r["B"] for r in rows]),
        "timing_residual_s": qs([r["timing_residual"] for r in rows]),
        "D26_e26c_crop_s": qs([r["D26"] for r in aligned]),
        "D20_static_crop_s": qs([r["D20"] for r in aligned]),
        "E_available_s": {k: qs([r[f"E_{k}"] for r in aligned]) for k in ("ECG", "EDA", "Respiration")},
        "F_quality_valid_share_on_D20": {k: round(float(np.mean([r[f"F_{k}"] for r in aligned])), 4)
                                         for k in ("ECG", "EDA", "Respiration")},
        "F_all_three_valid_share": round(float(np.mean([complete(r) for r in aligned])), 4),
        "beats_in_D20": qs([r["beats"] for r in aligned if r["F_ECG"]]),
        "min_beats_per_bin_on_valid_ECG": {f"bins_{k}": qs([r[f"min_beats_bin{k}"] for r in aligned if r["F_ECG"]])
                                           for k in (2, 3, 5, 6)},
        "share_valid_ECG_with_ge2_beats_every_bin": {
            f"bins_{k}": round(float(np.mean([r[f"min_beats_bin{k}"] >= 2 for r in aligned if r["F_ECG"]])), 4)
            for k in (2, 3, 5, 6)},
        "breath_peaks_in_D20": qs([r["breaths"] for r in aligned if r["breaths"] >= 0]),
        "aligned_trials": len(aligned),
        "count_by_threshold_on_C_minus_guard": thr,
        "e26c_freeze_eligible_trials (D26>=12)": int(sum(e26_ok(r) for r in rows)),
        "participant_balanced": {"e26c_freeze_D26_ge_12": balanced(by_pid, e26_ok),
                                 "all_three_modalities_valid_D20": balanced(by_pid, complete)},
        "session_balanced": {"e26c_freeze_D26_ge_12": balanced(by_sess, e26_ok),
                             "all_three_modalities_valid_D20": balanced(by_sess, complete)},
        "pair_support": {"e26c_freeze_D26_ge_12": pair_support(by_sess, e26_ok),
                         "all_three_modalities_valid_D20": pair_support(by_sess, complete)},
        "by_cohort_day": {f"cohort{c}_day{d}": {"aligned": int(len(g)), "C": qs([r["C"] for r in g]),
                                                "e26c_eligible": int(sum(e26_ok(r) for r in g)),
                                                "all_three_valid": int(sum(complete(r) for r in g))}
                          for (c, d), g in _group(aligned).items()},
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def _group(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["cohort"], r["day"])].append(r)
    return dict(sorted(g.items()))


if __name__ == "__main__":
    rep = main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    print(json.dumps({k: rep[k] for k in ("recordings_audited", "status", "eye_access_violations",
                                          "C_physical_annotation_s", "e26c_freeze_eligible_trials (D26>=12)")}, indent=1))
