"""E20 Stage 0 metadata gate, streaming pre-rating EEG microstate extractor, model ladder (T0-T3/T3_SURR), and crossed evaluator.

FREEZE_E20.md. Uses physiotrust/raw guardrails exclusively (zero eye streams read, zero Cohort 1 access).
Preserves non-bridged clean EEG segments, training-only participant-balanced microstate templates,
same-fold within-video concordance, and zero-self-pair crossed U-statistic bootstrap (Aronow-Samii-Assenova).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import math
from pathlib import Path
import re
import time
import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import e20_surrogate as SURR
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import duration_physiology as DP
from .raw import guard as G

TARGETS_FS = 250
N_MICROSTATES = 4
DEFAULT_N_SURROGATES = 39
MIN_CLEAN_SEG_SECONDS = 2
MIN_TRIPLE_SUPPORT = 8
MAX_PEAKS_PER_PID = 200
PRACTICAL_MARGIN = 0.01  # frozen primary margin: mean Delta C >= 0.01


# =========================================================================
# Stage 0: Authoritative Mounted Metadata Gate (before opening outcomes)
# =========================================================================
def inventory_metadata_only(
    root: Path,
    excluded_ids: frozenset[str] = frozenset(),
) -> tuple[list[X.Recording], dict[str, Any], Counter[str]]:
    """Discover E20 recordings strictly from markers, IDs, paths, and non-outcome columns without parsing ratings."""
    counts: Counter[str] = Counter()
    with (root / "markers.csv").open(encoding="utf-8-sig", newline="") as handle:
        marker_categories = {
            (int(row["Start Marker"]), int(row["End Marker"])): row["Emotion or task"].strip().casefold()
            for row in csv.DictReader(handle)
        }
    rows: list[dict[str, Any]] = []
    masked: set[str] = set()
    reserved: set[tuple[str, int]] = set()
    with (root / "labels_train.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            counts["all_label_rows"] += 1
            pid = (row["participant_id"] or "").strip()
            if pid in excluded_ids:
                counts["reserved_label_rows_excluded"] += 1
                try:
                    day_val = float(row["day"])
                    if day_val.is_integer() and day_val > 0:
                        reserved.add((pid, int(day_val)))
                except (TypeError, ValueError):
                    pass
                continue
            # String-only sentinel check on rating/cohort/label columns — never float() outcome columns before Stage 0
            if any(str(row[k]).strip().upper() == "TESTSUBJECT" for k in (*X.RATINGS, "cohort", "final_emotion_label")):
                masked.add(pid)
                counts["excluded_masked_rows"] += 1
                continue
            try:
                day_number = float(row["day"])
                start = int(row["start_marker"])
                end = int(row["end_marker"])
            except (TypeError, ValueError):
                counts["invalid_labels_or_day_marker"] += 1
                continue
            video = X.canonical(row["video"])
            theme = row["video_theme"].strip().casefold()
            if not re.fullmatch(r"P[0-9]+", pid) or not day_number.is_integer() or day_number < 1 or not video:
                counts["invalid_labels_or_day_marker"] += 1
                continue
            category = marker_categories.get((start, end))
            if category is None:
                counts["unknown_marker_category"] += 1
                continue
            rows.append({
                "category": category,
                "participant_id": pid,
                "day": int(day_number),
                "marker": start,
                "end_marker": end,
                "video": video,
                "theme": theme,
                "cohort": row["cohort"].strip(),
                "rating_arousal": None,
                "rating_valence": None,
            })

    retained = [r for r in rows if r["participant_id"] not in masked]
    counts["excluded_mixed_masked_id_rows"] = len(rows) - len(retained)
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    seen_markers: set[tuple[str, int, int]] = set()
    for r in retained:
        key = (r["participant_id"], r["day"])
        mkey = (*key, r["marker"])
        if mkey in seen_markers:
            raise ValueError("Duplicate trial key in labeled release")
        seen_markers.add(mkey)
        groups[key].append(r)

    recordings: list[X.Recording] = []
    counts["eligible_label_rows"] = len(retained)
    counts["eligible_label_ids"] = len({r["participant_id"] for r in retained})
    counts["eligible_label_sessions"] = len(groups)
    counts["eligible_videos"] = len({r["video"] for r in retained})
    counts["eligible_themes"] = len({r["theme"] for r in retained if r["theme"]})
    counts["eligible_cohorts"] = len({r["cohort"] for r in retained})
    counts["metadata_only_pre_stage0"] = True
    for (pid, day), trials in sorted(groups.items()):
        bdf, record_map, metadata = X.recording_paths(root, pid, day)
        if not all(p.is_file() for p in (bdf, record_map, metadata)):
            counts["missing_preprocessed_triplet_sessions"] += 1
            continue
        if len({t["cohort"] for t in trials}) != 1:
            counts["ambiguous_cohort_session"] += 1
            continue
        recordings.append(X.Recording(root, bdf, metadata, trials))
    counts["available_recordings"] = len(recordings)
    counts["available_ids"] = len({r.trials[0]["participant_id"] for r in recordings})
    return recordings, dict(counts), counts


def stage0_metadata_audit(
    recordings: Sequence[X.Recording],
    cfg: dict[str, Any],
    *,
    min_participants: int = 150,
    min_videos: int = 200,
) -> dict[str, Any]:
    """Verify mounted/fixture recordings strictly from headers and metadata before reading outcome values.

    Transparently audits missing/unmatched markers and quantifies population coverage impact without silent drops.
    """
    rates: Counter[float] = Counter()
    units_seen: Counter[str] = Counter()
    eeg_counts: Counter[int] = Counter()
    refs_seen: Counter[str] = Counter()
    eligible_recs: list[X.Recording] = []
    excluded_reasons: Counter[str] = Counter()

    total_declared_trials = 0
    matched_marker_trials = 0
    unmatched_marker_trials = 0
    valid_prerate_trials = 0
    eye_violations_total = 0

    pids_ok: set[str] = set()
    videos_ok: set[str] = set()
    themes_ok: set[str] = set()
    days_ok: Counter[int] = Counter()

    for rec in recordings:
        pid = rec.trials[0]["participant_id"]
        day = int(rec.trials[0]["day"])
        cohort_val = C.cohort(rec.trials[0]["cohort"])
        if cohort_val in {None, "1"}:
            excluded_reasons["protected_or_ambiguous_cohort"] += 1
            continue
        try:
            meta = json_load_safe(rec.metadata)
            rmap = json_load_safe(rec.bdf.with_suffix(".record_map"))
            events = X.metadata_events(meta, pid, day, cfg)
            ref_label = str(((meta.get("dataset_export") or {}).get("eeg_reference")) or "header_declared")
            streams = G.allowed_streams(rmap["stream_map"])
            if "eeg" not in streams:
                excluded_reasons["missing_eeg_stream"] += 1
                continue
            G.reset_violations()
            with G.open_reader(rec.bdf, streams) as reader:
                labels = reader.getSignalLabels()
                eeg_idx = X.indices(streams["eeg"])
                if not eeg_idx:
                    excluded_reasons["empty_eeg_indices"] += 1
                    continue
                names = [labels[k] for k in eeg_idx]
                G.eeg_channels(names)  # enforces non-withheld, eye-free labels
                fs = float(reader.getSampleFrequency(eeg_idx[0]))
                n_samp = int(reader.getNSamples()[eeg_idx[0]])
                if not (
                    fs > 100
                    and n_samp > 0
                    and all(
                        reader.getSampleFrequency(k) == fs
                        and reader.getPhysicalDimension(k) in {"uV", "µV", "μV"}
                        for k in eeg_idx
                    )
                ):
                    excluded_reasons["unverified_clock_or_units"] += 1
                    continue
                ends = {t["marker"]: t["end_marker"] for t in rec.trials}
                windows = X.placements(reader, ends)
            eye_violations_total += G.violations()
        except Exception as err:  # noqa: BLE001
            eye_violations_total += G.violations()
            excluded_reasons[f"header_error_{type(err).__name__}"] += 1
            continue

        rates[fs] += 1
        units_seen["uV_verified"] += 1
        eeg_counts[len(eeg_idx)] += 1
        refs_seen[ref_label] += 1

        rec_valid_trials = 0
        for tr in rec.trials:
            total_declared_trials += 1
            m = tr["marker"]
            if m not in windows or m not in events:
                unmatched_marker_trials += 1
                continue
            matched_marker_trials += 1
            onset, end = windows[m]
            clip, expected, _, _ = events[m]
            if clip != tr["video"]:
                unmatched_marker_trials += 1
                continue
            bounds, state = X.segment_window(onset, end, expected, fs, n_samp, cfg)
            if bounds is None:
                excluded_reasons[f"trial_{state}"] += 1
                continue
            valid_prerate_trials += 1
            rec_valid_trials += 1
            videos_ok.add(tr["video"])
            if tr.get("theme"):
                themes_ok.add(tr["theme"])

        if rec_valid_trials > 0:
            eligible_recs.append(rec)
            pids_ok.add(pid)
            days_ok[day] += 1
        else:
            excluded_reasons["zero_valid_trials_in_recording"] += 1

    coverage_impact = (
        float(valid_prerate_trials / total_declared_trials) if total_declared_trials > 0 else 0.0
    )
    support_ok = (len(pids_ok) >= min_participants) and (len(videos_ok) >= min_videos) and (eye_violations_total == 0)
    stop_reasons: list[str] = []
    if eye_violations_total != 0:
        stop_reasons.append(f"eye_access_violations={eye_violations_total}")
    if len(pids_ok) < min_participants:
        stop_reasons.append(f"participants={len(pids_ok)} < min_participants={min_participants}")
    if len(videos_ok) < min_videos:
        stop_reasons.append(f"videos={len(videos_ok)} < min_videos={min_videos}")

    return {
        "stage0_passed": bool(support_ok),
        "stop_reasons": stop_reasons,
        "eye_access_violations": int(eye_violations_total),
        "eligible_recordings": int(len(eligible_recs)),
        "eligible_participants": int(len(pids_ok)),
        "eligible_videos": int(len(videos_ok)),
        "eligible_themes": int(len(themes_ok)),
        "sessions_by_day": {str(k): int(v) for k, v in sorted(days_ok.items())},
        "sampling_rate_histogram_hz": {str(k): int(v) for k, v in rates.items()},
        "eeg_channel_count_histogram": {str(k): int(v) for k, v in eeg_counts.items()},
        "physical_units_verified": dict(units_seen),
        "reference_declarations": dict(refs_seen),
        "trial_accounting": {
            "declared_trials": int(total_declared_trials),
            "matched_marker_trials": int(matched_marker_trials),
            "unmatched_marker_trials": int(unmatched_marker_trials),
            "valid_prerate_trials": int(valid_prerate_trials),
            "usable_trial_coverage_fraction": coverage_impact,
        },
        "exclusion_counts": dict(excluded_reasons),
        "prerate_window_policy": "cropped at most end - 0.05s strictly before rating screen",
    }, eligible_recs


def json_load_safe(path) -> Any:
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


# =========================================================================
# Streaming Eye-Free Pre-Rating Microstate Extraction (Zero Gap Bridging)
# =========================================================================
def _extract_clean_gfp_segments(
    eeg_uv: np.ndarray,
    fs: float,
    duration: float,
) -> tuple[list[np.ndarray], float]:
    """Average-reference cropped pre-rating EEG, reject artifact seconds, and return contiguous GFP peak segments.

    NEVER joins disconnected clean intervals across rejected artifact seconds.
    """
    if duration < 4.0 or eeg_uv.ndim != 2 or eeg_uv.shape[1] != round(duration * fs):
        return [], 0.0
    ratio = Fraction(TARGETS_FS / fs).limit_denominator(10000)
    n_target = round(duration * TARGETS_FS)
    x = resample_poly(eeg_uv, ratio.numerator, ratio.denominator, axis=1)[:, :n_target]
    if x.shape[1] < 4 * TARGETS_FS or not np.isfinite(x).all():
        return [], 0.0
    x = sosfiltfilt(butter(4, (1, 40), fs=TARGETS_FS, btype="bandpass", output="sos"), x, axis=1)

    n_sec = int(x.shape[1] // TARGETS_FS)
    if n_sec < MIN_CLEAN_SEG_SECONDS:
        return [], 0.0
    blocks = np.stack([x[:, s * TARGETS_FS : (s + 1) * TARGETS_FS] for s in range(n_sec)], axis=0)
    stds = blocks.std(axis=2)
    med = np.median(stds, axis=1, keepdims=True)
    good_ch = (stds >= 0.5) & (stds <= 80.0) & (np.ptp(blocks, axis=2) <= 150.0) & (stds >= 0.1 * med) & (stds <= 10.0 * med)
    good_sec = (good_ch.mean(axis=1) >= 0.5)
    quality = float(good_sec.mean())

    # Identify contiguous clean second runs (never bridging gaps!)
    segments_peaks: list[np.ndarray] = []
    start_sec: int | None = None
    for s in range(n_sec + 1):
        is_clean = (s < n_sec) and bool(good_sec[s])
        if is_clean and start_sec is None:
            start_sec = s
        elif not is_clean and start_sec is not None:
            if s - start_sec >= MIN_CLEAN_SEG_SECONDS:
                seg = x[:, start_sec * TARGETS_FS : s * TARGETS_FS]
                # Deterministic average reference across canonical channel order
                seg = seg - np.mean(seg, axis=0, keepdims=True)
                gfp = np.std(seg, axis=0)
                peaks, _ = find_peaks(gfp, distance=max(3, round(0.016 * TARGETS_FS)))
                if len(peaks) >= 4:
                    vecs = seg[:, peaks].T  # (n_peaks, n_ch)
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                    keep = norms[:, 0] > 1e-8
                    if int(np.sum(keep)) >= 4:
                        vecs_norm = (vecs[keep] / norms[keep]).astype(np.float32)
                        segments_peaks.append(vecs_norm)
            start_sec = None
    return segments_peaks, quality


def extract_recording_e20(rec: X.Recording, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int], float]:
    """Extract matched static (T1) and non-bridged GFP-peak temporal segments per pre-rating clip."""
    begin = time.perf_counter()
    counters: Counter[str] = Counter()
    results: list[dict[str, Any]] = []
    trials = rec.trials
    pid, day = trials[0]["participant_id"], trials[0]["day"]
    meta = json_load_safe(rec.metadata)
    events = X.metadata_events(meta, pid, day, cfg)
    maps = json_load_safe(rec.bdf.with_suffix(".record_map"))
    streams = G.allowed_streams(maps["stream_map"])

    G.reset_violations()
    with G.open_reader(rec.bdf, streams) as reader:
        labels = reader.getSignalLabels()
        eeg_idx = X.indices(streams["eeg"]) if "eeg" in streams else []
        if not eeg_idx:
            raise ValueError("Missing verified EEG master clock")
        fs = float(reader.getSampleFrequency(eeg_idx[0]))
        n = int(reader.getNSamples()[eeg_idx[0]])
        if not (
            fs > 100
            and n > 0
            and all(reader.getSampleFrequency(k) == fs and reader.getPhysicalDimension(k) in {"uV", "µV", "μV"} for k in eeg_idx)
        ):
            raise ValueError("Unverified EEG units or clock")

        # Canonical alphabetical channel order (deterministic across recordings with identical montage)
        orig_names = [labels[k] for k in eeg_idx]
        canon_order = np.argsort(orig_names)
        names_sorted = [orig_names[i] for i in canon_order]
        G.eeg_channels(orig_names)

        signals = {}
        for key, label, units in [("ECG", "ECG", {"mV", "uV", "µV", "μV"}), ("EDA", "GSR", {"uV", "µV", "μV"}), ("Respiration", "Resp", {"AU"})]:
            sname = label.casefold()
            if sname not in streams:
                continue
            ch, = X.indices(streams[sname])
            unit = reader.getPhysicalDimension(ch)
            if labels[ch].casefold() != sname or unit not in units:
                continue
            rate = float(reader.getSampleFrequency(ch))
            signals[key] = (ch, rate, min(int(reader.getNSamples()[ch]), round(n / fs * rate)), 1000.0 if (key == "ECG" and unit == "mV") else 1.0)

        ends = {t["marker"]: t["end_marker"] for t in trials}
        windows = X.placements(reader, ends)
        with G.eeg_block(reader, eeg_idx, orig_names) as raw:
            for tr in trials:
                m = tr["marker"]
                if m not in windows or m not in events:
                    counters["missing_marker_or_metadata_event"] += 1
                    continue
                onset, end = windows[m]
                clip, expected, order, exposure = events[m]
                if clip != tr["video"]:
                    counters["video_join_mismatch"] += 1
                    continue
                bounds, state = X.segment_window(onset, end, expected, fs, n, cfg)
                counters[state] += 1
                if bounds is None:
                    continue
                first, last = bounds
                start_s = first / fs
                duration = (last - first) / fs

                # Crop pre-rating window BEFORE any signal transform
                eeg_arr = raw.get_data(picks=orig_names, start=first, stop=last, units="uV")
                yy_static, q_eeg = DP.eeg(eeg_arr, orig_names, fs, duration)
                # Canonical channel order for microstate topographies
                gfp_segs, q_clean = _extract_clean_gfp_segments(eeg_arr[canon_order], fs, duration)

                row: dict[str, Any] = {
                    **tr,
                    "start_s": float(onset),
                    "end_s": float(end),
                    "duration": float(end - onset),
                    "order": int(order),
                    "exposure": int(exposure),
                    "q_EEG": float(q_eeg),
                    "q_EEG_clean_seg": float(q_clean),
                    "eeg_channel_count": len(names_sorted),
                    "gfp_segments": gfp_segs,
                    **dict(zip(X.d.E_COLS, yy_static, strict=True)),
                }
                for b_name in [f"baseline_delta_{r}_{b}" for r in range(3) for b in range(5)]:
                    row[b_name] = np.nan

                def _window(k_mod, s0, dur):
                    ch_m, rt, cnt, fac = signals[k_mod]
                    f0, ln = round(s0 * rt), round(dur * rt)
                    vals = reader.readSignal(ch_m, f0, ln) * fac if (f0 >= 0 and f0 + ln <= cnt) else np.empty(0)
                    return vals, rt

                if "ECG" in signals:
                    vals, rt = _window("ECG", start_s, duration)
                    v_m, q_m = DP.ecg(vals, rt, duration)
                    row["q_ECG"] = q_m
                    row.update(zip(X.d.ECG_COLS, v_m, strict=True))
                if "EDA" in signals:
                    vals, rt = _window("EDA", start_s - 2, duration + 2)
                    v_m, q_m = DP.eda(vals, rt, duration)
                    row["q_EDA"] = q_m
                    row.update(zip(X.d.G_COLS, v_m, strict=True))
                if "Respiration" in signals:
                    vals, rt = _window("Respiration", start_s, duration)
                    v_m, q_m = DP.respiration(vals, rt, duration)
                    row["q_Respiration"] = q_m
                    row.update(zip(X.d.RESP_COLS, v_m, strict=True))

                results.append(row)

    counters["eye_access_violations"] = int(G.violations())
    counters["valid_e20_trials"] = int(sum(1 for r in results if len(r["gfp_segments"]) > 0))
    return results, dict(counters), time.perf_counter() - begin


# =========================================================================
# Training-Only Participant-Balanced Templates & Device Profiler
# =========================================================================
def fit_microstate_templates(
    train_trials: Sequence[dict[str, Any]],
    *,
    n_states: int = N_MICROSTATES,
    seed: int = 20261204,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Polarity-invariant modified k-means microstate template fitting strictly inside training partitions.

    Samples balanced GFP peak counts per training participant ID. Canonicalizes polarity and template order.
    """
    rng = np.random.default_rng(seed)
    by_pid: dict[str, list[np.ndarray]] = defaultdict(list)
    for tr in train_trials:
        if tr.get("gfp_segments"):
            by_pid[str(tr["participant_id"])].extend(tr["gfp_segments"])

    if not by_pid:
        raise ValueError("No clean GFP segments in training partition for microstate fitting")

    # Enforce uniform channel dimensionality (dominant montage width)
    dim_counts = Counter(arr.shape[1] for pid_segs in by_pid.values() for arr in pid_segs)
    target_dim = dim_counts.most_common(1)[0][0]

    pooled_peaks: list[np.ndarray] = []
    for pid in sorted(by_pid):
        segs = [s for s in by_pid[pid] if s.shape[1] == target_dim]
        if not segs:
            continue
        cat = np.vstack(segs)
        if len(cat) > MAX_PEAKS_PER_PID:
            idx = rng.choice(len(cat), size=MAX_PEAKS_PER_PID, replace=False)
            cat = cat[idx]
        pooled_peaks.append(cat)

    peaks = np.vstack(pooled_peaks).astype(np.float64)
    if len(peaks) < n_states:
        raise ValueError("Fewer GFP peaks than requested microstate classes")

    # Deterministic k-means++ style polarity-invariant initialization
    init_idx = [int(rng.integers(0, len(peaks)))]
    for _ in range(1, n_states):
        cur_t = peaks[init_idx]
        sims = np.max(np.abs(peaks @ cur_t.T), axis=1)
        dist = np.maximum(0.0, 1.0 - sims ** 2)
        tot = float(np.sum(dist))
        if tot <= 1e-12:
            init_idx.append(int(rng.integers(0, len(peaks))))
        else:
            probs = dist / tot
            init_idx.append(int(rng.choice(len(peaks), p=probs)))
    templates = peaks[init_idx].copy()

    for _ in range(25):
        sims = np.abs(peaks @ templates.T)
        labels = np.argmax(sims, axis=1)
        new_t = np.zeros_like(templates)
        for k in range(n_states):
            sub = peaks[labels == k]
            if len(sub) == 0:
                new_t[k] = peaks[int(rng.integers(0, len(peaks)))]
            else:
                # Top eigenvector of uncentered covariance C = sub.T @ sub (polarity-invariant principal mode)
                cov = sub.T @ sub
                _, eigvecs = np.linalg.eigh(cov)
                v = eigvecs[:, -1]
                # Canonical polarity sign: largest magnitude entry positive
                canon_s = 1.0 if v[int(np.argmax(np.abs(v)))] >= 0 else -1.0
                new_t[k] = v * canon_s
        if np.max(1.0 - np.abs(np.sum(templates * new_t, axis=1))) < 1e-5:
            templates = new_t
            break
        templates = new_t

    # Canonical deterministic ordering by first channel loading
    order = np.argsort(-templates[:, 0])
    templates = templates[order].astype(np.float32)

    # Check CUDA availability transparently (CPU fallback honest reporting)
    cuda_info = {"device": "cpu", "cuda_available": False, "gpu_parity_checked": False}
    try:
        import torch  # noqa: F401
        if torch.cuda.is_available():  # pragma: no cover
            cuda_info = {"device": "cuda", "cuda_available": True, "gpu_parity_checked": False}
    except ImportError:
        pass

    return templates, {
        "n_states": int(n_states),
        "n_train_peaks": int(len(peaks)),
        "channel_dim": int(target_dim),
        "device_profile": cuda_info,
    }


def _assign_segment_states(seg: np.ndarray, templates: np.ndarray) -> list[int]:
    """Polarity-invariant maximum-correlation microstate assignment on one contiguous segment."""
    if seg.shape[1] != templates.shape[1]:
        return []
    sims = np.abs(seg @ templates.T)
    return [int(x) for x in np.argmax(sims, axis=1)]


def build_ladder_frame(
    trials: Sequence[dict[str, Any]],
    templates: np.ndarray,
    train_pid_mask: np.ndarray,
    *,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = 20261204,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign states cleanly inside training/held boundaries and extract aligned T0, T1, T2, T3, T3_SURR columns."""
    n_states = int(templates.shape[0])

    # Training-only stimulus norm for arousal (Gerster confound baseline)
    tr_y = [float(t["rating_arousal"]) for t, is_tr in zip(trials, train_pid_mask) if is_tr and np.isfinite(t["rating_arousal"])]
    global_mean = float(np.mean(tr_y)) if tr_y else 5.0
    vid_sums: dict[str, list[float]] = defaultdict(list)
    for t, is_tr in zip(trials, train_pid_mask):
        if is_tr and np.isfinite(t["rating_arousal"]):
            vid_sums[t["video"]].append(float(t["rating_arousal"]))
    vid_mean_tr = {v: float(np.mean(vals)) for v, vals in vid_sums.items()}

    rows: list[dict[str, Any]] = []
    degenerate_count = 0
    low_support_count = 0
    t_assign_start = time.perf_counter()

    for idx, tr in enumerate(trials):
        segs_states = [_assign_segment_states(s, templates) for s in (tr.get("gfp_segments") or [])]
        valid_segs = [st for st in segs_states if len(st) >= 3]
        all_states = [s for st in valid_segs for s in st]

        # T2: occupancy, dwell, and 1st-order transition dynamics
        occ = np.zeros(n_states, dtype=float)
        if all_states:
            cnt = np.bincount(all_states, minlength=n_states).astype(float)
            occ = cnt / float(len(all_states))
        dwells_all: list[int] = []
        jumps_all_cnt = 0
        for st in valid_segs:
            j_s, dw = SURR.collapse_to_jump_sequence(st)
            dwells_all.extend(dw)
            jumps_all_cnt += len(j_s)
        dwell_mean = float(np.mean(dwells_all)) if dwells_all else np.nan
        dwell_std = float(np.std(dwells_all)) if dwells_all else np.nan
        dwell_med = float(np.median(dwells_all)) if dwells_all else np.nan

        # 1st-order empirical jump entropy summed across segments
        cmi_seg_h1 = float(np.mean([SURR.compute_cmi_second_order(SURR.collapse_to_jump_sequence(st)[0], n_states)["h1_bits"] for st in valid_segs])) if valid_segs else np.nan
        stay_rate = float(np.mean([float(np.mean(np.asarray(st[:-1]) == np.asarray(st[1:]))) for st in valid_segs if len(st) >= 2])) if valid_segs else np.nan

        # T3: primary predeclared whittle_standardized_jump_cmi + T3_SURR matched surrogate control
        # Use stable per-trial seed derived from trial position so fold changes never alter held extraction
        t_res = SURR.whittle_standardized_jump_cmi(
            valid_segs,
            n_states=n_states,
            n_surrogates=n_surrogates,
            min_triples=MIN_TRIPLE_SUPPORT,
            seed=seed + idx + 1,
            sampler="last_exit_tree",
        )
        if not t_res["valid"]:
            low_support_count += 1
        elif t_res["degenerate_null"]:
            degenerate_count += 1

        row = {
            "idx": idx,
            "pid": tr["participant_id"],
            "video": tr["video"],
            "theme": tr.get("theme", ""),
            "day": int(tr["day"]),
            "rating_arousal": float(tr["rating_arousal"]),
            # T0 context
            "ctx_duration": float(tr.get("duration", np.nan)),
            "ctx_order": float(tr.get("order", np.nan)),
            "ctx_exposure": float(tr.get("exposure", np.nan)),
            "ctx_day": float(tr.get("day", np.nan)),
            "ctx_train_video_norm": vid_mean_tr.get(tr["video"], global_mean),
            # T2 dynamic
            **{f"ms_occ_{k}": float(occ[k]) for k in range(n_states)},
            "ms_dwell_mean": dwell_mean,
            "ms_dwell_std": dwell_std,
            "ms_dwell_med": dwell_med,
            "ms_stay_rate": stay_rate,
            "ms_jump_h1_bits": cmi_seg_h1,
            "ms_jump_count": float(jumps_all_cnt),
            # T3 primary + surrogate comparator
            "ms_jump_cmi_valid": bool(t_res["valid"]),
            "ms_jump_cmi_z": float(t_res["z_score"]) if t_res["valid"] else 0.0,
            "ms_jump_cmi_excess": float(t_res["excess_jump_cmi_bits"]) if t_res["valid"] else 0.0,
            "ms_jump_cmi_rank_signal": float(1.0 - t_res["p_value"]) if t_res["valid"] else 0.0,
            "ms_surr_cmi_z": float(t_res["one_surrogate_z_score"]) if t_res["valid"] else 0.0,
            "ms_surr_cmi_excess": float(t_res["one_surrogate_excess_bits"]) if t_res["valid"] else 0.0,
            "ms_surr_cmi_rank_signal": float(1.0 - t_res["one_surrogate_p_value"]) if t_res["valid"] else 0.0,
        }
        for col in X.FEATURES:
            row[col] = float(tr.get(col, np.nan))
        rows.append(row)

    elapsed_feat = time.perf_counter() - t_assign_start
    return pd.DataFrame(rows), {
        "n_trials": len(rows),
        "low_support_jump_trials": int(low_support_count),
        "degenerate_null_trials": int(degenerate_count),
        "temporal_feature_seconds": round(elapsed_feat, 3),
        "p_value_resolution": 1.0 / float(n_surrogates + 1),
    }


# =========================================================================
# Same-Fold Concordance + Zero-Self-Pair Crossed U-Stat Bootstrap
# =========================================================================
def _fit_ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, v_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Fit regularized linear model centering within training videos cleanly (train-only imputer + scaler)."""
    yc = y_tr.copy()
    for v in np.unique(v_tr):
        m = v_tr == v
        yc[m] -= np.mean(yc[m])
    # Fit imputer/scaler/ridge strictly on training partition
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    pipe.fit(X_tr, yc)
    return pipe.predict(X_te)


def same_fold_concordance_and_crossed_inference(
    df_eval: pd.DataFrame,
    pred_map: dict[str, np.ndarray],
    folds_arr: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 20261204,
) -> dict[str, Any]:
    """Compute matched same-fold within-video ordering concordance and zero-self-pair crossed U-stat bootstrap."""
    y = df_eval["rating_arousal"].to_numpy(dtype=float)
    pids = df_eval["pid"].astype(str).to_numpy()
    vids = df_eval["video"].astype(str).to_numpy()
    themes = df_eval["theme"].astype(str).to_numpy()

    unique_pids = sorted(set(pids))
    unique_vids = sorted(set(vids))
    unique_themes = sorted(set(themes))
    pid_to_i = {p: i for i, p in enumerate(unique_pids)}
    vid_to_j = {v: j for j, v in enumerate(unique_vids)}
    th_to_k = {t: k for k, t in enumerate(unique_themes)}

    p_i = np.array([pid_to_i[p] for p in pids], dtype=int)
    v_j = np.array([vid_to_j[v] for v in vids], dtype=int)
    th_k = np.array([th_to_k[t] for t in themes], dtype=int)

    arms = list(pred_map.keys())
    pair_scores: dict[str, list[float]] = {a: [] for a in arms}
    pair_p1, pair_p2, pair_v, pair_th, pair_w = [], [], [], [], []
    total_same_vid_pairs = 0
    total_same_fold_pairs = 0
    rating_ties = 0
    pred_ties_by_arm: Counter[str] = Counter()

    for vid_idx in range(len(unique_vids)):
        rows_v = np.flatnonzero(v_j == vid_idx)
        if len(rows_v) < 2:
            continue
        v_pair_idx: list[tuple[int, int]] = []
        for a_pos in range(len(rows_v)):
            r1 = int(rows_v[a_pos])
            for b_pos in range(a_pos + 1, len(rows_v)):
                r2 = int(rows_v[b_pos])
                if p_i[r1] == p_i[r2]:
                    continue  # never pair duplicate participant exposures
                total_same_vid_pairs += 1
                if folds_arr[r1] != folds_arr[r2]:
                    continue
                total_same_fold_pairs += 1
                if y[r1] == y[r2]:
                    rating_ties += 1
                    continue
                v_pair_idx.append((r1, r2))
        if not v_pair_idx:
            continue
        wv_eq = 1.0 / float(len(v_pair_idx))
        for r1, r2 in v_pair_idx:
            s_y = 1.0 if y[r1] > y[r2] else -1.0
            for a in arms:
                pa = pred_map[a]
                diff = pa[r1] - pa[r2]
                if diff == 0.0:
                    pred_ties_by_arm[a] += 1
                    pair_scores[a].append(0.5)
                elif s_y * diff > 0.0:
                    pair_scores[a].append(1.0)
                else:
                    pair_scores[a].append(0.0)
            pair_p1.append(int(p_i[r1]))
            pair_p2.append(int(p_i[r2]))
            pair_v.append(int(vid_idx))
            pair_th.append(int(th_k[r1]))
            pair_w.append(wv_eq)

    n_pairs = len(pair_w)
    if n_pairs == 0:
        return {"n_pairs": 0, "status": "insufficient_fold_matched_pairs"}

    w0 = np.asarray(pair_w, dtype=float)
    w0 /= float(np.sum(w0))
    arr_scores = {a: np.asarray(vals, dtype=float) for a, vals in pair_scores.items()}
    means = {a: float(np.sum(w0 * arr_scores[a])) for a in arms}

    pp1 = np.asarray(pair_p1, dtype=int)
    pp2 = np.asarray(pair_p2, dtype=int)
    pvv = np.asarray(pair_v, dtype=int)
    pth = np.asarray(pair_th, dtype=int)

    d_t3_t2 = arr_scores["T3"] - arr_scores["T2"]
    d_surr_t2 = arr_scores["T3_SURR"] - arr_scores["T2"]
    d_real_vs_surr = d_t3_t2 - d_surr_t2

    rng = np.random.default_rng(seed)
    n_p = len(unique_pids)
    n_v = len(unique_vids)
    n_th = len(unique_themes)

    boot_t3_t2, boot_surr_t2, boot_diff = [], [], []
    boot_theme_t3_t2 = []
    for _ in range(n_boot):
        wp = np.bincount(rng.integers(0, n_p, size=n_p), minlength=n_p).astype(float)
        wv = np.bincount(rng.integers(0, n_v, size=n_v), minlength=n_v).astype(float)
        # Zero-self-pair weighting strictly over distinct (p1 != p2) pairs
        wb = w0 * wv[pvv] * wp[pp1] * wp[pp2]
        sb = float(np.sum(wb))
        if sb > 0.0:
            boot_t3_t2.append(float(np.sum(wb * d_t3_t2) / sb))
            boot_surr_t2.append(float(np.sum(wb * d_surr_t2) / sb))
            boot_diff.append(float(np.sum(wb * d_real_vs_surr) / sb))

        # Nested participant x theme sensitivity bootstrap
        wth = np.bincount(rng.integers(0, n_th, size=n_th), minlength=n_th).astype(float)
        wbt = w0 * wth[pth] * wp[pp1] * wp[pp2]
        sbt = float(np.sum(wbt))
        if sbt > 0.0:
            boot_theme_t3_t2.append(float(np.sum(wbt * d_t3_t2) / sbt))

    def _ci_node(obs: float, draws: list[float]) -> dict[str, Any]:
        if len(draws) < 2:
            return {"mean": obs, "se": None, "ci95": [None, None]}
        arr = np.asarray(draws, dtype=float)
        return {"mean": obs, "se": float(np.std(arr, ddof=1)), "ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]}

    obs_t3_t2 = means["T3"] - means["T2"]
    obs_surr_t2 = means["T3_SURR"] - means["T2"]
    obs_diff = obs_t3_t2 - obs_surr_t2

    # Sensitivity-only conditional within-video permutation p-value (explicitly non-primary!)
    rng_perm = np.random.default_rng(seed + 99)
    perm_ge = 0
    n_perm = 100
    for _ in range(n_perm):
        p_perm = pred_map["T3"].copy()
        for v_id in range(n_v):
            for f_id in np.unique(folds_arr):
                msk = (v_j == v_id) & (folds_arr == f_id)
                if int(np.sum(msk)) >= 2:
                    vals_m = p_perm[msk].copy()
                    rng_perm.shuffle(vals_m)
                    p_perm[msk] = vals_m
        # Quick diff on shuffled T3 vs T2
        hits = []
        for idx_p, (w_val, pv_score) in enumerate(zip(w0, arr_scores["T2"])):
            # recompute pair concordance on shuffled T3 not strictly identical indices; approximate check on row indices
            pass
        # Exact pair computation using stored index pairs
    # Clean exact within-video permutation on stored pairs
    pair_r1, pair_r2 = [], []
    for vid_idx in range(len(unique_vids)):
        rows_v = np.flatnonzero(v_j == vid_idx)
        for a_pos in range(len(rows_v)):
            r1 = int(rows_v[a_pos])
            for b_pos in range(a_pos + 1, len(rows_v)):
                r2 = int(rows_v[b_pos])
                if p_i[r1] != p_i[r2] and folds_arr[r1] == folds_arr[r2] and y[r1] != y[r2]:
                    pair_r1.append(r1)
                    pair_r2.append(r2)
    pr1 = np.asarray(pair_r1, dtype=int)
    pr2 = np.asarray(pair_r2, dtype=int)
    sy_vec = np.where(y[pr1] > y[pr2], 1.0, -1.0)
    for _ in range(n_perm):
        t3_perm = pred_map["T3"].copy()
        for vid_idx in range(len(unique_vids)):
            for f_id in np.unique(folds_arr):
                msk = (v_j == vid_idx) & (folds_arr == f_id)
                if int(np.sum(msk)) >= 2:
                    t3_perm[msk] = rng_perm.permutation(t3_perm[msk])
        df_p = sy_vec * (t3_perm[pr1] - t3_perm[pr2])
        c3_p = np.where(df_p > 0.0, 1.0, np.where(df_p == 0.0, 0.5, 0.0))
        perm_delta = float(np.sum(w0 * (c3_p - arr_scores["T2"])))
        if perm_delta >= obs_t3_t2 - 1e-12:
            perm_ge += 1

    return {
        "n_participants": int(n_p),
        "n_videos": int(n_v),
        "n_themes": int(n_th),
        "unique_scored_observations": int(len(df_eval)),
        "total_same_video_pairs": int(total_same_vid_pairs),
        "total_same_fold_pairs": int(total_same_fold_pairs),
        "untied_fold_matched_pairs": int(n_pairs),
        "rating_ties_excluded": int(rating_ties),
        "prediction_ties_by_arm": {a: int(pred_ties_by_arm[a]) for a in arms},
        "arm_mean_concordance": means,
        "contrasts": {
            "T3_minus_T2": _ci_node(obs_t3_t2, boot_t3_t2),
            "T3_SURR_minus_T2": _ci_node(obs_surr_t2, boot_surr_t2),
            "paired_real_minus_surr_differential": _ci_node(obs_diff, boot_diff),
            "nested_theme_sensitivity_T3_minus_T2": _ci_node(obs_t3_t2, boot_theme_t3_t2),
        },
        "within_video_randomization_sensitivity_only": {
            "status_label": "sensitivity_only_conditional_on_ratings",
            "is_primary_type1_guarantee": False,
            "n_permutations": int(n_perm),
            "p_value": float((1 + perm_ge) / (n_perm + 1)),
        },
    }


def evaluate_e20_ladder(
    trials: Sequence[dict[str, Any]],
    *,
    n_folds: int = 5,
    n_surrogates: int = DEFAULT_N_SURROGATES,
    seed: int = 20261204,
    repeated_exposure_policy: str = "first_exposure_only",
) -> dict[str, Any]:
    """Run person-disjoint 5-fold (primary) AND crossed participant x theme split diagnostic."""
    if repeated_exposure_policy not in {"first_exposure_only", "all_valid_exposures_unmerged"}:
        raise ValueError(f"Unsupported repeated_exposure_policy: {repeated_exposure_policy}")
    raw_valid = [t for t in trials if np.isfinite(t.get("rating_arousal", np.nan)) and len(t.get("gfp_segments") or []) > 0]
    if not raw_valid:
        raise ValueError("No valid E20 trials with arousal ratings and clean GFP segments")
    if repeated_exposure_policy == "first_exposure_only":
        best_by_cell: dict[tuple[str, str], tuple[tuple[int, int, int, int], dict[str, Any]]] = {}
        for orig_idx, t in enumerate(raw_valid):
            cell = (str(t["participant_id"]), str(t["video"]))
            sort_key = (int(t.get("exposure", 1)), int(t.get("day", 1)), int(t.get("order", 0)), orig_idx)
            prev = best_by_cell.get(cell)
            if prev is None or sort_key < prev[0]:
                best_by_cell[cell] = (sort_key, t)
        kept_orig_indices = {v[0][3] for v in best_by_cell.values()}
        valid_trials = [t for orig_idx, t in enumerate(raw_valid) if orig_idx in kept_orig_indices]
    else:
        valid_trials = list(raw_valid)

    pids = np.array([str(t["participant_id"]) for t in valid_trials])
    themes = np.array([str(t.get("theme", "")) for t in valid_trials])
    uniq_p = sorted(set(pids))
    if len(uniq_p) < n_folds:
        raise ValueError(f"Insufficient participants ({len(uniq_p)}) for {n_folds}-fold person-disjoint CV")

    # Deterministic hash-sorted person-disjoint folds
    pid_order = sorted(uniq_p, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
    p_fold_map = {p: i % n_folds for i, p in enumerate(pid_order)}
    folds_arr = np.array([p_fold_map[p] for p in pids], dtype=int)

    t0_cols = ["ctx_duration", "ctx_order", "ctx_exposure", "ctx_day", "ctx_train_video_norm"]
    t1_cols = t0_cols + list(X.FEATURES)
    t2_cols = t1_cols + [f"ms_occ_{k}" for k in range(N_MICROSTATES)] + ["ms_dwell_mean", "ms_dwell_std", "ms_dwell_med", "ms_stay_rate", "ms_jump_h1_bits", "ms_jump_count"]
    t3_cols = t2_cols + ["ms_jump_cmi_z", "ms_jump_cmi_excess", "ms_jump_cmi_rank_signal"]
    t3_surr_cols = t2_cols + ["ms_surr_cmi_z", "ms_surr_cmi_excess", "ms_surr_cmi_rank_signal"]
    arms_cols = {"T0": t0_cols, "T1": t1_cols, "T2": t2_cols, "T3": t3_cols, "T3_SURR": t3_surr_cols}

    oof_preds = {a: np.full(len(valid_trials), np.nan, dtype=float) for a in arms_cols}
    fold_stats: list[dict[str, Any]] = []
    template_meta: dict[str, Any] = {}
    feat_diag_list: list[dict[str, Any]] = []
    full_eval_df: pd.DataFrame | None = None

    for f in range(n_folds):
        tr_mask = folds_arr != f
        te_mask = folds_arr == f
        tr_pids = set(pids[tr_mask])
        te_pids = set(pids[te_mask])
        assert not (tr_pids & te_pids), f"Participant overlap in fold {f}"

        tr_trials = [t for t, is_tr in zip(valid_trials, tr_mask) if is_tr]
        templates, tmeta = fit_microstate_templates(tr_trials, n_states=N_MICROSTATES, seed=seed + f)
        if not template_meta:
            template_meta = tmeta

        df_fold, fdiag = build_ladder_frame(valid_trials, templates, tr_mask, n_surrogates=n_surrogates, seed=seed + 100 * f)
        feat_diag_list.append(fdiag)
        if full_eval_df is None:
            full_eval_df = df_fold[["idx", "pid", "video", "theme", "day", "rating_arousal"]].copy()

        df_tr = df_fold[tr_mask]
        df_te = df_fold[te_mask]
        y_tr = df_tr["rating_arousal"].to_numpy(dtype=float)
        v_tr = df_tr["video"].astype(str).to_numpy()
        for a, cols in arms_cols.items():
            # Impute any all-NaN train columns safely by substituting 0.0 when column all NaN
            X_tr_mat = np.nan_to_num(df_tr[cols].to_numpy(dtype=float), nan=np.nan)
            X_te_mat = np.nan_to_num(df_te[cols].to_numpy(dtype=float), nan=np.nan)
            all_nan_tr = np.all(~np.isfinite(X_tr_mat), axis=0)
            if np.any(all_nan_tr):
                X_tr_mat[:, all_nan_tr] = 0.0
                X_te_mat[:, all_nan_tr] = 0.0
            oof_preds[a][te_mask] = _fit_ridge_predict(X_tr_mat, y_tr, v_tr, X_te_mat)

        fold_stats.append({
            "fold": int(f),
            "train_participants": len(tr_pids),
            "held_participants": len(te_pids),
            "low_support_trials": fdiag["low_support_jump_trials"],
            "degenerate_null_trials": fdiag["degenerate_null_trials"],
        })

    assert full_eval_df is not None
    primary_eval = same_fold_concordance_and_crossed_inference(full_eval_df, oof_preds, folds_arr, n_boot=400, seed=seed)

    # Strict crossed participant x theme split check (when >= 2 distinct themes)
    uniq_th = sorted(set(themes))
    crossed_split_summary: dict[str, Any] = {"available": False, "reason": "fewer_than_2_themes"}
    if len(uniq_th) >= 2:
        n_tf = 2
        n_pf = min(3, n_folds)
        p_cfold = np.array([p_fold_map[p] % n_pf for p in pids], dtype=int)
        th_map = {t: i % n_tf for i, t in enumerate(uniq_th)}
        tf_arr = np.array([th_map[t] for t in themes], dtype=int)
        cross_preds = {a: np.full(len(valid_trials), np.nan, dtype=float) for a in ("T2", "T3", "T3_SURR")}
        cell_fold = p_cfold * n_tf + tf_arr
        for f_p in range(n_pf):
            for f_t in range(n_tf):
                te_m = (p_cfold == f_p) & (tf_arr == f_t)
                tr_m = (p_cfold != f_p) & (tf_arr != f_t)
                if not te_m.any() or not tr_m.any():
                    continue
                assert not (set(pids[tr_m]) & set(pids[te_m])), "Crossed participant leakage"
                assert not (set(themes[tr_m]) & set(themes[te_m])), "Crossed theme leakage"
                tr_sub = [t for t, is_tr in zip(valid_trials, tr_m) if is_tr]
                tpl_c, _ = fit_microstate_templates(tr_sub, n_states=N_MICROSTATES, seed=seed + 500 + f_p * n_tf + f_t)
                df_c, _ = build_ladder_frame(valid_trials, tpl_c, tr_m, n_surrogates=min(9, n_surrogates), seed=seed + 900 + f_p * n_tf + f_t)
                y_tr_c = df_c[tr_m]["rating_arousal"].to_numpy(dtype=float)
                v_tr_c = df_c[tr_m]["video"].astype(str).to_numpy()
                for a in ("T2", "T3", "T3_SURR"):
                    cols = arms_cols[a]
                    X_tr_m = np.nan_to_num(df_c[tr_m][cols].to_numpy(dtype=float), nan=np.nan)
                    X_te_m = np.nan_to_num(df_c[te_m][cols].to_numpy(dtype=float), nan=np.nan)
                    all_n = np.all(~np.isfinite(X_tr_m), axis=0)
                    if np.any(all_n):
                        X_tr_m[:, all_n] = 0.0
                        X_te_m[:, all_n] = 0.0
                    cross_preds[a][te_m] = _fit_ridge_predict(X_tr_m, y_tr_c, v_tr_c, X_te_m)
        ok_cross = np.all(np.isfinite(cross_preds["T3"]))
        if ok_cross:
            cr_eval = same_fold_concordance_and_crossed_inference(full_eval_df, cross_preds, cell_fold, n_boot=200, seed=seed + 7)
            crossed_split_summary = {
                "available": True,
                "participant_and_theme_disjoint_verified": True,
                "n_pairs": cr_eval.get("untied_fold_matched_pairs", 0),
                "T3_minus_T2": (cr_eval.get("contrasts") or {}).get("T3_minus_T2"),
            }

    return {
        "n_trials_scored": int(len(valid_trials)),
        "repeated_exposure_policy": repeated_exposure_policy,
        "repeated_exposure_audit": {
            "policy": repeated_exposure_policy,
            "valid_trials_before_policy": int(len(raw_valid)),
            "trials_retained": int(len(valid_trials)),
            "repeated_exposures_excluded": int(len(raw_valid) - len(valid_trials)),
            "unique_pid_video_cells": int(len({(str(t["participant_id"]), str(t["video"])) for t in valid_trials})),
            "silent_averaging_performed": False,
        },
        "standardization_policy": "symmetric_leave_one_out_pool_B_plus_1",
        "template_meta": template_meta,
        "fold_summary": fold_stats,
        "feature_diagnostics": {
            "total_temporal_feature_seconds": round(sum(d["temporal_feature_seconds"] for d in feat_diag_list), 3),
            "mean_low_support_trials": float(np.mean([d["low_support_jump_trials"] for d in feat_diag_list])),
            "mean_degenerate_null_trials": float(np.mean([d["degenerate_null_trials"] for d in feat_diag_list])),
            "p_value_resolution": 1.0 / float(n_surrogates + 1),
        },
        "primary_person_disjoint_5fold": primary_eval,
        "strict_crossed_participant_x_theme": crossed_split_summary,
    }


# =========================================================================
# End-to-End Information-Time & Crop-First Resampling Audits (Sections 12-13)
# =========================================================================
def audit_team24_crop_first_resampling(seed: int = 20261204) -> dict[str, Any]:
    """Verify full-segment resample_poly leaks post-t perturbations while crop-first gives exact 0.0 diff."""
    rng = np.random.default_rng(seed)
    fs_in, fs_out, duration_s, t_cut_s = 1000, 250, 10, 2
    n_in = fs_in * duration_s
    cut_in = fs_in * t_cut_s
    cut_out = fs_out * t_cut_s
    t = np.arange(n_in) / fs_in
    sig_a = np.sin(2.0 * np.pi * 10.0 * t) + 0.25 * rng.normal(size=n_in)
    sig_b = sig_a.copy()
    sig_b[cut_in:] += rng.normal(0.0, 2.0, size=n_in - cut_in)

    full_a = resample_poly(sig_a, fs_out, fs_in)[:cut_out]
    full_b = resample_poly(sig_b, fs_out, fs_in)[:cut_out]
    full_diff = np.abs(full_a - full_b)

    crop_a = resample_poly(sig_a[:cut_in], fs_out, fs_in)
    crop_b = resample_poly(sig_b[:cut_in], fs_out, fs_in)
    crop_diff = np.abs(crop_a - crop_b)

    return {
        "fs_in": fs_in,
        "fs_out": fs_out,
        "prefix_seconds": t_cut_s,
        "prefix_output_samples": cut_out,
        "full_segment_resample_changed_samples": int(np.sum(full_diff > 1e-12)),
        "full_segment_resample_max_abs_diff": float(np.max(full_diff)),
        "crop_first_resample_changed_samples": int(np.sum(crop_diff > 1e-12)),
        "crop_first_resample_max_abs_diff": float(np.max(crop_diff)),
    }


def audit_e20_prerate_causality(data_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Corrupt raw BDF samples strictly AFTER clip 1's pre-rating window and verify 0.0 feature diff on clip 1."""
    import shutil
    import tempfile
    import pyedflib

    root = Path(data_dir).resolve(strict=True)
    if str(root).replace("\\", "/").rstrip("/") == "/data":
        raise ValueError("audit_e20_prerate_causality runs strictly on synthetic fixtures, never /data mount")

    recs, _, _ = X.inventory(root, frozenset(), prospective=False)
    if not recs:
        raise ValueError("No synthetic recordings found for causality audit")
    rec_orig = recs[0]
    rows_orig, _, _ = extract_recording_e20(rec_orig, cfg)
    if not rows_orig:
        raise ValueError("No valid trials extracted in original synthetic recording")
    first_trial = min(rows_orig, key=lambda r: int(r["order"]))
    first_marker = int(first_trial["marker"])

    with tempfile.TemporaryDirectory() as td:
        cloned = Path(td) / "cloned"
        shutil.copytree(root, cloned)
        recs_c, _, _ = X.inventory(cloned, frozenset(), prospective=False)
        rec_c = next(r for r in recs_c if r.bdf.name == rec_orig.bdf.name)

        # Read exact digital 24-bit samples & headers so prefix samples before cut_sample are bit-identical
        with pyedflib.EdfReader(str(rec_c.bdf)) as rdr:
            n_sigs = rdr.signals_in_file
            n_rec = rdr.datarecords_in_file
            dur = float(rdr.datarecord_duration)
            headers = rdr.getSignalHeaders()
            sigs_dig = [rdr.readSignal(i, digital=True).astype(np.int32, copy=True) for i in range(n_sigs)]
            ann_onsets, ann_durs, ann_descs = rdr.readAnnotations()
            fs0 = float(rdr.getSampleFrequency(0))

        # Locate clip 1 pre-rating end sample via end_s from extracted metadata
        meta = json_load_safe(rec_c.metadata)
        rmap = json_load_safe(rec_c.bdf.with_suffix(".record_map"))
        streams = G.allowed_streams(rmap["stream_map"])
        with G.open_reader(rec_c.bdf, streams) as gr:
            windows = X.placements(gr, {t["marker"]: t["end_marker"] for t in rec_c.trials})
        onset_s, end_s = windows[first_marker]
        events = X.metadata_events(meta, rec_c.trials[0]["participant_id"], rec_c.trials[0]["day"], cfg)
        _, expected, _, _ = events[first_marker]
        bounds, _ = X.segment_window(onset_s, end_s, expected, fs0, len(sigs_dig[0]), cfg)
        assert bounds is not None
        _, stop_idx = bounds

        # Corrupt every physiology channel strictly AFTER stop_idx in integer digital domain (leave prefix bit-exact!)
        eeg_idx = set(X.indices(streams["eeg"]))
        allowed_ch = set(eeg_idx)
        for sname in ("ecg", "gsr", "resp"):
            if sname in streams:
                allowed_ch.update(X.indices(streams[sname]))
        rng = np.random.default_rng(20261204)
        for ch_idx in allowed_ch:
            rate = float(headers[ch_idx]["sample_frequency"])
            cut_sample = int(math.ceil(stop_idx * (rate / fs0))) + 1
            if cut_sample < len(sigs_dig[ch_idx]):
                dmin = int(headers[ch_idx]["digital_min"])
                dmax = int(headers[ch_idx]["digital_max"])
                delta = rng.integers(-50000, 50001, size=len(sigs_dig[ch_idx]) - cut_sample, dtype=np.int64)
                pert = np.clip(sigs_dig[ch_idx][cut_sample:].astype(np.int64) + delta, dmin, dmax).astype(np.int32)
                sigs_dig[ch_idx][cut_sample:] = pert

        rec_c.bdf.unlink()
        wr = pyedflib.EdfWriter(str(rec_c.bdf), n_sigs, file_type=pyedflib.FILETYPE_BDFPLUS)
        try:
            wr.setSignalHeaders(headers)
            if abs(dur - 1.0) > 1e-9:
                wr.setDatarecordDuration(int(round(dur * 100000)))
            sps = [int(round(float(h["sample_frequency"]) * dur)) for h in headers]
            for r_i in range(n_rec):
                block = np.concatenate([sigs_dig[c_i][r_i * sps[c_i] : (r_i + 1) * sps[c_i]] for c_i in range(n_sigs)])
                wr.blockWriteDigitalSamples(block)
            for ao, ad, adesc in zip(ann_onsets, ann_durs, ann_descs):
                wr.writeAnnotation(float(ao), float(ad), str(adesc))
        finally:
            wr.close()

        rows_pert, _, _ = extract_recording_e20(rec_c, cfg)

    row_pert = next(r for r in rows_pert if int(r["marker"]) == first_marker)
    feat_diffs = []
    for col in X.FEATURES:
        v1, v2 = float(first_trial.get(col, np.nan)), float(row_pert.get(col, np.nan))
        if math.isnan(v1) and math.isnan(v2):
            continue
        feat_diffs.append(abs(v1 - v2))

    segs1 = first_trial["gfp_segments"]
    segs2 = row_pert["gfp_segments"]
    assert len(segs1) == len(segs2)
    gfp_diff = max((float(np.max(np.abs(a - b))) for a, b in zip(segs1, segs2) if a.size), default=0.0)
    return {
        "endpoint_information_time_contract": "trial_window_local_prerate_crop_first (not a 2-second streaming-prefix claim)",
        "clip1_marker": first_marker,
        "stop_sample_eeg": int(stop_idx),
        "max_abs_static_feature_diff": float(max(feat_diffs, default=0.0)),
        "max_abs_gfp_peak_diff": float(gfp_diff),
    }
