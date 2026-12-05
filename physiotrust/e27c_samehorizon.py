"""E27C: same-horizon temporal body physiology with direct ordinal supervision (FREEZE_E27C.md).

E27C succeeds the infeasible E26C (6b1f1e8). An outcome-blind duration audit found that no eligible clip reaches the
frozen 12-s minimum: physical clips last about 10 s. E27C therefore holds the observation horizon fixed at the
historical static crop and asks whether the *temporal arrangement* of physiology inside that crop adds individual
ordering information.

Crop and extraction:
- Every arm reads the same raw crop, [onset, onset + D) with D = min(10 s, end - onset - 0.05 s), the E20/E24C static
  crop. Nothing is read before onset or after the end marker.
- `extract_recording_e27c` runs the frozen E20 extractor unchanged (so frame and pairs equal E24C Part M). It then
  makes one guarded body-only pass (ECG, GSR, Resp). EEG and eye streams are never used for features.

Representation:

| Block | Processing | Features |
|---|---|---|
| EDA | 50-ms block means, then a causal 1-Hz low-pass (`sosfilt` with steady-state `zi` at the first block); anchor = mean of the first 0.5 s | fixed 2-s bins [0,2),[2,4),[4,6),[6,8),[8,D): mean level minus anchor, and mean slope (uS/s). A bin depends only on samples up to its own end. |
| ECG | the same R-peak detector as the static extractor (zero-phase *within the crop*) | median HR in the halves [0,5) and [5,D); each half needs >= 2 valid beats |
| Respiration | zero-phase band-pass within the crop | whole-window log excursion range only (a 10-s window holds about 2 breaths; no per-bin cycle measure) |

Arms (identical observations; they differ only in representation):

| Arm | Columns |
|---|---|
| T | personal-history reference (E24C T, exact) |
| S | T + same-crop order-free summaries |
| O | S + per-clip *sorted* bins (the same values, chronology removed) |
| P | S + time-ordered bins |
| P_DONOR | T + S/P features of matched earlier same-session donor clips |

Missing modality: the Delta of that block is 0 for the pair, so the arm falls back to its own history coefficients.
"""
from __future__ import annotations

import time
from collections import Counter
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, find_peaks, resample_poly, sosfilt, sosfilt_zi, sosfiltfilt

from . import e20_temporal as E20T
from . import e24c_ordinal as O
from .raw import definitions as D
from .raw import extract as X
from .raw import guard as G

HORIZON_S = 10.0
END_GUARD = 0.05
MIN_STATIC_S = 6.0
MIN_TEMPORAL_S = 9.5
EDA_RATE = 20
EDA_BIN_STARTS_S = (0.0, 2.0, 4.0, 6.0, 8.0)
ANCHOR_S = 0.5
ECG_HALF_S = 5.0
MIN_BEATS_PER_HALF = 2
Z_CLIP = 5.0
SEED_BOOT = 20261216
N_BOOT = 1000
MARGIN = 0.01
L2_HIST = 1e-6
L2_PHYS = 1e-3
ABSTAIN_COST = 0.35
GATE_PAIR_SHARE = 0.5
GATE_PARTICIPANT_MEAN_SHARE = 0.5
GATE_MIN_PARTICIPANTS = 50

N_EDA_BINS = len(EDA_BIN_STARTS_S)
EDA_LVL = [f"e27_eda_lvl_{k}" for k in range(N_EDA_BINS)]
EDA_DRV = [f"e27_eda_drv_{k}" for k in range(N_EDA_BINS)]
HR_HALF = ["e27_hr_half_0", "e27_hr_half_1"]
BIN_GROUPS = (EDA_LVL, EDA_DRV, HR_HALF)
BIN_COLS = EDA_LVL + EDA_DRV + HR_HALF
STATIC_COLS = ["e27_eda_tonic", "e27_eda_mean", "e27_eda_slope", "e27_hr_median", "e27_rsp_excursion"]
EDA_BLOCK = ["e27_eda_tonic", "e27_eda_mean", "e27_eda_slope"] + EDA_LVL + EDA_DRV
ECG_BLOCK = ["e27_hr_median"] + HR_HALF
RSP_BLOCK = ["e27_rsp_excursion"]
E27_COLS = STATIC_COLS + BIN_COLS
FLAG_COLS = ["e27_window_seconds", "e27_eda_valid", "e27_ecg_valid", "e27_rsp_valid"]
H_COLS = list(O.BASE_ARMS["T"])
ARMS = ("T", "S", "O", "P", "P_DONOR")
# (contrast, minuend arm, subtrahend arm); evaluated on the full operational population ("full") and on the
# complete-temporal population ("u": both target clips carry valid EDA and ECG blocks).
CONTRASTS = {"P_vs_T": ("P", "T"), "S_vs_T": ("S", "T"), "O_vs_T": ("O", "T"), "P_vs_O": ("P", "O"),
             "P_vs_S": ("P", "S"), "O_vs_S": ("O", "S"), "P_vs_P_DONOR": ("P", "P_DONOR")}
POPULATIONS = ("full", "u")


# ------------------------------------------------------------------------------------------------ features (pure)
def eda_trace(conductance_us: np.ndarray, fs: float) -> np.ndarray | None:
    """Causal 20-Hz trace: 50-ms block means (each block uses only its own samples), then a causal 2nd-order 1-Hz
    Butterworth low-pass whose initial state is the steady state at the first block (a function of that block only)."""
    c = np.asarray(conductance_us, float)
    n20 = int(np.floor(len(c) / fs * EDA_RATE))
    if n20 < 1:
        return None
    edges = np.floor(np.arange(n20 + 1) * fs / EDA_RATE).astype(int)
    if np.any(np.diff(edges) <= 0):
        return None
    z = np.add.reduceat(c[:edges[-1]], edges[:-1]) / np.diff(edges)
    sos = butter(2, 1.0, fs=EDA_RATE, output="sos")
    y, _ = sosfilt(sos, z, zi=sosfilt_zi(sos) * z[0])
    return y


def eda_bins(y: np.ndarray) -> tuple[float, list[float], list[float]] | None:
    """Anchor (mean of the first 0.5 s) and fixed-time bins: level minus anchor, mean slope (uS/s).
    Bin k uses y[start_k - 1 : end_k] only; the last bin ends at the crop end."""
    n = len(y)
    a = int(round(ANCHOR_S * EDA_RATE))
    starts = [int(round(s * EDA_RATE)) for s in EDA_BIN_STARTS_S]
    ends = starts[1:] + [n]
    if n < a or any(e - s < 1 for s, e in zip(starts, ends)):
        return None
    anchor = float(np.mean(y[:a]))
    lvl, drv = [], []
    for s, e in zip(starts, ends):
        lvl.append(float(np.mean(y[s:e]) - anchor))
        prev = y[s - 1] if s > 0 else y[0]
        drv.append(float((y[e - 1] - prev) * EDA_RATE / (e - s)))
    return anchor, lvl, drv


def eda_features(window_uv: np.ndarray, fs: float, duration: float) -> tuple[dict[str, float], bool]:
    """window_uv covers exactly [onset, onset + duration). No pre-onset sample is read."""
    out = {c: np.nan for c in EDA_BLOCK}
    v = np.asarray(window_uv, float)
    if duration < MIN_TEMPORAL_S or len(v) != round(duration * fs) or not np.isfinite(v).all():
        return out, False
    outside = ((v / 1e6 < D.CALIBRATION_V[0]) | (v / 1e6 > D.CALIBRATION_V[-1])).mean()
    if outside > .01 or np.mean(np.diff(v) == 0) > .5:
        return out, False
    c = D.conductance(v)
    if not np.isfinite(c).all() or np.ptp(c) < 1e-6:
        return out, False
    y = eda_trace(c, fs)
    if y is None or len(y) < int(np.floor(MIN_TEMPORAL_S * EDA_RATE)):
        return out, False
    b = eda_bins(y)
    if b is None:
        return out, False
    anchor, lvl, drv = b
    out["e27_eda_tonic"] = float(np.log(max(anchor, 1e-3)))
    out["e27_eda_mean"] = float(np.mean(lvl))
    out["e27_eda_slope"] = float(np.mean(drv))
    for k in range(N_EDA_BINS):
        out[EDA_LVL[k]], out[EDA_DRV[k]] = lvl[k], drv[k]
    return out, True


def ecg_beats(signal: np.ndarray, fs: float, duration: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Valid beat times (s from onset) and HR (bpm); the R-peak detector of duration_physiology.ecg (zero-phase
    filtering within the crop only). None if the static extractor's quality rule (>=5 RR, >=80% plausible) fails."""
    s = np.asarray(signal, float)
    n = round(duration * 250)
    if len(s) != round(duration * fs) or not np.isfinite(s).all() or np.std(s) < 1e-8 or duration < 4:
        return None
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(s - np.median(s), ratio.numerator, ratio.denominator, padtype="line")[:n]
    filt = sosfiltfilt(butter(3, (5, 20), fs=250, btype="bandpass", output="sos"), x)
    env = np.convolve(filt ** 2, np.ones(25) / 25, mode="same")
    peaks, _ = find_peaks(env, distance=round(.33 * 250), prominence=.5 * np.std(env[125:-125]))
    peaks = peaks[(peaks > 62) & (peaks < n - 62)]
    peaks = np.unique(np.asarray([p - 20 + np.argmax(abs(filt[p - 20:p + 21])) for p in peaks], dtype=int))
    rr = np.diff(peaks) / 250
    if len(rr) < 5:
        return None
    good = (rr >= .33) & (rr <= 1.8)
    if good.mean() < .8:
        return None
    return peaks[1:][good] / 250.0, 60.0 / rr[good]


def ecg_features(signal: np.ndarray, fs: float, duration: float) -> tuple[dict[str, float], bool]:
    out = {c: np.nan for c in ECG_BLOCK}
    if duration < MIN_TEMPORAL_S:
        return out, False
    b = ecg_beats(signal, fs, duration)
    if b is None:
        return out, False
    times, hr = b
    halves = [times < ECG_HALF_S, times >= ECG_HALF_S]
    if any(int(h.sum()) < MIN_BEATS_PER_HALF for h in halves):
        return out, False
    out["e27_hr_median"] = float(np.median(hr))
    for k, h in enumerate(halves):
        out[HR_HALF[k]] = float(np.median(hr[h]))
    return out, True


def resp_features(signal: np.ndarray, fs: float, duration: float) -> tuple[dict[str, float], bool]:
    """Whole-window log excursion range of the band-passed trace (not a per-cycle breath amplitude)."""
    out = {c: np.nan for c in RSP_BLOCK}
    s = np.asarray(signal, float)
    if duration < MIN_STATIC_S or len(s) != round(duration * fs) or not np.isfinite(s).all() or np.std(s) < 1e-8:
        return out, False
    if np.mean(np.diff(s) == 0) > .8:
        return out, False
    n = round(duration * 20)
    ratio = Fraction(20 / fs).limit_denominator(10000)
    x = resample_poly(s - np.median(s), ratio.numerator, ratio.denominator, padtype="line")[:n]
    y = sosfiltfilt(butter(2, (.05, 1.), btype="bandpass", fs=20, output="sos"), detrend(x), padlen=min(100, n - 1))
    out["e27_rsp_excursion"] = float(np.log(max(float(np.quantile(y, .9) - np.quantile(y, .1)), 1e-8)))
    return out, True


def clip_features(eda: tuple | None, ecg: tuple | None, resp: tuple | None, duration: float) -> dict[str, float]:
    """Each argument: (samples, fs) of the crop [onset, onset + duration), or None if unavailable."""
    row: dict[str, float] = {c: np.nan for c in E27_COLS}
    row["e27_window_seconds"] = float(duration)
    for key, arg, fn in (("eda", eda, eda_features), ("ecg", ecg, ecg_features), ("rsp", resp, resp_features)):
        ok = False
        if arg is not None and len(arg[0]):
            vals, ok = fn(arg[0], arg[1], duration)
            row.update(vals)
        row[f"e27_{key}_valid"] = float(ok)
    return row


# ------------------------------------------------------------------------------------------------ extraction
def _body_signals(reader, streams) -> dict[str, tuple]:
    labels = reader.getSignalLabels()
    eeg_idx = X.indices(streams["eeg"])
    fs, n = float(reader.getSampleFrequency(eeg_idx[0])), int(reader.getNSamples()[eeg_idx[0]])
    sig = {}
    for key, label, units in (("ECG", "ECG", {"mV", "uV", "µV", "μV"}), ("EDA", "GSR", {"uV", "µV", "μV"}),
                              ("Respiration", "Resp", {"AU"})):
        nm = label.casefold()
        if nm not in streams:
            continue
        ch, = X.indices(streams[nm])
        unit = reader.getPhysicalDimension(ch)
        if labels[ch].casefold() != nm or unit not in units:
            continue
        rate = float(reader.getSampleFrequency(ch))
        sig[key] = (ch, rate, min(int(reader.getNSamples()[ch]), round(n / fs * rate)),
                    1000.0 if (key == "ECG" and unit == "mV") else 1.0)
    return sig


def _read(reader, sig, key, start_s, dur_s):
    if key not in sig:
        return None
    ch, rate, cnt, fac = sig[key]
    f0, ln = round(start_s * rate), round(dur_s * rate)
    if f0 < 0 or f0 + ln > cnt or ln <= 0:
        return (np.empty(0), rate)
    return (reader.readSignal(ch, f0, ln) * fac, rate)


def crop_seconds(onset: float, end: float) -> float:
    return float(min(HORIZON_S, end - onset - END_GUARD))


def extract_recording_e27c(rec, cfg) -> tuple[list[dict[str, Any]], dict[str, int], float]:
    begin = time.perf_counter()
    rows, counts, _ = E20T.extract_recording_e20(rec, cfg)
    counts = Counter(counts)
    maps = E20T.json_load_safe(rec.bdf.with_suffix(".record_map"))
    streams = G.allowed_streams(maps["stream_map"])
    G.reset_violations()
    with G.open_reader(rec.bdf, streams) as reader:
        sig = _body_signals(reader, streams)
        for row in rows:
            onset, end = float(row["start_s"]), float(row["end_s"])
            dur = crop_seconds(onset, end)
            if not np.isfinite(dur) or dur < MIN_STATIC_S:
                row.update({c: np.nan for c in E27_COLS})
                row.update({"e27_window_seconds": float(dur), "e27_eda_valid": 0.0, "e27_ecg_valid": 0.0,
                            "e27_rsp_valid": 0.0})
                counts["e27_short_windows"] += 1
                continue
            row.update(clip_features(_read(reader, sig, "EDA", onset, dur), _read(reader, sig, "ECG", onset, dur),
                                     _read(reader, sig, "Respiration", onset, dur), dur))
            for k in ("eda", "ecg", "rsp"):
                counts[f"e27_valid_{k}_rows"] += int(row[f"e27_{k}_valid"] > 0)
            counts["e27_temporal_complete_rows"] += int(row["e27_eda_valid"] > 0 and row["e27_ecg_valid"] > 0)
    counts["eye_access_violations"] = int(counts.get("eye_access_violations", 0)) + int(G.violations())
    return rows, dict(counts), time.perf_counter() - begin


# ------------------------------------------------------------------------------------------------ frame
def frame(trials: Sequence[dict[str, Any]], seed: int = 20261204) -> pd.DataFrame:
    """E22/E24C mounted frame unchanged, plus E27C columns joined on (pid, video, day, order)."""
    from . import e22_calibration as E22
    f = E22.frame(trials, seed=seed)
    look = {}
    for t in trials:
        k = (str(t["participant_id"]), str(t["video"]), int(t.get("day", 1)), float(t.get("order", np.nan)))
        look.setdefault(k, t)
    extra = {c: [] for c in E27_COLS + FLAG_COLS}
    for r in f.itertuples(index=False):
        t = look.get((r.pid, r.video, int(r.day), float(r.order)), {})
        for c in extra:
            v = t.get(c, np.nan)
            extra[c].append(float(v) if v is not None else np.nan)
    for c, v in extra.items():
        f[c] = v
    for c in ("e27_eda_valid", "e27_ecg_valid", "e27_rsp_valid"):
        f[c] = np.where(np.isfinite(f[c]), f[c], 0.0)
    return f


# ------------------------------------------------------------------------------------------------ support (outcome-blind)
def usable_rows(f: pd.DataFrame) -> np.ndarray:
    """A row carries a complete temporal representation iff its EDA and ECG blocks are both valid."""
    return ((f["e27_eda_valid"].to_numpy(float) > 0) & (f["e27_ecg_valid"].to_numpy(float) > 0))


def support(f: pd.DataFrame) -> dict[str, Any]:
    """Pair-level temporal support on the E24C candidate pair set (pos >= QUERY_FROM, different themes), computed
    from pid/day/pos/theme and validity flags only. No rating is read here."""
    u = usable_rows(f)
    win = f["e27_window_seconds"].to_numpy(float) if "e27_window_seconds" in f else np.full(len(f), np.nan)
    per_pid: dict[str, list[int]] = {}
    cand = usable = 0
    for (pid, _day), s in f.assign(_u=u).groupby(["pid", "day"], sort=True):
        q = s[s.pos >= O.QUERY_FROM]
        m = len(q)
        if m < 2:
            continue
        th = q.theme.astype(str)
        c = m * (m - 1) // 2 - int(sum(k * (k - 1) // 2 for k in th.value_counts()))
        qu = q[q._u]
        mu = len(qu)
        uu = mu * (mu - 1) // 2 - int(sum(k * (k - 1) // 2 for k in qu.theme.astype(str).value_counts()))
        cand += c
        usable += uu
        acc = per_pid.setdefault(str(pid), [0, 0])
        acc[0] += c
        acc[1] += uu
    shares = np.array([b / a for a, b in per_pid.values() if a > 0])
    n_with = int(np.sum(shares > 0)) if len(shares) else 0
    pair_share = usable / cand if cand else 0.0
    pmean = float(shares.mean()) if len(shares) else 0.0
    gate = bool(pair_share >= GATE_PAIR_SHARE and pmean >= GATE_PARTICIPANT_MEAN_SHARE and n_with >= GATE_MIN_PARTICIPANTS)
    fin = win[np.isfinite(win)]
    return {
        "rows": int(len(f)), "participants": int(f.pid.nunique()), "sessions": int(f.groupby(["pid", "day"]).ngroups),
        "videos": int(f.video.nunique()), "themes": int(f.theme.astype(str).nunique()),
        "row_valid_share": {k: float(np.mean(f[f"e27_{k}_valid"].to_numpy(float) > 0)) if len(f) else 0.0
                            for k in ("eda", "ecg", "rsp")},
        "row_temporal_complete_share": float(np.mean(u)) if len(f) else 0.0,
        "window_seconds_quantiles": {q: (float(np.quantile(fin, v)) if len(fin) else None)
                                     for q, v in (("min", 0), ("p01", .01), ("p05", .05), ("p10", .1), ("median", .5),
                                                  ("p90", .9), ("p95", .95), ("max", 1))},
        "share_rows_window_ge_temporal_min": float(np.mean(fin >= MIN_TEMPORAL_S)) if len(fin) else 0.0,
        "candidate_pairs": int(cand), "usable_temporal_pairs": int(usable), "pair_share": float(pair_share),
        "participants_with_candidate_pairs": int(len(shares)),
        "participant_mean_share": pmean,
        "participant_min_share": float(shares.min()) if len(shares) else 0.0,
        "participant_p10_share": float(np.quantile(shares, .1)) if len(shares) else 0.0,
        "participants_with_any_usable_pair": n_with,
        "participants_with_share_ge_half": int(np.sum(shares >= .5)) if len(shares) else 0,
        "gate": {"pair_share_min": GATE_PAIR_SHARE, "participant_mean_share_min": GATE_PARTICIPANT_MEAN_SHARE,
                 "participants_with_any_min": GATE_MIN_PARTICIPANTS},
        "gate_passed": gate,
    }


# ------------------------------------------------------------------------------------------------ row matrices
def _row_blocks(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Raw per-row feature matrices with NaN where the modality block is invalid (no imputation)."""
    valid = {"eda": d["e27_eda_valid"].to_numpy(float) > 0, "ecg": d["e27_ecg_valid"].to_numpy(float) > 0,
             "rsp": d["e27_rsp_valid"].to_numpy(float) > 0}
    owner = {c: "eda" for c in EDA_BLOCK} | {c: "ecg" for c in ECG_BLOCK} | {c: "rsp" for c in RSP_BLOCK}

    def mat(cols):
        m = np.column_stack([d[c].to_numpy(float) for c in cols])
        for j, c in enumerate(cols):
            m[~valid[owner[c]], j] = np.nan
        return m

    chrono = mat(BIN_COLS)
    srt = chrono.copy()
    j = 0
    for g in BIN_GROUPS:
        srt[:, j:j + len(g)] = np.sort(chrono[:, j:j + len(g)], axis=1)   # NaN rows stay NaN (whole block invalid)
        j += len(g)
    return {"S": mat(STATIC_COLS), "P": chrono, "O": srt}


def _standardise_blocks(tr: dict[str, np.ndarray], te: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Training-fold mean/sd per column over finite training rows; clipped at +-Z_CLIP; NaN stays NaN."""
    a, b = {}, {}
    for k in tr:
        mu = np.nanmean(np.where(np.isfinite(tr[k]), tr[k], np.nan), axis=0) if len(tr[k]) else 0
        sd = np.nanstd(np.where(np.isfinite(tr[k]), tr[k], np.nan), axis=0) if len(tr[k]) else 1
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        a[k] = np.clip((tr[k] - mu) / sd, -Z_CLIP, Z_CLIP)
        b[k] = np.clip((te[k] - mu) / sd, -Z_CLIP, Z_CLIP)
    return a, b


def donors(d: pd.DataFrame, ia: np.ndarray, ib: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pair-specific wrong-trial donors, selected from positions and validity only (never from outcomes).

    donor(a) = the latest same-session row before a with a complete temporal representation;
    donor(b) = the latest such row before b that is neither a nor donor(a).
    Both donors precede b, so they lie inside the pair's information horizon, and neither is a target clip.
    Returns -1 where no eligible donor exists (that pair's donor Delta is then 0, i.e. history fallback)."""
    pos = d.pos.to_numpy()
    key = list(zip(d.pid.to_numpy(), d.day.to_numpy()))
    sess_rows: dict[Any, np.ndarray] = {}
    for i, k in enumerate(key):
        if usable[i]:
            sess_rows.setdefault(k, []).append(i)
    sess_rows = {k: np.asarray(sorted(v, key=lambda i: pos[i])) for k, v in sess_rows.items()}
    sess_pos = {k: pos[v] for k, v in sess_rows.items()}
    da, db = np.full(len(ia), -1), np.full(len(ia), -1)
    for n, (a, b) in enumerate(zip(ia, ib)):
        k = key[a]
        if k not in sess_rows:
            continue
        rows, ps = sess_rows[k], sess_pos[k]
        j = int(np.searchsorted(ps, pos[a])) - 1
        if j >= 0:
            da[n] = rows[j]
        j = int(np.searchsorted(ps, pos[b])) - 1
        while j >= 0 and (rows[j] == a or rows[j] == da[n]):
            j -= 1
        if j >= 0 and da[n] >= 0:
            db[n] = rows[j]
    bad = (da < 0) | (db < 0)
    da[bad], db[bad] = -1, -1
    return da, db


def fit_logistic_ridge(X_: np.ndarray, y: np.ndarray, w: np.ndarray, lam: np.ndarray, iters: int = 50) -> np.ndarray:
    """Weighted antisymmetric (no intercept) logistic regression, Newton-Raphson, column-specific ridge."""
    w = w / w.sum()
    beta = np.zeros(X_.shape[1])
    for _ in range(iters):
        z = np.clip(X_ @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        gr = X_.T @ (w * (y - p)) - lam * beta
        H = (X_ * (w * p * (1 - p))[:, None]).T @ X_ + np.diag(lam)
        step = np.linalg.solve(H, gr)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def _delta(Z: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    out = Z[ia] - Z[ib]
    return np.where(np.isfinite(out), out, 0.0)


def arm_columns() -> dict[str, list[str]]:
    s = [f"dS_{c}" for c in STATIC_COLS]
    return {"T": H_COLS, "S": H_COLS + s, "O": H_COLS + s + [f"dO_{c}" for c in BIN_COLS],
            "P": H_COLS + s + [f"dP_{c}" for c in BIN_COLS],
            "P_DONOR": H_COLS + [f"dD_{c}" for c in STATIC_COLS + BIN_COLS]}


DELTA_COLS = ([f"dS_{c}" for c in STATIC_COLS] + [f"dP_{c}" for c in BIN_COLS] + [f"dO_{c}" for c in BIN_COLS]
              + [f"dD_{c}" for c in STATIC_COLS + BIN_COLS])


def _attach(pr: pd.DataFrame, Z: dict[str, np.ndarray], u: np.ndarray, d: pd.DataFrame) -> pd.DataFrame:
    ia, ib = pr.ia.to_numpy(), pr.ib.to_numpy()
    cols = {}
    dS, dP, dO = _delta(Z["S"], ia, ib), _delta(Z["P"], ia, ib), _delta(Z["O"], ia, ib)
    for j, c in enumerate(STATIC_COLS):
        cols[f"dS_{c}"] = dS[:, j]
    for j, c in enumerate(BIN_COLS):
        cols[f"dP_{c}"], cols[f"dO_{c}"] = dP[:, j], dO[:, j]
    da, db = donors(d, ia, ib, u)
    ok = da >= 0
    SP = np.column_stack([Z["S"], Z["P"]])
    dD = np.zeros((len(ia), SP.shape[1]))
    if ok.any():
        dD[ok] = _delta(SP, da[ok], db[ok])
    for j, c in enumerate(STATIC_COLS + BIN_COLS):
        cols[f"dD_{c}"] = dD[:, j]
    cols["u_pair"] = u[ia] & u[ib]
    cols["donor_ok"] = ok
    return pd.concat([pr.reset_index(drop=True), pd.DataFrame(cols)], axis=1)


def build(f: pd.DataFrame) -> dict[str, Any]:
    theme_ix = {t: i for i, t in enumerate(sorted(f.theme.astype(str).unique()))}
    f = f.assign(theme=f.theme.astype(str)).reset_index(drop=True)
    arms = arm_columns()
    held, coefs, donor_stats = [], {}, Counter()
    for fold in sorted(f.fold.unique()):
        tr, te = O.fold_norms(f, fold)
        tr = tr.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        te = te.sort_values(["pid", "day", "pos"]).reset_index(drop=True)
        Str, Ste = O.Sessions(tr, theme_ix), O.Sessions(te, theme_ix)
        Ztr, Zte = _standardise_blocks(_row_blocks(Str.d), _row_blocks(Ste.d))
        try:
            ptr, pte = O.pairs(Str), O.pairs(Ste)
        except O.InsufficientData:
            continue
        ptr = _attach(ptr, Ztr, usable_rows(Str.d), Str.d)
        pte = _attach(pte, Zte, usable_rows(Ste.d), Ste.d)
        donor_stats["held_pairs"] += int(len(pte))
        donor_stats["held_pairs_with_donor"] += int(pte.donor_ok.sum())
        ptr = ptr[np.abs(ptr.dr) > O.TIE_TOL]
        y = (ptr.dr > 0).to_numpy(float)
        w = O.participant_weights(ptr.pid.to_numpy())
        coefs[int(fold)] = {}
        for arm, cols in arms.items():
            lam = np.array([L2_HIST if c in H_COLS else L2_PHYS for c in cols])
            beta = fit_logistic_ridge(ptr[cols].to_numpy(float), y, w, lam)
            coefs[int(fold)][arm] = {"n_columns": len(cols), "history": dict(zip(H_COLS, beta[:len(H_COLS)].tolist())),
                                     "phys_l2_norm": float(np.linalg.norm(beta[len(H_COLS):]))}
            pte["p_" + arm] = O.predict(pte[cols].to_numpy(float), beta)
        held.append(pte.drop(columns=DELTA_COLS))
    if not held:
        raise O.InsufficientData("no fold produced held pairs")
    return {"pairs": pd.concat(held, ignore_index=True), "coefs": coefs, "donors": dict(donor_stats)}


# ------------------------------------------------------------------------------------------------ evaluation
class ThemeDesign:
    """Duck-typed O.Design for O.crossed: participant x THEME resampling (descriptive sensitivity)."""

    def __init__(self, dz: O.Design):
        P = dz.P
        th = sorted(set(P.tha) | set(P.thb))
        ix = {t: i for i, t in enumerate(th)}
        self.pi, self.nP, self.w0 = dz.pi, dz.nP, dz.w0
        self.va, self.vb, self.nV = P.tha.map(ix).to_numpy(), P.thb.map(ix).to_numpy(), len(th)


def _decision_loss(p: np.ndarray, y: np.ndarray, cost: float = ABSTAIN_COST) -> tuple[np.ndarray, np.ndarray]:
    act = np.maximum(p, 1 - p) >= 1 - cost
    lc = np.where(np.abs(p - .5) < 1e-12, .5, np.where((p > .5) == (y > .5), 0.0, 1.0))
    return np.where(act, lc, cost), act


def _population(P: pd.DataFrame, n_boot: int, seed: int) -> dict[str, Any]:
    dz = O.Design(P)
    Q = dz.P
    y = (Q.dr > 0).to_numpy(float)
    S = {a: O._scores(Q, a) for a in ARMS}
    arms = {a: {"accuracy": float(np.sum(dz.w0 * S[a][0])), "log_loss": float(np.sum(dz.w0 * S[a][1]))} for a in ARMS}
    diffs = {}
    for k, (a, b) in CONTRASTS.items():
        diffs[k + ":acc"] = S[a][0] - S[b][0]
        diffs[k + ":ll_reduction"] = S[b][1] - S[a][1]
    con = O.crossed(dz, diffs, n_boot, seed=seed)
    pT, pP, pO = Q.p_T.to_numpy(float), Q.p_P.to_numpy(float), Q.p_O.to_numpy(float)
    lT, _ = _decision_loss(pT, y)
    lP, aP = _decision_loss(pP, y)
    lO, _ = _decision_loss(pO, y)

    def channels(pa, pb, la, lb):
        sa, sb = pa > .5, pb > .5
        flip = sa != sb
        g = S[la][1] - S[lb][1]
        return {"reversal_share": float(np.sum(dz.w0 * flip)),
                "correct_reversal": float(np.sum(dz.w0 * (flip & (sb == (y > .5))))),
                "incorrect_reversal": float(np.sum(dz.w0 * (flip & (sb != (y > .5))))),
                "ll_reduction_changed": float(np.sum(dz.w0 * g * flip)),
                "ll_reduction_unchanged": float(np.sum(dz.w0 * g * ~flip))}

    usable = Q.u_pair.to_numpy(bool)
    shares = Q.assign(_u=usable).groupby("pid")._u.mean().to_numpy(float)
    return {"design": dz.summary() | {"usable_temporal_pairs": int(usable.sum()),
                                      "usable_temporal_pair_share": float(usable.mean()) if len(Q) else 0.0,
                                      "participant_mean_usable_share": float(shares.mean()) if len(shares) else 0.0,
                                      "pairs_with_donor": int(Q.donor_ok.sum())},
            "arms": arms, "contrasts": con,
            "decision_loss": {"T": float(np.sum(dz.w0 * lT)), "P": float(np.sum(dz.w0 * lP)),
                              "O": float(np.sum(dz.w0 * lO)), "coverage_P": float(np.sum(dz.w0 * aP))},
            "channels": {"P_vs_T": channels(pT, pP, "T", "P"), "P_vs_O": channels(pO, pP, "O", "P")},
            "theme_sensitivity": O.crossed(ThemeDesign(dz), {k: diffs[k] for k in ("P_vs_T:acc", "P_vs_O:acc")},
                                           n_boot, seed=seed + 7)}


def evaluate(f: pd.DataFrame, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    sup = support(f)   # outcome-blind gate, computed before any outcome is used
    if not sup["gate_passed"]:
        return {"status": "computed", "support": sup, "insufficient_temporal_support": True}
    B = build(f)
    P = B["pairs"]
    full = _population(P, n_boot, SEED_BOOT)
    u = _population(P[P.u_pair.to_numpy(bool)].reset_index(drop=True), n_boot, SEED_BOOT + 1)
    return {"status": "computed", "support": sup, "insufficient_temporal_support": False,
            "populations": {"full": full, "u": u}, "donor_accounting": B["donors"], "coefficients": B["coefs"],
            "frozen": {"margin": MARGIN, "n_boot": n_boot, "l2_hist": L2_HIST, "l2_phys": L2_PHYS,
                       "abstain_cost": ABSTAIN_COST}}


def _lab(c: dict, base: str, minuend: str, donor_key: str) -> str:
    acc, ll, don = c[f"{base}:acc"], c[f"{base}:ll_reduction"], c[donor_key]
    if acc["ci95"][1] < MARGIN:
        return f"{minuend}_gain_excluded"
    if acc["mean"] >= MARGIN and acc["ci95"][0] > 0 and ll["ci95"][0] > 0:
        return f"{minuend}_gain_supported" if don["ci95"][0] > 0 else f"{minuend}_gain_not_trial_specific"
    return f"{minuend}_inconclusive"


def decide(a: dict[str, Any]) -> dict[str, Any]:
    """Two frozen labels: Q1 physiology beyond history (full population, P vs T); Q2 temporal order beyond the
    order-insensitive representation of the same values (complete-temporal population, P vs O)."""
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        return {"status": "decided", "label": "rejected_stage0_gate", "label_physiology": "rejected_stage0_gate",
                "label_temporal": "rejected_stage0_gate"}
    if a.get("insufficient_temporal_support"):
        return {"status": "decided", "label": "insufficient_temporal_support",
                "label_physiology": "insufficient_temporal_support", "label_temporal": "insufficient_temporal_support"}
    cf, cu = a["populations"]["full"]["contrasts"], a["populations"]["u"]["contrasts"]
    q1 = _lab(cf, "P_vs_T", "same_horizon_physiology", "P_vs_P_DONOR:acc")
    q2 = _lab(cu, "P_vs_O", "temporal_order", "P_vs_P_DONOR:acc")
    return {"status": "decided", "label": q2, "label_physiology": q1, "label_temporal": q2}


def evaluate_e27c(trials, *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    return evaluate(frame(trials, seed=seed), n_boot=n_boot)
