"""E26C: full-clip, time-resolved body physiology with direct ordinal supervision (FREEZE_E26C.md).

Extraction:
    `extract_recording_e26c` runs the frozen E20 extractor unchanged, which keeps E20's valid-trial rule, E24C's static
    features and hence identical E24C Part M pairs. It then makes one additional guarded pass over the body channels
    only (ECG, GSR, Resp; never EEG for features, never eye) and adds the E26C crop-first features to each row.

Analysis:
    `evaluate` reuses `e24c_ordinal` (fold norms, sessions, pairs, design, crossed bootstrap) for the history block, and
    fits physiology as within-session differences with direct pairwise logistic supervision.
"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from fractions import Fraction
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfilt, sosfilt_zi, sosfiltfilt

from . import e20_temporal as E20T
from . import e24c_ordinal as O
from .raw import definitions as D
from .raw import extract as X
from .raw import guard as G

N_BINS = 6
MIN_SECONDS = 12.0
MAX_SECONDS = 120.0
END_GUARD = 0.05
EDA_PRE = 2.0
SEED_PERM = 20261215
SEED_BOOT = 20261214
N_BOOT = 1000
MARGIN = 0.01
L2_HIST = 1e-6
L2_PHYS = 1e-3
ABSTAIN_COST = 0.35
MIN_TEMPORAL_SUPPORT = 0.5

BIN_KINDS = ("eda_lvl", "eda_drv", "hr_shape", "rsp_shape")
BIN_COLS = [f"e26_{k}_{i}" for k in BIN_KINDS for i in range(N_BINS)]
POOL_COLS = ["e26_eda_lvl_all", "e26_eda_drv_all", "e26_hr_all", "e26_rsp_amp_all"]
E26_COLS = BIN_COLS + POOL_COLS
STATIC_BODY = list(D.ECG_COLS) + list(D.G_COLS) + list(D.RESP_COLS)
H_COLS = ["x_norm", "x_pos", "x_scale", "x_trend", "x_taste"]
ARMS = ("T", "PS", "PT", "PT_PERM", "PT_WRONG")
CONTRASTS = {"PT_vs_T": ("PT", "T"), "PS_vs_T": ("PS", "T"), "PT_vs_PS": ("PT", "PS"),
             "PT_vs_PT_PERM": ("PT", "PT_PERM"), "PT_vs_PT_WRONG": ("PT", "PT_WRONG"),
             "PT_WRONG_vs_T": ("PT_WRONG", "T")}


# ------------------------------------------------------------------------------------------------ features (pure)
def _slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log1p(np.abs(x))


def _bin_edges(n: int) -> np.ndarray:
    return np.round(np.linspace(0, n, N_BINS + 1)).astype(int)


def eda_features(window_uv: np.ndarray, fs: float, duration: float) -> dict[str, float]:
    """window_uv covers [onset - 2 s, onset + duration). Causal at the bin level: 50 ms block means + causal low-pass."""
    out = {c: np.nan for c in E26_COLS if c.startswith("e26_eda")}
    v = np.asarray(window_uv, float)
    need = round((duration + EDA_PRE) * fs)
    if duration < MIN_SECONDS or len(v) != need or not np.isfinite(v).all():
        return out
    video = v[round(EDA_PRE * fs):]
    outside = ((video / 1e6 < D.CALIBRATION_V[0]) | (video / 1e6 > D.CALIBRATION_V[-1])).mean()
    if outside > .01 or np.mean(np.diff(video) == 0) > .5:
        return out
    c = D.conductance(v)
    n20 = int(np.floor(len(c) / fs * 20))
    edges = np.floor(np.arange(n20 + 1) * fs / 20).astype(int)
    if n20 < round((duration + EDA_PRE) * 20) - 1 or np.any(np.diff(edges) <= 0):
        return out
    z = np.add.reduceat(c[:edges[-1]], edges[:-1]) / np.diff(edges)   # 50 ms block means (each uses its block only)
    sos = butter(2, 1.0, fs=20, output="sos")
    y, _ = sosfilt(sos, z, zi=sosfilt_zi(sos) * z[0])                   # causal low-pass
    pre = round(EDA_PRE * 20)
    base = float(np.mean(y[:pre]))
    clip = y[pre:pre + int(np.floor(duration * 20))]
    if len(clip) < MIN_SECONDS * 20 or np.ptp(y) < 1e-9:
        return out
    e = _bin_edges(len(clip))
    dif = np.diff(np.r_[y[pre - 1], clip])
    for i in range(N_BINS):
        seg = slice(e[i], e[i + 1])
        out[f"e26_eda_lvl_{i}"] = float(_slog(np.mean(clip[seg]) - base))
        out[f"e26_eda_drv_{i}"] = float(_slog(np.maximum(dif[seg], 0).sum() / ((e[i + 1] - e[i]) / 20)))
    out["e26_eda_lvl_all"] = float(_slog(np.mean(clip) - base))
    out["e26_eda_drv_all"] = float(_slog(np.maximum(dif, 0).sum() / (len(clip) / 20)))
    return out


def ecg_features(signal: np.ndarray, fs: float, duration: float) -> dict[str, float]:
    """R-peak detector of duration_physiology.ecg applied to the full crop (zero-phase within the crop only)."""
    out = {c: np.nan for c in E26_COLS if c.startswith("e26_hr")}
    s = np.asarray(signal, float)
    n = round(duration * 250)
    if duration < MIN_SECONDS or len(s) != round(duration * fs) or not np.isfinite(s).all() or np.std(s) < 1e-8:
        return out
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(s - np.median(s), ratio.numerator, ratio.denominator, padtype="line")[:n]
    filt = sosfiltfilt(butter(3, (5, 20), fs=250, btype="bandpass", output="sos"), x)
    env = np.convolve(filt ** 2, np.ones(25) / 25, mode="same")
    peaks, _ = find_peaks(env, distance=round(.33 * 250), prominence=.5 * np.std(env[125:-125]))
    peaks = peaks[(peaks > 62) & (peaks < n - 62)]
    peaks = np.unique(np.asarray([p - 20 + np.argmax(abs(filt[p - 20:p + 21])) for p in peaks], dtype=int))
    rr = np.diff(peaks) / 250
    if len(rr) < 5:
        return out
    good = (rr >= .33) & (rr <= 1.8)
    if good.mean() < .8:
        return out
    times, hr = peaks[1:][good] / 250, 60 / rr[good]
    med = float(np.median(hr))
    e = np.linspace(0, duration, N_BINS + 1)
    for i in range(N_BINS):
        m = (times >= e[i]) & (times < e[i + 1])
        out[f"e26_hr_shape_{i}"] = float(np.median(hr[m]) - med) if m.any() else np.nan
    out["e26_hr_all"] = med
    return out


def resp_features(signal: np.ndarray, fs: float, duration: float) -> dict[str, float]:
    out = {c: np.nan for c in E26_COLS if c.startswith("e26_rsp")}
    s = np.asarray(signal, float)
    if duration < MIN_SECONDS or len(s) != round(duration * fs) or not np.isfinite(s).all() or np.std(s) < 1e-8:
        return out
    if np.mean(np.diff(s) == 0) > .8:
        return out
    n = round(duration * 20)
    ratio = Fraction(20 / fs).limit_denominator(10000)
    x = resample_poly(s - np.median(s), ratio.numerator, ratio.denominator, padtype="line")[:n]
    y = sosfiltfilt(butter(2, (.05, 1.), btype="bandpass", fs=20, output="sos"), x - np.mean(x), padlen=min(100, n - 1))
    amp = max(float(np.quantile(y, .9) - np.quantile(y, .1)), 1e-8)
    e = _bin_edges(n)
    for i in range(N_BINS):
        seg = y[e[i]:e[i + 1]]
        a = max(float(np.quantile(seg, .9) - np.quantile(seg, .1)), 1e-8)
        out[f"e26_rsp_shape_{i}"] = float(np.log(a / amp))
    out["e26_rsp_amp_all"] = float(np.log1p(amp))
    return out


def clip_features(eda: tuple | None, ecg: tuple | None, resp: tuple | None, duration: float) -> dict[str, float]:
    """Each argument: (samples, fs) of the crop, or None if the modality is unavailable."""
    row = {c: np.nan for c in E26_COLS}
    if eda is not None:
        row.update(eda_features(eda[0], eda[1], duration))
    if ecg is not None:
        row.update(ecg_features(ecg[0], ecg[1], duration))
    if resp is not None:
        row.update(resp_features(resp[0], resp[1], duration))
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


def extract_recording_e26c(rec, cfg) -> tuple[list[dict[str, Any]], dict[str, int], float]:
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
            dur = min(end - onset - END_GUARD, MAX_SECONDS)
            row["e26_window_seconds"] = float(dur)
            if not np.isfinite(dur) or dur < MIN_SECONDS:
                row.update({c: np.nan for c in E26_COLS})
                counts["e26_short_windows"] += 1
                continue
            row.update(clip_features(_read(reader, sig, "EDA", onset - EDA_PRE, dur + EDA_PRE),
                                     _read(reader, sig, "ECG", onset, dur),
                                     _read(reader, sig, "Respiration", onset, dur), dur))
            for mod, cols in (("eda", [c for c in E26_COLS if "eda" in c]), ("hr", [c for c in E26_COLS if "_hr_" in c]),
                              ("rsp", [c for c in E26_COLS if "rsp" in c])):
                counts[f"e26_valid_{mod}_rows"] += int(any(np.isfinite(row[c]) for c in cols))
    counts["eye_access_violations"] = int(counts.get("eye_access_violations", 0)) + int(G.violations())
    return rows, dict(counts), time.perf_counter() - begin


# ------------------------------------------------------------------------------------------------ frame
def frame(trials: Sequence[dict[str, Any]], seed: int = 20261204) -> pd.DataFrame:
    """E22/E24C mounted frame unchanged, plus E26C columns joined on (pid, video, day, order)."""
    from . import e22_calibration as E22
    f = E22.frame(trials, seed=seed)
    look = {}
    for t in trials:
        k = (str(t["participant_id"]), str(t["video"]), int(t.get("day", 1)), float(t.get("order", np.nan)))
        look.setdefault(k, t)
    extra = {c: [] for c in E26_COLS + ["e26_window_seconds"]}
    for r in f.itertuples(index=False):
        t = look.get((r.pid, r.video, int(r.day), float(r.order)), {})
        for c in extra:
            extra[c].append(float(t.get(c, np.nan)))
    for c, v in extra.items():
        f[c] = v
    return f


def bin_permutations(f: pd.DataFrame) -> np.ndarray:
    """One fixed pseudo-random permutation of the N_BINS bins per row, keyed by (pid, day, pos) only."""
    out = np.empty((len(f), N_BINS), dtype=int)
    for j, (pid, day, pos) in enumerate(zip(f.pid, f.day, f.pos)):
        h = hashlib.sha256(f"{SEED_PERM}:{pid}:{day}:{pos}".encode()).digest()
        out[j] = np.random.default_rng(int.from_bytes(h[:8], "little")).permutation(N_BINS)
    return out


def permuted_bins(f: pd.DataFrame) -> pd.DataFrame:
    """PT_PERM: the same per-clip permutation applied to all four modalities' bin features."""
    g = f.copy()
    perm = bin_permutations(f)
    for k in BIN_KINDS:
        src = [f"e26_{k}_{i}" for i in range(N_BINS)]
        g[src] = np.take_along_axis(f[src].to_numpy(float), perm, axis=1)
    return g


def wrong_trial(f: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """PT_WRONG: physiology of the cyclic next position within the same session."""
    g = f.sort_values(["pid", "day", "pos"]).copy()
    for c in cols:
        g[c] = g.groupby(["pid", "day"])[c].transform(lambda s: np.roll(s.to_numpy(), -1))
    return g.loc[f.index]


# ------------------------------------------------------------------------------------------------ fitting
def fit_logistic_ridge(X_: np.ndarray, y: np.ndarray, w: np.ndarray, lam: np.ndarray, iters: int = 50) -> np.ndarray:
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


def _standardise(tr: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> tuple[dict, dict]:
    a, b = {}, {}
    for c in cols:
        x = tr[c].to_numpy(float)
        fin = np.isfinite(x)
        med = float(np.median(x[fin])) if fin.any() else 0.0
        xt = np.where(fin, x, med)
        mu, sd = float(xt.mean()), float(xt.std())
        sd = sd if sd > 1e-12 else 1.0
        xe = te[c].to_numpy(float)
        a[c] = (xt - mu) / sd
        b[c] = (np.where(np.isfinite(xe), xe, med) - mu) / sd
    return a, b


def arm_columns() -> dict[str, list[str]]:
    ps = [f"d_s_{c}" for c in STATIC_BODY + POOL_COLS]
    return {"T": H_COLS, "PS": H_COLS + ps, "PT": H_COLS + ps + [f"d_s_{c}" for c in BIN_COLS],
            "PT_PERM": H_COLS + ps + [f"d_p_{c}" for c in BIN_COLS],
            "PT_WRONG": H_COLS + [f"d_w_{c}" for c in STATIC_BODY + E26_COLS]}


def build(f: pd.DataFrame) -> dict[str, Any]:
    theme_ix = {t: i for i, t in enumerate(sorted(f.theme.astype(str).unique()))}
    f = f.assign(theme=f.theme.astype(str)).reset_index(drop=True)
    phys = STATIC_BODY + E26_COLS
    fp = permuted_bins(f)
    fw = wrong_trial(f, phys)
    arms = arm_columns()
    held, coefs = [], {}
    for fold in sorted(f.fold.unique()):
        tr, te = O.fold_norms(f, fold)
        ptr_, pte_ = O.fold_norms(fp, fold)
        wtr_, wte_ = O.fold_norms(fw, fold)
        order_tr = tr.sort_values(["pid", "day", "pos"]).index
        order_te = te.sort_values(["pid", "day", "pos"]).index
        sc_tr, sc_te = {}, {}
        for tag, (a_tr, a_te), cols in (("s", (tr, te), phys), ("p", (ptr_, pte_), BIN_COLS), ("w", (wtr_, wte_), phys)):
            za, zb = _standardise(a_tr.loc[order_tr], a_te.loc[order_te], cols)
            sc_tr.update({f"d_{tag}_{c}": v for c, v in za.items()})
            sc_te.update({f"d_{tag}_{c}": v for c, v in zb.items()})
        tr = tr.loc[order_tr].reset_index(drop=True)
        te = te.loc[order_te].reset_index(drop=True)
        Str, Ste = O.Sessions(tr, theme_ix, sc_tr), O.Sessions(te, theme_ix, sc_te)
        try:
            ptr, pte = O.pairs(Str), O.pairs(Ste)
        except O.InsufficientData:
            continue
        ptr = ptr[np.abs(ptr.dr) > O.TIE_TOL]
        y = (ptr.dr > 0).to_numpy(float)
        w = O.participant_weights(ptr.pid.to_numpy())
        coefs[int(fold)] = {}
        for arm, cols in arms.items():
            lam = np.array([L2_HIST if c in H_COLS else L2_PHYS for c in cols])
            beta = fit_logistic_ridge(ptr[cols].to_numpy(float), y, w, lam)
            coefs[int(fold)][arm] = {"n_columns": len(cols), "history": dict(zip(cols[:5], beta[:5].tolist())),
                                     "phys_l2_norm": float(np.linalg.norm(beta[5:]))}
            pte["p_" + arm] = O.predict(pte[cols].to_numpy(float), beta)
        held.append(pte.drop(columns=[c for c in pte.columns if c.startswith("d_")]))
    if not held:
        raise O.InsufficientData("no fold produced held pairs")
    return {"pairs": pd.concat(held, ignore_index=True), "coefs": coefs}


# ------------------------------------------------------------------------------------------------ evaluation
class ThemeDesign:
    """Duck-typed O.Design for O.crossed: participant x THEME resampling (descriptive sensitivity)."""

    def __init__(self, dz: O.Design):
        P = dz.P
        th = sorted(set(P.tha) | set(P.thb))
        ix = {t: i for i, t in enumerate(th)}
        self.pi, self.nP, self.w0 = dz.pi, dz.nP, dz.w0
        self.va, self.vb, self.nV = P.tha.map(ix).to_numpy(), P.thb.map(ix).to_numpy(), len(th)


def _decision_loss(p, y, cost=ABSTAIN_COST):
    act = np.maximum(p, 1 - p) >= 1 - cost
    lc = np.where((p >= .5) == (y > .5), 0.0, 1.0)
    return np.where(act, lc, cost), act


def evaluate(f: pd.DataFrame, *, n_boot: int = N_BOOT) -> dict[str, Any]:
    support = float(np.mean(np.isfinite(f[E26_COLS].to_numpy(float)).any(axis=1))) if len(f) else 0.0
    win = f["e26_window_seconds"].to_numpy(float)
    diag = {"rows": int(len(f)), "rows_with_any_e26_modality": support,
            "window_seconds_quantiles": [float(np.nanquantile(win, q)) if np.isfinite(win).any() else None
                                         for q in (0, .1, .5, .9, 1)],
            "share_rows_window_ge_min": float(np.mean(win >= MIN_SECONDS)) if len(win) else 0.0,
            "valid_share": {m: float(np.mean(np.isfinite(f[[c for c in E26_COLS if t in c]].to_numpy(float)).any(axis=1)))
                            for m, t in (("eda", "eda"), ("ecg", "_hr_"), ("resp", "rsp"))}}
    if support < MIN_TEMPORAL_SUPPORT:
        return {"status": "computed", "support": diag, "insufficient_temporal_support": True}
    B = build(f)
    dz = O.Design(B["pairs"])
    P = dz.P
    y = (P.dr > 0).to_numpy(float)
    S = {a: O._scores(P, a) for a in ARMS}
    arms = {a: {"accuracy": float(np.sum(dz.w0 * S[a][0])), "log_loss": float(np.sum(dz.w0 * S[a][1]))} for a in ARMS}
    diffs = {}
    for k, (a, b) in CONTRASTS.items():
        diffs[k + ":acc"] = S[a][0] - S[b][0]
        diffs[k + ":ll_reduction"] = S[b][1] - S[a][1]
    pT, pP = P.p_T.to_numpy(float), P.p_PT.to_numpy(float)
    lT, _ = _decision_loss(pT, y)
    lP, aP = _decision_loss(pP, y)
    diffs["PT_vs_T:decision_loss_reduction"] = lT - lP
    con = O.crossed(dz, diffs, n_boot, seed=SEED_BOOT)
    theme = O.crossed(ThemeDesign(dz), {k: diffs[k] for k in ("PT_vs_T:acc", "PT_vs_T:ll_reduction")}, n_boot,
                      seed=SEED_BOOT + 1)
    sT, sP = pT > .5, pP > .5
    flip = sT != sP
    g = S["T"][1] - S["PT"][1]
    channels = {"reversal_share": float(np.sum(dz.w0 * flip)),
                "correct_reversal": float(np.sum(dz.w0 * (flip & (sP == (y > .5))))),
                "incorrect_reversal": float(np.sum(dz.w0 * (flip & (sP != (y > .5))))),
                "ll_reduction_changed": float(np.sum(dz.w0 * g * flip)),
                "ll_reduction_unchanged": float(np.sum(dz.w0 * g * ~flip)),
                "decision_loss": {"T": float(np.sum(dz.w0 * lT)), "PT": float(np.sum(dz.w0 * lP))},
                "coverage_PT": float(np.sum(dz.w0 * aP))}
    return {"status": "computed", "support": diag, "insufficient_temporal_support": False,
            "design": dz.summary(), "arms": arms, "contrasts": con, "theme_sensitivity": theme,
            "channels": channels, "coefficients": B["coefs"]}


def decide(a: dict[str, Any]) -> dict[str, Any]:
    if not bool((a.get("stage0") or {}).get("stage0_passed", False)):
        return {"status": "decided", "label": "rejected_stage0_gate"}
    if a.get("insufficient_temporal_support"):
        return {"status": "decided", "label": "insufficient_temporal_support"}
    c = a["contrasts"]
    acc, ll = c["PT_vs_T:acc"], c["PT_vs_T:ll_reduction"]
    if acc["ci95"][1] < MARGIN:
        lab = "temporal_physiology_ordering_gain_excluded"
    elif (acc["mean"] >= MARGIN and acc["ci95"][0] > 0 and ll["ci95"][0] > 0
          and c["PT_vs_PT_WRONG:acc"]["ci95"][0] > 0):
        temporal = c["PT_vs_PS:acc"]["ci95"][0] > 0 and c["PT_vs_PT_PERM:acc"]["ci95"][0] > 0
        lab = "temporal_physiology_ordering_gain_supported" if temporal else "physiology_ordering_gain_not_temporal_specific"
    else:
        lab = "inconclusive"
    return {"status": "decided", "label": lab}


def evaluate_e26c(trials, *, seed: int = 20261204, n_boot: int = N_BOOT) -> dict[str, Any]:
    return evaluate(frame(trials, seed=seed), n_boot=n_boot)
