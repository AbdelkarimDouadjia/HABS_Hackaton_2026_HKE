"""Campaign E14: why nominally scale-invariant EEG targets change under sensor gain (FREEZE_E14.md).

Wraps the production EEG function inside the production extractor (never replaces it). For every trial window it
recomputes the features under gain with recomputed gates (B), with the original mask held fixed (C), and with two
scale-free gates (E relative, F hybrid), and probes artifact rejection with synthetic corruptions on the real window.
Runs on the HABS organizer mount only after explicit owner approval. Outputs aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from threadpoolctl import threadpool_limits

from . import campaign_e13 as C13
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import study
from .method import calibration as cal
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import definitions as D
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e14_study.json"
COVERAGE = "PHYSIOTRUST_E14_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1800, "analysis_seconds": 1200, "finalize_seconds": 90}
WORKERS = 16
GAINS = (0.5, 0.71, 1.41, 2.0)
TARGETS = list(cal.TARGETS["EEG"])
TIDX = [D.E_COLS.index(t) for t in TARGETS]
TOL = 0.05
EXACT = 1e-6
REL = (0.1, 10.0)
PTP_REL = 15.0
HYB_FLAT, HYB_RAIL = 0.05, 1000.0
INSTRUMENT_EVERY = 3  # A2: trial calls with index % 3 == 0 within each recording
ANCHOR_EVERY = 30  # A2: every tenth instrumented trial
ANCHOR_GAINS = (0.5, 2.0)
CORRUPTIONS = ("flat", "noise", "spike", "clip", "offset", "noise4", "nearflat")  # A3: two sub-threshold probes
Q_GATED = ("spike", "noise4", "nearflat")  # A3: probes that can discriminate gates; flat/noise/clip reported
GATES = ("A", "E", "F")
MIN_TRIALS = 1000
BOOT, BOOT_SEED = 2000, 14
SOS = butter(4, (1, 40), fs=250, btype="bandpass", output="sos")


def code_manifest() -> dict:
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E14.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= EEG pipeline split at the quality mask
def preprocess(signal, fs, duration):
    """duration_physiology.eeg up to the band-pass (resample to 250 Hz, zero-phase 1-40 Hz). None = missing."""
    if duration < 4:
        return None
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(signal, ratio.numerator, ratio.denominator, axis=1)[:, :round(duration * 250)]
    if not np.isfinite(x).all():
        return None
    return sosfiltfilt(SOS, x, axis=1)


def blocks_of(x, duration):
    starts = range(1, int(np.floor(duration - .5)))
    return np.stack([x[:, s * 250:(s + 1) * 250] for s in starts])


def gate(blocks, kind: str):
    """Quality mask before the row rule, and the original gate's components (for attribution)."""
    std, ptp = blocks.std(axis=2), np.ptp(blocks, axis=2)  # (blocks, channels)
    med = np.median(std, axis=1, keepdims=True)  # per block: median std across channels (as production)
    rel = (std >= REL[0] * med) & (std <= REL[1] * med)
    comps = {}
    if kind == "A":
        comps = {"lo": std >= .5, "hi": std <= 80, "ptp": ptp <= 150}
        good = comps["lo"] & comps["hi"] & comps["ptp"] & (std >= .1 * med) & (std <= 10 * med)
    else:  # A1: the production relative gate unchanged, plus a scale-free peak-to-peak limit
        good = rel & (ptp <= PTP_REL * med)
        if kind == "F":
            good &= (std >= HYB_FLAT) & (ptp <= HYB_RAIL)
    return good, comps


def row_rule(good):
    good = good.copy()
    good[good.mean(axis=1) < .5] = False
    return good


def features(blocks, good, names):
    """duration_physiology.eeg after the mask: reference, Welch band powers, region and electrode medians."""
    missing = np.full(len(D.E_COLS), np.nan)
    if good.any(axis=1).sum() < min(4, len(blocks)):
        return missing
    reference = np.stack([np.median(b[g], axis=0) if g.any() else np.zeros(250) for b, g in zip(blocks, good)])
    blocks = blocks - reference[:, None, :]
    freq, power = welch(blocks, fs=250, nperseg=250, axis=2)
    total_mask = (freq >= 1) & (freq <= 40)
    total = np.trapezoid(power[:, :, total_mask], freq[total_mask], axis=2)
    bp = np.stack([np.trapezoid(power[:, :, (freq >= lo) & (freq < hi)], freq[(freq >= lo) & (freq < hi)], axis=2)
                   for lo, hi in D.BANDS], axis=2)
    absolute = np.log10(np.maximum(bp, 1e-12))
    relative = np.log10(np.maximum(bp / np.maximum(total[:, :, None], 1e-12), 1e-12))
    absolute[~good] = np.nan
    relative[~good] = np.nan

    def median_finite(v):
        v = np.asarray(v).ravel()
        return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan

    values, split = [], len(blocks) // 2
    for region in D.REGIONS:
        use = np.array([name in region for name in names])
        for band in range(5):
            a, r = absolute[:, use, band], relative[:, use, band]
            values.extend([median_finite(a), median_finite(r), median_finite(a[split:]) - median_finite(a[:split])])
    for name in D.ELECTRODES:
        for band in (2, 3):
            values.append(median_finite(relative[:, np.array([n == name for n in names]), band]))
    return np.asarray(values)


def variant(blocks, names, kind="A", mask=None):
    """(values, final mask). `mask` holds a final mask fixed (condition C)."""
    good = row_rule(gate(blocks, kind)[0]) if mask is None else mask
    return features(blocks, good, names), good


# ================================================================= per-trial diagnostics
def _d(a, b):
    return [float(b[j] - a[j]) if np.isfinite(a[j]) and np.isfinite(b[j]) else np.nan for j in TIDX]


def _avail(a, b):
    return [float(np.isfinite(a[j]) != np.isfinite(b[j])) for j in TIDX]


def _put(out, prefix, vals):
    for t, v in zip(TARGETS, vals):
        out[f"{prefix}_{t}"] = v


def corrupt(signal, kind: str, ch: int, blk: int, fs: float):
    y = np.array(signal, dtype=float, copy=True)
    if kind == "flat":
        y[ch] = 0.0
    elif kind == "noise":
        y[ch] = y[ch] * 20.0
    elif kind == "noise4":
        y[ch] = y[ch] * 4.0
    elif kind == "nearflat":
        y[ch] = y[ch] * 0.02
    elif kind == "spike":
        a = int(round((blk + 1.4) * fs))  # block b covers seconds [b+1, b+2); A3: pulse away from the block edges
        y[ch, a:a + int(round(0.05 * fs))] += 400.0
    elif kind == "clip":
        lo, hi = np.percentile(y[ch], (10, 90))
        y[ch] = np.clip(y[ch], lo, hi)
    elif kind == "offset":
        y[ch] = y[ch] + 1000.0
    return y


def trial_diag(signal, names, fs, duration, call_index: int, production, original_eeg) -> dict:
    out = {"e14_instrumented": 1.0}
    x = preprocess(signal, fs, duration)
    if x is None:
        out["e14_preprocess_missing"] = 1.0
        return out
    blocks = blocks_of(x, duration)
    base, mask_a = variant(blocks, names, "A")
    out["e14_parity_max"] = float(np.nanmax(np.abs(base - production))) if np.isfinite(base).any() else 0.0
    out["e14_parity_nan"] = float((np.isfinite(base) != np.isfinite(production)).sum())
    std, ptp = blocks.std(axis=2), np.ptp(blocks, axis=2)
    near = ((std >= .25) & (std <= 1)) | ((std >= 40) & (std <= 160)) | ((ptp >= 75) & (ptp <= 300))
    out["e14_near_gate_share"] = float(near.mean())
    out["e14_quality"] = float(mask_a.mean())
    raw_a, comps_a = gate(blocks, "A")
    elig_a = mask_a.any(axis=1)
    nat = {k: variant(blocks, names, k) for k in ("E", "F")}
    for k, (v, m) in nat.items():
        _put(out, f"e14_{k}_1_vsA", _d(base, v))
        _put(out, f"e14_{k}_1_vsA_avail", _avail(base, v))
        union = (m | mask_a).sum()
        out[f"e14_{k}_1_jaccard"] = float((m & mask_a).sum() / union) if union else 1.0
    for g in GAINS:
        bg = blocks * g
        vb, mb = variant(bg, names, "A")
        raw_b, comps_b = gate(bg, "A")
        _put(out, f"e14_B_{g}", _d(base, vb))
        _put(out, f"e14_B_{g}_avail", _avail(base, vb))
        out[f"e14_B_{g}_cells"] = float((mb != mask_a).sum())
        for c in ("lo", "hi", "ptp"):
            out[f"e14_B_{g}_flip_{c}"] = float((comps_b[c] != comps_a[c]).sum())
        out[f"e14_B_{g}_rowrule"] = float(((raw_b != mb) != (raw_a != mask_a)).any(axis=1).sum())
        out[f"e14_B_{g}_elig"] = float((mb.any(axis=1) != elig_a).sum())
        vc, _ = variant(bg, names, "A", mask=mask_a)
        _put(out, f"e14_C_{g}", _d(base, vc))
        for k in ("E", "F"):
            vk, _ = variant(bg, names, k)
            _put(out, f"e14_{k}_{g}", _d(nat[k][0], vk))
            _put(out, f"e14_{k}_{g}_avail", _avail(nat[k][0], vk))
    if call_index % ANCHOR_EVERY == 0:
        worst, nan_mismatch = 0.0, 0.0
        for g in ANCHOR_GAINS:
            prod_g, _ = original_eeg(np.asarray(signal) * g, names, fs, duration)
            vb, _ = variant(blocks * g, names, "A")
            fin = np.isfinite(prod_g) & np.isfinite(vb)
            if fin.any():
                worst = max(worst, float(np.max(np.abs(prod_g[fin] - vb[fin]))))
            nan_mismatch += float((np.isfinite(prod_g) != np.isfinite(vb)).sum())
        out["e14_anchor_max"], out["e14_anchor_nan"] = worst, nan_mismatch
    rng = np.random.default_rng([call_index, int(round(duration * 1000)), len(names)])
    ch, blk = int(rng.integers(0, len(names))), int(rng.integers(0, len(blocks)))
    clean = {k: (base, mask_a) if k == "A" else nat[k] for k in GATES}
    for k in GATES:
        cells = clean[k][1][:, ch]
        out[f"e14_x_clean_{k}_rej_channel"] = float(1.0 - cells.mean())
        out[f"e14_x_clean_{k}_rej_block"] = float(1.0 - clean[k][1][blk, ch])
    for kind in CORRUPTIONS:
        xc = x.copy()
        yc = preprocess(corrupt(signal[ch:ch + 1], kind, 0, blk, fs), fs, duration)
        if yc is None:
            continue
        xc[ch] = yc[0]
        bc = blocks_of(xc, duration)
        for k in GATES:
            vk, mk = variant(bc, names, k)
            rej = (1.0 - float(mk[blk, ch])) if kind == "spike" else float(1.0 - mk[:, ch].mean())
            out[f"e14_x_{kind}_{k}_rej"] = rej
            _put(out, f"e14_x_{kind}_{k}_dev", _d(clean[k][0], vk))
    return out


def measure(rec, cfg):
    """cloud.measure with the production EEG call wrapped; diagnostics are attached to the matching trial rows."""
    from .raw import duration_physiology as sig
    calls = []
    original = sig.eeg

    def wrapped(signal, names, fs, duration):
        result = original(signal, names, fs, duration)
        if abs(duration - 4.0) > 1e-9:  # every trial window; the 4 s pre-trial baseline calls are not targets
            diag = {}
            if duration > 4.0 and len(calls) % INSTRUMENT_EVERY == 0:
                try:
                    diag = trial_diag(signal, names, fs, duration, len(calls), result[0], original)
                except Exception as err:  # noqa: BLE001 - counted, never silent
                    diag = {"e14_error": 1.0, "e14_error_type": type(err).__name__}
            calls.append((np.asarray(result[0], float), diag))  # every trial call, so matching stays sequential
        return result

    sig.eeg = wrapped
    try:
        rows, counts, runtime = cloud.measure(rec, cfg)
    finally:
        sig.eeg = original
    # a recording that failed mid-extraction returns no rows: its logged calls are counted, not unmatched
    if not rows:
        counts = dict(counts)
        counts["e14_calls_from_failed_recordings"] = len(calls)
        calls = []
    unmatched = abs(len(rows) - len(calls))
    for i, row in enumerate(rows):
        if i >= len(calls):
            break
        vals = np.array([float(row.get(c, np.nan)) for c in D.E_COLS])
        if not np.array_equal(calls[i][0], vals, equal_nan=True):
            unmatched += 1
            continue
        row.update({k: v for k, v in calls[i][1].items() if not isinstance(v, str)})
    counts = dict(counts)
    counts["e14_unmatched_rows"] = unmatched
    counts["e14_trial_calls"] = len(calls)
    counts["e14_instrumented_calls"] = sum(1 for _, dg in calls if dg)
    counts["e14_errors"] = sum(1 for _, dg in calls if "e14_error" in dg)
    return rows, counts, runtime


# ================================================================= aggregation (aggregates only)
def _boot_share(flags: np.ndarray, rec_ids: np.ndarray) -> list:
    ids = np.unique(rec_ids)
    if len(ids) < 2:
        return [None, None]
    by = {i: flags[rec_ids == i] for i in ids}
    rng = np.random.default_rng(BOOT_SEED)
    vals = []
    for _ in range(BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        v = np.concatenate([by[i] for i in pick])
        vals.append(float(v.mean()) if len(v) else np.nan)
    return [float(np.nanquantile(vals, .025)), float(np.nanquantile(vals, .975))]


def _q(v, qs=(0.5, 0.95, 0.99, 1.0)):
    v = np.abs(v[np.isfinite(v)])
    return {str(q): (float(np.quantile(v, q)) if len(v) else None) for q in qs}


def analyse_mechanism(frame: pd.DataFrame) -> dict:
    inst = frame[frame.get("e14_instrumented", pd.Series(0, index=frame.index)).eq(1)
                 & frame.get("e14_preprocess_missing", pd.Series(np.nan, index=frame.index)).isna()]
    scale = dict(zip(E.TARGETS, sm.scale_for(frame)))
    rec = (inst[X.SESSION[0]].astype(str) + "|" + inst[X.SESSION[1]].astype(str)).to_numpy() if len(X.SESSION) > 1 \
        else inst[X.SESSION[0]].astype(str).to_numpy()
    rec = np.array([hashlib.sha256(r.encode()).hexdigest()[:12] for r in rec])
    pid = np.array([hashlib.sha256(str(p).encode()).hexdigest()[:12] for p in inst[X.SESSION[0]]])
    n = int(len(inst))
    out = {"instrumented_trials": n, "recordings": int(len(np.unique(rec))) if n else 0,
           "parity_max": float(inst["e14_parity_max"].max()) if n else None,
           "parity_nan_mismatch": float(inst["e14_parity_nan"].sum()) if n else None}
    anc = inst["e14_anchor_max"].dropna() if "e14_anchor_max" in inst else pd.Series(dtype=float)
    out["anchor"] = {"trials": int(len(anc)), "max_abs": float(anc.max()) if len(anc) else None,
                     "max_normalized": (float(anc.max() / min(scale[t] for t in TARGETS)) if len(anc) else None),
                     "nan_mismatch": float(inst["e14_anchor_nan"].sum()) if "e14_anchor_nan" in inst else None}
    norm = lambda col, t: inst[col].to_numpy(float) / scale[t]
    gains = {}
    for g in GAINS:
        node = {}
        unstable_any = np.zeros(n, bool)
        for cond in ("B", "C", "E", "F"):
            cn = {}
            any_c = np.zeros(n, bool)
            for t in TARGETS:
                d = norm(f"e14_{cond}_{g}_{t}", t)
                fin = np.isfinite(d)
                flag = fin & (np.abs(d) > TOL)
                any_c |= flag
                av = inst.get(f"e14_{cond}_{g}_avail_{t}")
                cn[t] = {"evaluable": int(fin.sum()), "unstable_share": float(flag[fin].mean()) if fin.any() else None,
                         "unstable_share_ci95_by_recording": _boot_share(flag[fin], rec[fin]) if cond == "B" else None,
                         "unstable_share_ci95_by_participant": _boot_share(flag[fin], pid[fin]) if cond == "B" else None,
                         "abs_quantiles": _q(d), "mean_signed": float(np.nanmean(d)) if fin.any() else None,
                         "availability_change_share": (float(np.nanmean(av)) if av is not None else None)}
            cn["any_target_unstable_share"] = float(any_c.mean()) if n else None
            mx = [cn[t]["abs_quantiles"]["1.0"] for t in TARGETS]
            cn["max_abs_normalized"] = max(v for v in mx if v is not None) if any(v is not None for v in mx) else None
            node[cond] = cn
            if cond == "B":
                unstable_any = any_c
        mask_changed = (inst[f"e14_B_{g}_cells"].to_numpy(float) > 0) | (inst[f"e14_B_{g}_elig"].to_numpy(float) > 0)
        att = {"unstable_trials": int(unstable_any.sum()),
               "unstable_with_mask_change_share": float(mask_changed[unstable_any].mean()) if unstable_any.any() else None,
               "mask_changed_share": float(mask_changed.mean()) if n else None}
        mc = mask_changed
        for c in ("lo", "hi", "ptp"):
            att[f"with_{c}_flip_share"] = float((inst[f"e14_B_{g}_flip_{c}"].to_numpy(float)[mc] > 0).mean()) if mc.any() else None
        att["with_rowrule_change_share"] = float((inst[f"e14_B_{g}_rowrule"].to_numpy(float)[mc] > 0).mean()) if mc.any() else None
        att["with_eligibility_change_share"] = float((inst[f"e14_B_{g}_elig"].to_numpy(float)[mc] > 0).mean()) if mc.any() else None
        node["attribution"] = att
        per_rec = pd.Series(unstable_any).groupby(rec).mean()
        node["recordings_with_any_unstable_share"] = float((per_rec > 0).mean()) if len(per_rec) else None
        node["per_recording_prevalence_quantiles"] = {str(q): float(per_rec.quantile(q)) for q in (.1, .25, .5, .75, .9)}
        for col, label in (("e14_near_gate_share", "near_gate_tertile"), ("e14_quality", "quality_quartile")):
            k = 3 if label.endswith("tertile") else 4
            v = inst[col].to_numpy(float)
            try:
                bins = pd.qcut(v, k, labels=False, duplicates="drop")
                node[label] = {str(int(b)): float(unstable_any[bins == b].mean()) for b in np.unique(bins[~np.isnan(bins)])}
            except ValueError:
                node[label] = None
        by = {}
        for key in ("cohort", "day"):
            if key in inst:
                by[key] = {str(c): float(unstable_any[inst[key].astype(str).to_numpy() == str(c)].mean())
                           for c in sorted(inst[key].astype(str).unique())}
        node["by"] = by
        gains[str(g)] = node
    out["gains"] = gains
    nat = {}
    for k in ("E", "F"):
        node = {"jaccard_median": float(inst[f"e14_{k}_1_jaccard"].median()) if n else None}
        any_k = np.zeros(n, bool)
        for t in TARGETS:
            d = norm(f"e14_{k}_1_vsA_{t}", t)
            fin = np.isfinite(d)
            any_k |= fin & (np.abs(d) > TOL)
            node[t] = {"abs_quantiles": _q(d), "availability_change_share": float(inst[f"e14_{k}_1_vsA_avail_{t}"].mean())}
        node["any_target_differs_share"] = float(any_k.mean()) if n else None
        nat[k] = node
    out["natural_cost"] = nat
    q = {}
    for kind in CORRUPTIONS:
        q[kind] = {}
        for k in GATES:
            col = f"e14_x_{kind}_{k}_rej"
            ref = f"e14_x_clean_{k}_rej_block" if kind == "spike" else f"e14_x_clean_{k}_rej_channel"
            if col not in inst:
                q[kind][k] = None
                continue
            m = inst[col].notna()
            devs = [norm(f"e14_x_{kind}_{k}_dev_{t}", t) for t in TARGETS]
            q[kind][k] = {"trials": int(m.sum()), "rejected_share": float(inst.loc[m, col].mean()),
                          "clean_rejected_share": float(inst.loc[m, ref].mean()),
                          "net_detection": float((inst.loc[m, col] - inst.loc[m, ref]).mean()),
                          "dev_p95_normalized": max((_q(d)["0.95"] or 0.0) for d in devs)}
    out["quality"] = q
    return out


def label_m(m: dict) -> str:
    anc = m["anchor"]
    if (m["instrumented_trials"] < MIN_TRIALS or (m["parity_max"] or 0) > EXACT or (m["parity_nan_mismatch"] or 0) > 0
            or anc["trials"] == 0 or (anc["max_normalized"] or 0) > EXACT or (anc["nan_mismatch"] or 0) > 0):
        return "insufficient"
    c_vals = [m["gains"][str(g)]["C"]["max_abs_normalized"] for g in GAINS]
    if any(v is None for v in c_vals):
        return "insufficient"
    if all(m["gains"][str(g)]["attribution"]["unstable_trials"] == 0 for g in GAINS):
        # A3: M2 must not pass vacuously; a fixed-mask deviation is never hidden behind this label
        return "no_change_observed" if max(c_vals) <= EXACT else "other_mechanism"
    shares = [m["gains"][str(g)]["attribution"]["unstable_with_mask_change_share"] for g in GAINS]
    m2 = all(s is not None and s >= 0.999 for s, g in zip(shares, GAINS)
             if m["gains"][str(g)]["attribution"]["unstable_trials"] > 0)
    if max(c_vals) <= EXACT and m2:
        return "mask_explains_change"
    if all((m["gains"][str(g)]["C"]["any_target_unstable_share"] or 0)
           < 0.1 * max(m["gains"][str(g)]["B"]["any_target_unstable_share"] or 0, 1e-12) for g in GAINS):
        return "mask_explains_most"
    return "other_mechanism"


def label_q(m: dict) -> dict:
    res, fails = {}, {}
    for k in ("E", "F"):
        f = []
        mx = [m["gains"][str(g)][k]["max_abs_normalized"] for g in GAINS]
        if any(v is None for v in mx) or max(mx) > EXACT:
            f.append("not_gain_invariant_or_no_evidence")
        for kind in Q_GATED:  # A3: net detection on the probes that can discriminate gates
            a, b = m["quality"][kind]["A"], m["quality"][kind][k]
            if a is None or b is None:
                f.append(f"{kind}_missing")
            elif b["net_detection"] < a["net_detection"] - 0.02:
                f.append(f"{kind}_detection")
        a, b = m["quality"]["offset"]["A"], m["quality"]["offset"][k]
        if a is None or b is None or b["rejected_share"] > a["rejected_share"] + 0.01:
            f.append("offset_false_rejection")
        fails[k] = f
        res[k] = not f
    passing = [k for k in ("E", "F") if res[k]]
    return {"label": ("scale_free_gate_preserves_quality" if passing else "scale_free_gate_loses_detection"),
            "passing_gates": passing, "failures": fails}


def analyse_downstream(frame: pd.DataFrame) -> dict:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    eeg_j = [E.TARGETS.index(t) for t in TARGETS]
    scen = ["NATURAL", *(f"EEG_CAL_GAIN_{g}" for g in GAINS)]
    acc = {s: {"cov": [], "isc": [], "mae": [], "keys": []} for s in scen}

    def perturb(held, s):
        if s == "NATURAL":
            return held
        g = s.rsplit("_", 1)[1]
        out = held.copy()
        early = out.order.le(C13.EARLY)
        inst = out.get("e14_instrumented", pd.Series(np.nan, index=out.index)).eq(1) & early
        for t in TARGETS:
            col = f"e14_B_{g}_{t}"
            if col in out:
                d = out[col].astype(float)
                lost = inst & (out.get(f"e14_B_{g}_avail_{t}", pd.Series(0.0, index=out.index)) == 1)
                out.loc[inst & d.notna(), t] = out.loc[inst & d.notna(), t].astype(float) + d[inst & d.notna()]
                out.loc[lost, t] = np.nan  # availability lost under gain; non-instrumented rows keep natural values
        return out

    for f in sorted(outer.unique()):
        pop, calib, mult_pop, _ = C13.fit_fold(frame[outer != f], cfg)
        held = frame[outer == f]
        for s in scen:
            for rec in C13.records(pop, perturb(held, s)):
                acc[s]["keys"] += [f"{hashlib.sha256(rec['pid'].encode()).hexdigest()[:16]}:{int(i)}" for i in rec["index"]]
                h, _ = C13.halves(rec, calib, mult_pop, 0.90, pop.scale)
                m = C13.session_metrics(rec, {"BASE": h["BASE"]}, 0.90)["BASE"]
                acc[s]["cov"].append(m["cov_EEG"])
                acc[s]["isc"].append(m["isc_EEG"])
                e = rec["err"][C13.K][:, eeg_j]
                acc[s]["mae"].append(float(np.nanmean(e)) if np.isfinite(e).any() else np.nan)
    digests = {s: hashlib.sha256("\n".join(sorted(v["keys"])).encode()).hexdigest() for s, v in acc.items()}
    if len(set(digests.values())) != 1:
        raise RuntimeError("perturbation changed the query set")
    mean = lambda v: float(np.nanmean(v)) if np.isfinite(np.asarray(v, float)).any() else None
    early = frame.order.le(C13.EARLY)
    inst = frame.get("e14_instrumented", pd.Series(np.nan, index=frame.index)).eq(1)
    return {"sessions": len(acc["NATURAL"]["cov"]), "queries": len(acc["NATURAL"]["keys"]),
            "early_clips_gained_share": float((inst & early).sum() / max(int(early.sum()), 1)),
            "reading": ("diluted: only instrumented early clips carry the gain (about one in three); not a full "
                        "calibration-gain scenario"),
            "query_key_sha256": digests["NATURAL"],
            "scenarios": {s: {"cov90_EEG": mean(v["cov"]), "isc90_EEG": mean(v["isc"]), "mae_EEG": mean(v["mae"])}
                          for s, v in acc.items()}}


def stage(fn, frame: pd.DataFrame, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {"status": "computed", **fn(frame)}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def stage_mechanism(frame, path):
    stage(analyse_mechanism, frame, path)


def stage_downstream(frame, path):
    stage(analyse_downstream, frame, path)


def decide(mech: dict, down: dict | None) -> dict:
    return {"M": label_m(mech), "Q": label_q(mech) if mech.get("quality") else {"label": "insufficient"},
            "D": "computed" if down else "insufficient"}


# ================================================================= orchestration
def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS) -> dict:
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == cloud.MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("use a fresh output directory")
    cfg = cloud.config()
    manifest = code_manifest()
    receipt = {"study": "PhysioTrust Campaign E14 (EEG gain-invariance mechanism)",
               "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E14.md"], "code_sha256": manifest["sha256"],
               "code_files": manifest["files"], "job_status": "started", "device": "cpu",
               "versions": cloud._versions(),
               "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()}
    cloud._write(out / REPORT, receipt)
    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if mounted:
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]
    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "declared_streams": F.channels(tasks)}
    cloud._write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows,
                                      "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, workers, stop, measure, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {"counts": counts, "recordings_planned": len(tasks), "workers": workers,
                             "wall_seconds": round(time.monotonic() - t, 3),
                             "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
                             "unresolved_recording_manifest_sha256": unresolved,
                             "eye_access_violations": int(counts["eye_access_violations"])}
    if not results:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    plan = {"E14_mechanism": (stage_mechanism, frame), "E14_downstream": (stage_downstream, frame)}
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded(plan, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    if stages["E14_mechanism"][1]["status"] == "computed":
        mech = stages["E14_mechanism"][0]
        down = stages["E14_downstream"][0] if stages["E14_downstream"][1]["status"] == "computed" else None
        try:
            receipt["E14"] = {"status": "computed", "mechanism": mech, "downstream": down, "decisions": decide(mech, down)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E14"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E14"] = None
        receipt["job_status"] = "partial_stages"
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                                  "population": receipt["population"], "coverage_audit": receipt["coverage_audit"]})
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir):
    """HABS dispatch enters here only for the organizer mount after explicit owner approval."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E14 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
