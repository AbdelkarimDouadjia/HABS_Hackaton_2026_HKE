"""EEG + GSR arousal pilot; compatible with HABS process(data_dir, out_dir)."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import resample_poly, welch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
EEG_COLS = [f"eeg_{r}_{b}" for r in ("frontal", "central", "posterior") for b in ("theta", "alpha", "beta")]
GSR_COLS = ["gsr_rise", "gsr_peak", "gsr_slope", "gsr_variability"]
REGIONS = [set("Fp1 Fp2 AF3 AF4 F3 Fz F4 F7 F8".split()),
           set("FC1 FC2 C3 Cz C4 CP1 CP2".split()),
           set("P3 Pz P4 PO3 POz PO4 O1 Oz O2".split())]


def to_250hz(signal, fs):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid EEG sampling frequency.")
    ratio = Fraction(250 / fs).limit_denominator(10000)
    return resample_poly(signal, ratio.numerator, ratio.denominator)


def paired_intervals(onsets, descriptions, marker_ends):
    pairs = []
    for start, end, code, end_code in zip(onsets[:-1], onsets[1:], descriptions[:-1], descriptions[1:]):
        if str(code).isdigit() and int(code) in marker_ends:
            if str(end_code) == str(marker_ends[int(code)]) and end > start:
                pairs.append((float(start), float(end), int(code)))
    return pairs


def gsr_features(signal, fs):
    """Native GSR amplitude units; flag flat/repeated signals before extraction."""
    if not np.isfinite(signal).all() or len(signal) < round(12 * fs):
        return np.full(4, np.nan), 0.0
    if np.mean(np.diff(signal) == 0) > .5 or np.ptp(signal) < 1e-6:
        return np.full(4, np.nan), 0.0
    response = signal[round(2 * fs):] - np.median(signal[:round(2 * fs)])
    t = np.arange(len(response)) / fs
    values = np.array([np.mean(response[t >= 2]), np.max(response),
                       np.polyfit(t[::20], response[::20], 1)[0], np.std(response)])
    return np.sign(values) * np.log1p(np.abs(values)), 1.0


def eeg_features(eeg, names, fs=250):
    """Regional relative band powers from finite, nonflat EEG channels in uV."""
    valid = np.isfinite(eeg).all(axis=1)
    valid &= (np.std(eeg, axis=1) >= .1) & (np.std(eeg, axis=1) <= 1000)
    quality = float(valid.mean())
    if quality < .5:
        return np.full(9, np.nan), 0.0
    x, names = eeg[valid], np.asarray(names)[valid]
    x = x - x.mean(axis=0, keepdims=True)
    freq, power = welch(x, fs=fs, nperseg=2 * fs, axis=1)
    mask = (freq >= 1) & (freq <= 40)
    total = np.trapezoid(power[:, mask], freq[mask], axis=1)
    features = []
    for region in REGIONS:
        selected = np.array([name in region for name in names])
        for low, high in [(4, 8), (8, 13), (13, 30)]:
            mask = (freq >= low) & (freq < high)
            relative = np.trapezoid(power[:, mask], freq[mask], axis=1) / np.maximum(total, 1e-20)
            features.append(np.log10(max(float(np.median(relative[selected])), 1e-12))
                            if selected.any() else np.nan)
    return np.array(features), quality


def extract_trials(data_dir, max_participants, participant_ids=None):
    labels = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])
    for col in ("day", "start_marker", "rating_arousal"):
        labels[col] = pd.to_numeric(labels[col], errors="coerce")
    labels = labels.loc[(labels.day == 1) & labels.rating_arousal.between(1, 9)].copy()
    keys = ["participant_id", "day", "start_marker"]
    if labels.duplicated(keys).any():
        raise ValueError("Ambiguous participant/day/marker labels; inspect release identifiers.")
    markers = pd.read_csv(data_dir / "markers.csv")
    markers = markers.loc[markers["Start Marker"] >= 10100]
    marker_ends = dict(zip(markers["Start Marker"], markers["End Marker"]))
    recordings = sorted(data_dir.glob("PREPROCESSED/P*/P*_day-1_task-emotion-video_multimodal.bdf"))
    if participant_ids is not None:
        recordings = [p for p in recordings if p.parent.name in participant_ids]
    recordings = recordings[:max_participants]
    if len(recordings) < 3:
        raise ValueError("Need at least three participants' day-1 emotion recordings.")
    rows, audit = [], []
    for bdf in recordings:
        participant = bdf.parent.name
        mapping = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))
        eeg_map = mapping["stream_map"]["0"]["eeg"]
        if "channel_indices" in eeg_map:
            indices = eeg_map["channel_indices"]
        else:
            first, last = eeg_map["channel_ranges"]
            indices = list(range(first, last + 1))
        with pyedflib.EdfReader(str(bdf)) as reader:
            names = reader.getSignalLabels()
            eeg_fs = reader.getSampleFrequency(indices[0])
            if any(reader.getSampleFrequency(i) != eeg_fs for i in indices):
                raise ValueError("EEG channels have inconsistent sampling frequencies.")
            scales = {"uV": 1, "µV": 1, "mV": 1000, "V": 1e6}
            eeg = np.vstack([to_250hz(reader.readSignal(i) * scales[reader.getPhysicalDimension(i)], eeg_fs)
                             for i in indices])
            eeg_names = [names[i] for i in indices]
            gsr_id = names.index("GSR")
            gsr, gsr_fs = reader.readSignal(gsr_id), reader.getSampleFrequency(gsr_id)
            onsets, _, descriptions = reader.readAnnotations()
            for start, end, marker in paired_intervals(onsets, descriptions, marker_ends):
                reason = "kept"
                if start < 2 or end - start < 9.9 or start + 10 > len(gsr) / gsr_fs:
                    reason = "insufficient baseline or trial duration"
                audit.append({"participant_id": participant, "start_marker": marker, "status": reason})
                if reason != "kept":
                    continue
                ef, eq = eeg_features(eeg[:, round(start * 250):round((start + 10) * 250)], eeg_names)
                gf, gq = gsr_features(gsr[round((start - 2) * gsr_fs):round((start + 10) * gsr_fs)], gsr_fs)
                rows.append({"participant_id": participant, "day": 1, "start_marker": marker,
                             "start_s": start, "end_s": end,
                             "eeg_quality": eq, "gsr_quality": gq,
                             **dict(zip(EEG_COLS, ef)), **dict(zip(GSR_COLS, gf))})
        print(f"Extracted {participant} ({len(indices)} EEG channels, {eeg_fs:g} Hz)", flush=True)
    trials = pd.DataFrame(rows).merge(labels[keys + ["video", "rating_arousal", "cohort"]],
                                     on=keys, how="left", validate="one_to_one")
    trials["label_available"] = trials.rating_arousal.notna()
    return trials, pd.DataFrame(audit)


def estimator():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler(), Ridge(alpha=10.0))


def train_indices(trials, test, protocol, training_participants=None):
    train = trials.participant_id != trials.participant_id.iloc[test[0]]
    if training_participants is not None:
        train &= trials.participant_id.isin(training_participants)
    if protocol == "participant_and_video":
        train &= ~trials.video.isin(trials.video.iloc[test])
    return np.flatnonzero(train.to_numpy())


def evaluate(trials, test_participants=None, training_participants=None):
    """Fit every imputer, scaler and model using outer-fold training rows only."""
    x, target = trials[EEG_COLS + GSR_COLS].to_numpy(), trials.rating_arousal.to_numpy()
    rows = []
    for protocol in ("participant_only", "participant_and_video"):
        for participant in sorted(trials.participant_id.unique() if test_participants is None else test_participants):
            test = np.flatnonzero((trials.participant_id == participant).to_numpy())
            train = train_indices(trials, test, protocol, training_participants)
            if training_participants is not None:
                assert set(trials.participant_id.iloc[train]) <= set(training_participants)
            assert set(trials.participant_id.iloc[train]).isdisjoint(trials.participant_id.iloc[test])
            if protocol == "participant_and_video":
                assert set(trials.video.iloc[train]).isdisjoint(trials.video.iloc[test])
            if len(train) < 30:
                raise ValueError(f"Too little training data for {participant}/{protocol}.")
            good_e = train[trials.eeg_quality.iloc[train].to_numpy() > 0]
            good_g = train[trials.gsr_quality.iloc[train].to_numpy() > 0]
            if min(len(good_e), len(good_g)) < 20:
                raise ValueError("Too few training rows with an available modality.")
            e_model = estimator().fit(x[good_e, :9], target[good_e])
            g_model = estimator().fit(x[good_g, 9:], target[good_g])
            early = estimator().fit(x[train], target[train])
            dropped = x[train].copy()
            dropped[:, 9:] = np.nan
            robust_early = estimator().fit(np.vstack([x[train], dropped]), np.tile(target[train], 2))
            median = np.full(len(test), np.median(target[train]))
            for missing in (0.0, .25, .5, 1.0):
                xx = x[test].copy()
                # Stable masks independent of ratings, identical across protocols/models.
                uniform = np.array([int(hashlib.sha256(f"{SEED}:{participant}:{m}".encode()).hexdigest()[:8], 16) / 2**32
                                    for m in trials.start_marker.iloc[test]])
                absent = uniform < missing
                xx[absent, 9:] = np.nan
                eq = trials.eeg_quality.iloc[test].to_numpy()
                gq = trials.gsr_quality.iloc[test].to_numpy() * ~absent
                ep, gp = e_model.predict(xx[:, :9]), g_model.predict(xx[:, 9:])
                weights = eq + gq
                gated = np.divide(eq * ep + gq * gp, weights, out=median.copy(), where=weights > 0)
                predictions = {"Training median": median, "EEG only": ep, "GSR only": gp,
                               "Early fusion": early.predict(xx), "Early fusion + dropout": robust_early.predict(xx),
                               "Equal late fusion": (ep + gp) / 2, "Quality-gated fusion": gated}
                for model, prediction in predictions.items():
                    for index, pred in zip(test, np.clip(prediction, 1, 9)):
                        trial = trials.iloc[index]
                        rows.append({"protocol": protocol, "missing_gsr_fraction": missing,
                                     "participant_id": participant, "start_marker": trial.start_marker,
                                     "video": trial.video, "model": model, "target": trial.rating_arousal,
                                     "prediction": float(pred), "train_trials": len(train)})
            print(f"Evaluated {protocol}: held out {participant}, trained on {len(train)} trials", flush=True)
    predictions = pd.DataFrame(rows)
    predictions["absolute_error"] = abs(predictions.target - predictions.prediction)
    folds = predictions.groupby(["protocol", "missing_gsr_fraction", "participant_id", "model"], as_index=False).agg(
        mae=("absolute_error", "mean"), test_trials=("absolute_error", "size"))
    summary = []
    for (protocol, missing, model), group in folds.groupby(["protocol", "missing_gsr_fraction", "model"]):
        values = group.mae.to_numpy()
        rng = np.random.default_rng(SEED)
        means = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
        summary.append({"protocol": protocol, "missing_gsr_fraction": missing, "model": model,
                        "participant_macro_mae": values.mean(), "bootstrap_low": np.quantile(means, .025),
                        "bootstrap_high": np.quantile(means, .975), "participants": len(values)})
    return predictions, folds, pd.DataFrame(summary)


def process(data_dir: Path, out_dir: Path, max_participants=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    trials, audit = extract_trials(data_dir, max_participants)
    trials.to_csv(out_dir / "trial_features.csv", index=False)
    audit.to_csv(out_dir / "extraction_audit.csv", index=False)
    labelled = trials.loc[trials.label_available].reset_index(drop=True)
    if labelled.participant_id.nunique() < 3 or labelled.video.isna().any():
        raise ValueError("Not enough labelled participants or missing video identifiers.")
    predictions, folds, summary = evaluate(labelled)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    folds.to_csv(out_dir / "fold_metrics.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    config = {"seed": SEED, "window_seconds": 10, "baseline_seconds": 2, "ridge_alpha": 10,
              "max_participants": max_participants, "labelled_trials": len(labelled),
              "participants": sorted(labelled.participant_id.unique().tolist()),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "limitations": ["Exploratory convenience sample, not a final confirmatory test.",
                              "Quality thresholds are heuristic, not validated sensor-quality labels.",
                              "Organizers' preprocessed inputs; review preprocessing provenance."]}
    manifest = Path(__file__).parent / "out/setup/data_manifest.json"
    if manifest.is_file():
        config["local_download_manifest"] = json.loads(manifest.read_text())
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(summary.loc[(summary.protocol == "participant_and_video") & (summary.missing_gsr_fraction == 0)].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("sample"))
    parser.add_argument("--out", type=Path, default=Path("out/pilot"))
    parser.add_argument("--max-participants", type=int, default=12)
    args = parser.parse_args()
    process(args.data, args.out, args.max_participants)
