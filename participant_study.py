"""Offline participant normalization and five-rating calibration, with fresh subjects."""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_labels import analysis_labels, reconcile
from check_model_results import participant_median
from enhanced_features import extract
from improve_models import FEATURES, compare, predict as old_predict, source_hashes as prior_hashes, strict_training

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/participant_study"
SEED = 20261108
CALIBRATION_N = 5
SHRINKAGE = [0, 5, 20]
CANDIDATES = ["training_mean", "balanced_mean", "balanced_median", "old_gsr",
              "raw_all_100", "raw_all_1000", "norm_all_100", "norm_all_1000",
              "norm_eeg_100", "norm_gsr_100", "center_all_100", "center_all_1000", "z_all_100"]


def hashes():
    return {**prior_hashes(), "participant_study.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "check_model_results.py": hashlib.sha256((ROOT / "check_model_results.py").read_bytes()).hexdigest()}


def plan_study():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "study_plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if plan["source_hashes"] != hashes():
            raise ValueError("Study source changed after freeze. Preserve the original protocol.")
        return plan
    old = json.loads((ROOT / "out/improved/study_plan.json").read_text())
    assert old["source_hashes"] == prior_hashes()
    dev = sorted(old["development_ids"] + old["fresh_test_ids"])
    files = json.loads((ROOT / "out/followup/repository_files.json").read_text())
    available = {Path(f).parent.name for f in files if f.startswith("PREPROCESSED/")
                 and f.endswith("_day-1_task-emotion-video_multimodal.bdf")}
    labels = pd.read_csv(ROOT / "sample/labels_train.csv", na_values=["TESTSUBJECT"])
    cohort = set(labels.loc[(labels.cohort == 1) & (labels.day == 1), "participant_id"])
    remaining = sorted((cohort & available) - set(dev))
    fresh = sorted(np.random.default_rng(SEED).choice(remaining, 16, replace=False).tolist())
    plan = {"repository": old["repository"], "revision": old["revision"], "seed": SEED,
            "development_ids": dev, "fresh_ids": fresh, "remaining_pool_size": len(remaining),
            "candidates": CANDIDATES, "calibration_n": CALIBRATION_N, "shrinkage": SHRINKAGE,
            "bootstrap_seed": 20261107, "calibration_validation_eligibility": "At least six rows; zero-rating validation retains smaller batches",
            "source_hashes": hashes(), "label_policy": "official CSV only",
            "normalization": "Offline, label-free within-person median/IQR; training statistics only on fold training rows; held-out normalizer uses its unlabelled feature batch. Clip to +/-5; missing values remain missing.",
            "selection": "Strict leave-one-development-person-out inner CV; exclude outer test videos before all inner selection, then exclude inner validation videos before fitting or normalization. Minimum participant-macro MAE; candidate-order ties.",
            "primary": "Zero-rating selected procedure versus unweighted training mean, on all fresh rated trials",
            "secondary": "Five chronological ratings for calibration; query trials only; selected procedure versus calibration-only mean, shrunk mean and median. No query labels in fitting/calibration.",
            "calibration_selection": "Select candidate and shrinkage on inner validation query errors only; fixed n=5; offset = n/(n+k) times calibration mean residual.",
            "limitations": ["Offline batch adaptation, not online/causal decoding", "Single cohort; shared stimuli among test people",
                            "Observed rating differences also reflect stimulus/state differences, not just response style",
                            "Rating-centred/z targets mapped using training-person anchors only; new person's rating mean/SD unknown in zero-rating setting"]}
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    freeze = OUT / "frozen_source"
    freeze.mkdir(exist_ok=True)
    for name in plan["source_hashes"]:
        (freeze / name).write_bytes((ROOT / name).read_bytes())
    print("Protocol frozen before fresh data:", fresh, flush=True)
    return plan


def development():
    table = pd.concat([pd.read_csv(ROOT / "out/improved/development_features.csv"),
                       pd.read_csv(ROOT / "out/improved/fresh_features.csv")], ignore_index=True)
    assert len(table) == 949 and not table.duplicated(["participant_id", "day", "start_marker"]).any()
    return table


def normalized(table, columns):
    """Feature-only batch adaptation; no ratings are read, even when present."""
    result = table[columns].to_numpy(dtype=float).copy()
    scalable = np.array([c not in ("eeg_quality", "gsr_quality") for c in columns])
    for person in table.participant_id.unique():
        ids = np.flatnonzero(table.participant_id.eq(person).to_numpy())
        x = result[np.ix_(ids, np.flatnonzero(scalable))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(x, axis=0)
            q = np.nanpercentile(x, [25, 75], axis=0)
            std = np.nanstd(x, axis=0)
        scale = q[1] - q[0]
        scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.))
        result[np.ix_(ids, np.flatnonzero(scalable))] = np.clip((x - med) / scale, -5, 5)
    return result


def predict(name, train, test, arrays=None):
    grouped = train.groupby("participant_id").rating_arousal
    means = grouped.mean()
    anchor = float(means.mean())
    if name in ("training_mean", "balanced_mean", "balanced_median"):
        value = float(train.rating_arousal.mean()) if name == "training_mean" else (
            anchor if name == "balanced_mean" else participant_median(train))
        return np.full(len(test), value)
    if name == "old_gsr":
        return old_predict(name, train, test)
    mode, feature, alpha = name.split("_")
    columns = FEATURES[feature]
    if mode == "raw":
        xtrain, xtest = train[columns].to_numpy(), test[columns].to_numpy()
    else:
        if arrays is None:
            arrays = normalized(train, FEATURES["all"]), normalized(test, FEATURES["all"])
        use = [FEATURES["all"].index(c) for c in columns]
        xtrain, xtest = arrays[0][:, use], arrays[1][:, use]
    target = train.rating_arousal.to_numpy(dtype=float).copy()
    unit = 1.
    if mode in ("center", "z"):
        target -= train.participant_id.map(means).to_numpy()
    if mode == "z":
        scales = grouped.std(ddof=0).clip(lower=.5)
        target /= train.participant_id.map(scales).to_numpy()
        unit = float(scales.mean())
    weight = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weight /= weight.mean()
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=float(alpha)))
    model.fit(xtrain, target, ridge__sample_weight=weight)
    pred = model.predict(xtest)
    if mode in ("center", "z"):
        pred = anchor + unit * pred
    return np.clip(pred, 1, 9)


def chronological(table):
    return table.sort_values(["start_s", "start_marker"]).reset_index(drop=True)


def query_mask(table):
    """Calibration clips cannot reappear among scored queries."""
    return ~table.video.iloc[CALIBRATION_N:].isin(table.video.iloc[:CALIBRATION_N]).to_numpy()


def calibrated(prediction, calibration_targets, k):
    n = len(calibration_targets)
    if n != CALIBRATION_N or len(prediction) <= n:
        raise ValueError("Need five calibration ratings and at least one separate query")
    offset = n / (n + k) * np.mean(np.asarray(calibration_targets) - prediction[:n])
    return np.clip(prediction[n:] + offset, 1, 9)


def select(pool):
    rows = []
    for person in sorted(pool.participant_id.unique()):
        valid = chronological(pool.loc[pool.participant_id == person])
        train = strict_training(pool, valid)
        y = valid.rating_arousal.to_numpy()
        queries = query_mask(valid)
        arrays = normalized(train, FEATURES["all"]), normalized(valid, FEATURES["all"])
        for name in CANDIDATES:
            pred = predict(name, train, valid, arrays)
            rows.append({"validation_id": person, "setting": "zero", "candidate": name, "k": -1,
                         "mae": np.mean(abs(y - pred)), "train_rows": len(train), "validation_rows": len(valid)})
            for k in SHRINKAGE:
                if not queries.any():
                    continue
                cp = calibrated(pred, y[:CALIBRATION_N], k)[queries]
                rows.append({"validation_id": person, "setting": "calibrated", "candidate": name, "k": k,
                             "mae": np.mean(abs(y[CALIBRATION_N:][queries] - cp)), "train_rows": len(train), "validation_rows": int(queries.sum())})
    scores = pd.DataFrame(rows)
    zero = scores.loc[scores.setting == "zero"].groupby("candidate").mae.mean().reindex(CANDIDATES)
    pairs = [(name, k) for name in CANDIDATES for k in SHRINKAGE]
    cal = scores.loc[scores.setting == "calibrated"].groupby(["candidate", "k"]).mae.mean().reindex(pairs)
    return zero.idxmin(), cal.idxmin(), scores


def diagnostics(dev):
    stats = dev.groupby("participant_id").rating_arousal.agg(["mean", "std", "count"])
    stats.to_csv(OUT / "development_rating_scales.csv")
    means = stats["mean"]
    within = dev.groupby("participant_id").rating_arousal.var(ddof=0).mean()
    report = {"scope": "Development only; differences can reflect stimuli and state, not just response style",
              "participants": len(stats), "mean_rating_min": means.min(), "mean_rating_max": means.max(),
              "equal_person_between_variance": float(means.var(ddof=0)), "mean_within_variance": float(within)}
    (OUT / "rating_differences.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def final(plan, dev):
    fresh = extract(ROOT / "sample", plan["fresh_ids"], ROOT / "out/improved/features")
    audit = reconcile(fresh, ROOT / "sample")
    audit.to_csv(OUT / "fresh_label_audit.csv", index=False)
    fresh = analysis_labels(audit, "official_csv")
    fresh.to_csv(OUT / "fresh_features.csv", index=False)
    assert set(fresh.participant_id) == set(plan["fresh_ids"])
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    rows, choices, splits = [], [], []
    for person in plan["fresh_ids"]:
        test = chronological(fresh.loc[fresh.participant_id == person])
        pool = strict_training(dev, test)
        zero, (cal_name, k), scores = select(pool)
        scores.to_csv(OUT / f"inner_{person}.csv", index=False)
        choices.append({"participant_id": person, "zero_model": zero, "calibration_model": cal_name,
                        "k": int(k), "train_rows": len(pool), "test_rows": len(test)})
        splits.append({"test_id": person, "train_ids": sorted(pool.participant_id.unique().tolist()),
                       "train_videos": sorted(pool.video.unique().tolist()), "test_videos": sorted(test.video.unique().tolist()),
                       "calibration_markers": test.start_marker.iloc[:CALIBRATION_N].tolist()})
        predictions = {name: predict(name, pool, test) for name in ["training_mean", "balanced_mean", "balanced_median", "old_gsr"]}
        predictions["old_ridge"] = old_predict("old_ridge", pool, test)
        predictions["selected"] = predict(zero, pool, test)
        for name, pred in predictions.items():
            for i, (_, trial) in enumerate(test.iterrows()):
                rows.append({"setting": "zero", "participant_id": person, "start_marker": trial.start_marker,
                             "model": name, "target": trial.rating_arousal, "prediction": float(pred[i]), "missing_gsr_fraction": 0})
        cal_targets = test.rating_arousal.iloc[:CALIBRATION_N].to_numpy()
        queries = query_mask(test)
        if not queries.any():
            raise ValueError("No distinct-video calibration queries remain")
        cal_pred = predict(cal_name, pool, test)
        query_pred = {"selected": calibrated(cal_pred, cal_targets, int(k)),
                      "zero_selected": predictions["selected"][CALIBRATION_N:],
                      "training_mean": predictions["training_mean"][CALIBRATION_N:],
                      "calibration_mean": np.full(len(test) - CALIBRATION_N, cal_targets.mean()),
                      "calibration_median": np.full(len(test) - CALIBRATION_N, np.median(cal_targets)),
                      "calibration_shrunk_mean": calibrated(predictions["training_mean"], cal_targets, 5)}
        for name, pred in query_pred.items():
            for (_, trial), value in zip(test.iloc[CALIBRATION_N:].loc[queries].iterrows(), pred[queries]):
                rows.append({"setting": "calibrated", "participant_id": person, "start_marker": trial.start_marker,
                             "model": name, "target": trial.rating_arousal, "prediction": float(value), "missing_gsr_fraction": 0})
        print(f"Completed {person}: zero={zero}; calibration={cal_name}, k={k}; {len(test)} rated trials", flush=True)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "selections.csv", index=False)
    (OUT / "split_audit.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    for setting, group in predictions.groupby("setting"):
        _, folds, summary, paired = compare(group)
        for name, frame in [("folds", folds), ("summary", summary), ("paired", paired)]:
            frame.to_csv(OUT / f"{setting}_{name}.csv", index=False)
        print(setting, summary[["model", "participant_macro_mae", "ci_low", "ci_high"]].to_string(index=False), flush=True)
    (OUT / "run_config.json").write_text(json.dumps({"plan": plan, "development_trials": len(dev),
        "fresh_trials": len(fresh), "fresh_query_trials": int(predictions.loc[(predictions.setting == "calibrated") & (predictions.model == "selected")].shape[0]),
        "source_hashes": hashes()}, indent=2), encoding="utf-8")


def run(stage, part):
    plan = plan_study()
    if stage == "download":
        files = []
        for person in plan["fresh_ids"]:
            stem = f"PREPROCESSED/{person}/{person}_day-1"
            files += [stem + "_metadata.json", stem + "_task-emotion-video_multimodal.bdf", stem + "_task-emotion-video_multimodal.record_map"]
        snapshot_download(plan["repository"], repo_type="dataset", revision=plan["revision"], local_dir=ROOT / "sample", allow_patterns=files, max_workers=3)
        return
    if stage == "features":
        extract(ROOT / "sample", plan["fresh_ids"][part::2], ROOT / "out/improved/features")
        return
    dev = development()
    assert set(dev.participant_id) == set(plan["development_ids"])
    dev.to_csv(OUT / "development_features.csv", index=False)
    diagnostics(dev)
    if stage == "development":
        zero, cal, scores = select(dev)
        scores.to_csv(OUT / "development_cv.csv", index=False)
        print("Development winners only:", zero, cal, flush=True)
        print(scores.loc[scores.setting == "zero"].groupby("candidate").mae.mean().sort_values().to_string(), flush=True)
    else:
        final(plan, dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["download", "features", "development", "final"], default="development")
    parser.add_argument("--part", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.stage, args.part)
