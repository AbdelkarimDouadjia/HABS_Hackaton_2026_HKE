"""Frozen candidate search with nested participant/video validation and fresh participants."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from audit_labels import analysis_labels, reconcile
from enhanced_features import EEG_EXTRA, GSR_EXTRA, extract
from process import EEG_COLS, GSR_COLS, estimator

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/improved"
SEED = 20261107
FEATURES = {"old": EEG_COLS + GSR_COLS, "old_gsr": GSR_COLS,
            "eeg": EEG_COLS + EEG_EXTRA, "gsr": GSR_COLS + GSR_EXTRA,
            "all": EEG_COLS + GSR_COLS + EEG_EXTRA + GSR_EXTRA + ["eeg_quality", "gsr_quality"]}
# Fixed small search. No participant/video ID, category, marker, or metadata rating enters X.
CANDIDATES = ["median", "old_ridge", "old_gsr", "all_ridge_10", "all_ridge_100", "all_ridge_1000",
              "all_svr_1", "all_svr_10", "eeg_svr_1", "gsr_svr_1", "all_trees", "all_boost"]
BASELINES = ["median", "old_ridge", "old_gsr", "old_eeg", "old_gated"]


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("improve_models.py", "enhanced_features.py", "process.py", "audit_labels.py")}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "study_plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if plan["source_hashes"] != source_hashes():
            raise ValueError("Frozen study source changed. Do not silently reuse a test set after tuning.")
        return plan
    prior = json.loads((ROOT / "out/followup/study_plan.json").read_text())
    development = sorted(prior["pilot_ids"] + prior["new_ids"])
    files = set(json.loads((ROOT / "out/followup/repository_files.json").read_text()))
    labels = pd.read_csv(ROOT / "sample/labels_train.csv", na_values=["TESTSUBJECT"])
    cohort = set(labels.loc[(labels.cohort == 1) & (labels.day == 1), "participant_id"])
    available = {Path(f).parent.name for f in files if f.startswith("PREPROCESSED/")
                 and f.endswith("_day-1_task-emotion-video_multimodal.bdf")}
    pool = sorted((cohort & available) - set(development))
    fresh = sorted(np.random.default_rng(SEED).choice(pool, 12, replace=False).tolist())
    plan = {"repository": prior["repository"], "revision": prior["revision"], "selection_seed": SEED,
            "development_ids": development, "fresh_test_ids": fresh, "candidate_count": len(pool),
            "candidates": CANDIDATES, "source_hashes": source_hashes(),
            "label_policy": "official_csv only; metadata ratings excluded",
            "selection": "Minimum participant-macro MAE in strict leave-one-development-participant-out CV; ties use candidate order",
            "final_protocol": "For each fresh participant, first exclude all their videos from development. Repeat full inner selection on that pool, then refit. No fresh ID in selection or training.",
            "primary_comparison": "Nested-selected procedure versus training median; paired participant MAE difference",
            "secondary": "Prespecified old fusion, unimodal and gated models; all secondary intervals descriptive",
            "failure_scenarios": [0, .5, 1],
            "limits": ["Single cohort, twelve fresh IDs, organizer preprocessing, official-label coverage only",
                       "24 previous participants are development data, not new confirmation"]}
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print("Saved protocol before new recordings/results:", fresh, flush=True)
    return plan


def download(plan):
    files = []
    for person in plan["fresh_test_ids"]:
        prefix = f"PREPROCESSED/{person}/{person}_day-1"
        files.extend([prefix + "_metadata.json", prefix + "_task-emotion-video_multimodal.bdf",
                      prefix + "_task-emotion-video_multimodal.record_map"])
    snapshot_download(plan["repository"], repo_type="dataset", revision=plan["revision"],
                      local_dir=ROOT / "sample", allow_patterns=files, max_workers=3)


def strict_training(pool, validation):
    train = pool.loc[~pool.participant_id.isin(validation.participant_id)
                     & ~pool.video.isin(validation.video)].copy()
    assert set(train.participant_id).isdisjoint(validation.participant_id)
    assert set(train.video).isdisjoint(validation.video)
    if len(train) < 30 or train.participant_id.nunique() < 3:
        raise ValueError("Too few rows/participants after joint exclusion")
    return train


def model_spec(name):
    if name == "old_ridge":
        return FEATURES["old"], estimator()
    if name in ("old_gsr", "old_eeg"):
        return (GSR_COLS if name == "old_gsr" else EEG_COLS), estimator()
    feature_set = name.split("_")[0]
    if "ridge" in name:
        model = Ridge(alpha=float(name.rsplit("_", 1)[1]))
    elif "svr" in name:
        model = SVR(C=float(name.rsplit("_", 1)[1]), epsilon=.2, gamma="scale")
    elif name == "all_trees":
        model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=10, max_features=.7,
                                    random_state=SEED, n_jobs=1)
    elif name == "all_boost":
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, max_leaf_nodes=7,
                                              min_samples_leaf=20, l2_regularization=10,
                                              early_stopping=False, random_state=SEED)
    else:
        raise ValueError(name)
    return FEATURES[feature_set], Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                           ("scale", StandardScaler()), ("model", model)])


def predict(name, train, test, clip=True):
    target = train.rating_arousal.to_numpy()
    median = np.full(len(test), np.median(target))
    if name == "median":
        return median
    if name == "old_gated":
        ep, gp = predict("old_eeg", train, test, clip=False), predict("old_gsr", train, test, clip=False)
        eq, gq = test.eeg_quality.to_numpy(), test.gsr_quality.to_numpy()
        return np.clip(np.divide(eq * ep + gq * gp, eq + gq, out=median.copy(), where=eq + gq > 0), 1, 9)
    if name in ("old_gsr", "old_eeg"):
        train = train.loc[train["gsr_quality" if name == "old_gsr" else "eeg_quality"] > 0]
        if len(train) < 20:
            raise ValueError("Insufficient available-modality training rows")
    columns, model = model_spec(name)
    fit_kwargs = {}
    if not name.startswith("old_"):
        # Each participant has equal total fitting weight; normalize to mean one.
        count = train.participant_id.map(train.participant_id.value_counts()).to_numpy()
        weights = 1 / count
        fit_kwargs["model__sample_weight"] = weights / weights.mean()
    model.fit(train[columns].to_numpy(), train.rating_arousal.to_numpy(), **fit_kwargs)
    prediction = model.predict(test[columns].to_numpy())
    return np.clip(prediction, 1, 9) if clip else prediction


def select(pool):
    scores = []
    for person in sorted(pool.participant_id.unique()):
        valid = pool.loc[pool.participant_id == person]
        train = strict_training(pool, valid)
        for name in CANDIDATES:
            prediction = predict(name, train, valid)
            scores.append({"validation_id": person, "candidate": name,
                           "mae": float(np.mean(abs(prediction - valid.rating_arousal.to_numpy()))),
                           "train_rows": len(train), "validation_rows": len(valid)})
    scores = pd.DataFrame(scores)
    ranking = scores.groupby("candidate").mae.mean().reindex(CANDIDATES)
    return ranking.idxmin(), scores


def mask_gsr(table, fraction):
    masked = table.copy()
    u = np.array([int(hashlib.sha256(f"{SEED}:{p}:{m}".encode()).hexdigest()[:8], 16) / 2**32
                  for p, m in zip(table.participant_id, table.start_marker)])
    absent = u < fraction
    masked.loc[absent, GSR_COLS + GSR_EXTRA] = np.nan
    masked.loc[absent, "gsr_quality"] = 0.
    return masked


def compare(predictions):
    predictions = predictions.copy()
    predictions["absolute_error"] = abs(predictions.target - predictions.prediction)
    folds = predictions.groupby(["missing_gsr_fraction", "participant_id", "model"], as_index=False).agg(
        mae=("absolute_error", "mean"), trials=("target", "size"))
    summaries, comparisons = [], []
    rng = np.random.default_rng(SEED)
    for missing, group in folds.groupby("missing_gsr_fraction"):
        wide = group.pivot(index="participant_id", columns="model", values="mae")
        boot = rng.integers(0, len(wide), size=(10000, len(wide)))
        for name in wide:
            values = wide[name].to_numpy()
            ci = np.quantile(values[boot].mean(axis=1), [.025, .975])
            summaries.append({"missing_gsr_fraction": missing, "model": name, "participant_macro_mae": values.mean(),
                              "ci_low": ci[0], "ci_high": ci[1], "participants": len(wide)})
            if name == "selected":
                continue
            difference = (wide[name] - wide.selected).to_numpy()
            ci = np.quantile(difference[boot].mean(axis=1), [.025, .975])
            # Descriptive exact paired sign-flip, no claims from secondary comparisons.
            flips = np.array(list(itertools.product([-1, 1], repeat=len(wide))))
            p = np.mean(abs((flips * difference).mean(axis=1)) >= abs(difference.mean()) - 1e-12)
            comparisons.append({"missing_gsr_fraction": missing, "baseline": name,
                                "baseline_minus_selected": difference.mean(), "ci_low": ci[0], "ci_high": ci[1],
                                "two_sided_signflip_p": p, "participants_improved": int((difference > 0).sum())})
    return predictions, folds, pd.DataFrame(summaries), pd.DataFrame(comparisons)


def report_plot(summary, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    natural = summary.loc[summary.missing_gsr_fraction == 0].sort_values("participant_macro_mae")
    labels = {"selected": "Nested-selected model", "median": "Training median", "old_ridge": "Original early fusion",
              "old_gsr": "Original GSR", "old_eeg": "Original EEG", "old_gated": "Original gated fusion"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    y = np.arange(len(natural))
    ax[0].errorbar(natural.participant_macro_mae, y, xerr=np.vstack([
        natural.participant_macro_mae - natural.ci_low, natural.ci_high - natural.participant_macro_mae]),
        fmt="o", color="#176c81", capsize=4)
    ax[0].set_yticks(y, [labels[n] for n in natural.model])
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Participant-macro MAE (lower is better)")
    ax[0].set_title("Natural data · 95% participant bootstrap")
    wide = folds.loc[folds.missing_gsr_fraction == 0].pivot(index="participant_id", columns="model", values="mae")
    gain = (wide["median"] - wide.selected).sort_values()
    ax[1].barh(np.arange(len(gain)), gain, color=["#176c81" if v > 0 else "#b75c48" for v in gain])
    ax[1].set_yticks(np.arange(len(gain)), [f"Test participant {i+1}" for i in range(len(gain))])
    ax[1].axvline(0, color="black", lw=.8)
    ax[1].set_xlabel("Median MAE − selected MAE (positive = gain)")
    ax[1].set_title("Paired gains, ordered by size")
    fig.suptitle("Fresh participants and unseen videos · frozen nested model selection", fontsize=13)
    fig.savefig(OUT / "final_comparison.png", dpi=170)
    plt.close(fig)


def run(stage):
    plan = prepare()
    if stage == "download":
        download(plan)
        return
    dev = extract(ROOT / "sample", plan["development_ids"], OUT / "features")
    dev = analysis_labels(reconcile(dev, ROOT / "sample"), "official_csv")
    dev.to_csv(OUT / "development_features.csv", index=False)
    if stage == "development":
        selected, scores = select(dev)
        scores.to_csv(OUT / "development_cv.csv", index=False)
        print(scores.groupby("candidate").mae.mean().sort_values().to_string(), flush=True)
        print("Development winner (exploratory only):", selected, flush=True)
        return
    fresh = extract(ROOT / "sample", plan["fresh_test_ids"], OUT / "features")
    audited = reconcile(fresh, ROOT / "sample")
    audited.to_csv(OUT / "fresh_label_audit.csv", index=False)
    fresh = analysis_labels(audited, "official_csv")
    fresh.to_csv(OUT / "fresh_features.csv", index=False)
    assert set(dev.participant_id) == set(plan["development_ids"])
    assert set(fresh.participant_id) == set(plan["fresh_test_ids"])
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    rows, selections, splits = [], [], []
    for person in plan["fresh_test_ids"]:
        test = fresh.loc[fresh.participant_id == person]
        pool = strict_training(dev, test)
        winner, inner = select(pool)
        inner.to_csv(OUT / f"inner_selection_{person}.csv", index=False)
        selections.append({"participant_id": person, "selected_model": winner, "train_rows": len(pool),
                           "test_rows": len(test), "inner_macro_mae": inner.loc[inner.candidate == winner, "mae"].mean()})
        splits.append({"test_id": person, "training_ids": sorted(pool.participant_id.unique().tolist()),
                       "training_videos": sorted(pool.video.unique().tolist()), "test_videos": sorted(test.video.unique().tolist())})
        for missing in plan["failure_scenarios"]:
            masked = mask_gsr(test, missing)
            for name in BASELINES + ["selected"]:
                prediction = predict(winner if name == "selected" else name, pool, masked)
                for (_, trial), pred in zip(test.iterrows(), prediction):
                    rows.append({"participant_id": person, "start_marker": trial.start_marker, "video": trial.video,
                                 "missing_gsr_fraction": missing, "model": name,
                                 "target": trial.rating_arousal, "prediction": float(pred)})
        print(f"Final fold {person}: selected {winner}, {len(pool)} training / {len(test)} test trials", flush=True)
    predictions, folds, summary, comparisons = compare(pd.DataFrame(rows))
    for filename, table in [("predictions", predictions), ("fold_metrics", folds), ("summary", summary),
                             ("paired_comparisons", comparisons), ("selections", pd.DataFrame(selections))]:
        table.to_csv(OUT / f"{filename}.csv", index=False)
    (OUT / "split_audit.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    config = {"plan": plan, "development_trials": len(dev), "fresh_trials": len(fresh),
              "feature_counts": {k: len(v) for k, v in FEATURES.items()}, "verified_source_hashes": source_hashes()}
    (OUT / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    report_plot(summary, folds)
    print(summary.loc[summary.missing_gsr_fraction == 0].to_string(index=False), flush=True)
    print(comparisons.loc[comparisons.missing_gsr_fraction == 0].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["download", "development", "final"], default="development")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.stage)
