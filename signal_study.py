"""Development signal audit, fixed preprocessing comparison, and final nine-person test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_labels import analysis_labels, reconcile
from clean_signals import CAL_COLS, E_COLS, G_COLS, extract_clean
from improve_models import compare, strict_training, predict as old_predict
from participant_study import calibrated, chronological, query_mask, predict as previous_predict
from process import GSR_COLS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/signal_audit"
GROUPS = {"voltage": GSR_COLS, "cal": CAL_COLS,
          "eda": G_COLS + ["clean_gsr_quality"], "eeg": E_COLS + ["clean_eeg_quality"],
          "fusion": E_COLS + G_COLS + ["clean_eeg_quality", "clean_gsr_quality"]}
GROUPS["compact"] = [c for c in E_COLS if c.endswith("_relative") or c.endswith("_change")] + GROUPS["eda"] + ["clean_eeg_quality"]
CANDIDATES = ["training_mean", "old_gsr", "old_raw", "voltage_10", "cal_10", "cal_1000",
              "eda_100", "eda_1000", "eeg_100", "eeg_1000", "fusion_100", "fusion_1000",
              "compact_1000", "center_1000"]
ZERO_BASELINES = ["training_mean", "old_gsr", "old_raw", "cal_10", "eda_1000", "eeg_1000", "fusion_1000"]


def hashes():
    names = ["signal_study.py", "clean_signals.py", "participant_study.py", "improve_models.py",
             "process.py", "enhanced_features.py", "audit_labels.py", "check_model_results.py"]
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def reservation():
    return json.loads((OUT / "reservation.json").read_text())


def load_development():
    frames = [pd.read_csv(OUT / "features" / f"{p}.csv") for p in reservation()["development_ids"]]
    features = pd.concat(frames, ignore_index=True)
    old = pd.concat([pd.read_csv(ROOT / "out/participant_study/development_features.csv"),
                     pd.read_csv(ROOT / "out/participant_study/fresh_features.csv")], ignore_index=True)
    keys = ["participant_id", "day", "start_marker"]
    result = features.merge(old[keys + ["video", "rating_arousal", "cohort"]], on=keys, how="inner", validate="one_to_one")
    assert len(result) == len(old) == 1344
    assert set(result.participant_id) == set(reservation()["development_ids"])
    # Reading with MNE must preserve the legacy features, rather than silently improve the comparator.
    from improve_models import FEATURES
    parity = result.merge(old, on=keys, suffixes=("_new", "_old"), validate="one_to_one")
    max_error = 0.
    for col in FEATURES["all"]:
        a, b = parity[col + "_new"], parity[col + "_old"]
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)
        if np.isfinite(a).any(): max_error = max(max_error, float(np.nanmax(abs(a - b))))
    (OUT / "legacy_parity.json").write_text(json.dumps({"trials": len(old), "max_absolute_difference": max_error,
                                                       "rtol": 1e-6, "atol": 1e-6}, indent=2))
    return result


def predict(name, train, test):
    if name == "training_mean": return np.full(len(test), train.rating_arousal.mean())
    if name == "old_gsr": return old_predict(name, train, test)
    if name == "old_raw": return previous_predict("raw_all_1000", train, test)
    group, alpha = name.split("_")
    columns = GROUPS["fusion" if group == "center" else group]
    target = train.rating_arousal.to_numpy(dtype=float).copy()
    means = train.groupby("participant_id").rating_arousal.mean()
    if group == "center": target -= train.participant_id.map(means).to_numpy()
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=float(alpha)))
    model.fit(train[columns].to_numpy(), target, ridge__sample_weight=weights)
    prediction = model.predict(test[columns].to_numpy())
    if group == "center": prediction += means.mean()
    return np.clip(prediction, 1, 9)


def select(pool):
    rows = []
    for person in sorted(pool.participant_id.unique()):
        valid = chronological(pool.loc[pool.participant_id == person])
        train = strict_training(pool, valid)
        y = valid.rating_arousal.to_numpy()
        queries = query_mask(valid)
        for name in CANDIDATES:
            pred = predict(name, train, valid)
            rows.append({"validation_id": person, "candidate": name, "setting": "zero", "mae": np.mean(abs(y - pred)),
                         "train_rows": len(train), "validation_rows": len(valid)})
            if queries.any():
                cp = calibrated(pred, y[:5], 5)[queries]
                rows.append({"validation_id": person, "candidate": name, "setting": "calibrated", "mae": np.mean(abs(y[5:][queries] - cp)),
                             "train_rows": len(train), "validation_rows": int(queries.sum())})
    scores = pd.DataFrame(rows)
    winners = {setting: group.groupby("candidate").mae.mean().reindex(CANDIDATES).idxmin()
               for setting, group in scores.groupby("setting")}
    return winners, scores


def freeze():
    config = json.loads((OUT / "development_config.json").read_text())
    assert config["source_hashes"] == hashes(), "Re-run development after source changes"
    plan = {**reservation(), "source_hashes": hashes(), "candidates": CANDIDATES,
            "calibration_n": 5, "calibration_shrinkage_k": 5,
            "primary": "Calibrated selected procedure versus fixed calibration-only shrunk mean on identical query trials",
            "secondary": "Zero-rating selected procedure versus training mean; predefined preprocessing/unimodal baselines",
            "selection": "For each final person, exclude their video IDs from development before all inner CV; inner leave-person-out also removes validation video IDs. All normalizers/imputers/models/target means use training rows only.",
            "query_rule": "First five rated chronological trials calibrate offset; discard their video IDs from later queries",
            "preprocessing": "Organizer voltage-to-uS calibration with range/flatness flags; trial-local video-only EDA dynamics; trial-local EEG 1-40 Hz, eight 1-s blocks, artifact rejection, median reference and robust PSD features. Keep all eligible labelled trials; missing features imputed.",
            "limits": ["Nine final participants, single cohort, exploratory intervals, shared stimuli across test persons",
                       "Organizer calibration table assumed applicable; clamping range explicitly flagged",
                       "Quality thresholds heuristic; earlier results informed design; remaining cohort-1 holdout is exhausted after this test"]}
    path = OUT / "study_plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan, "Do not rewrite a frozen study"
    else:
        assert all(not (OUT / "features" / f"{p}.csv").exists() for p in plan["fresh_ids"]), "Fresh signals were already extracted before freeze"
        path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        folder = OUT / "frozen_source"; folder.mkdir(exist_ok=True)
        for name in plan["source_hashes"]: (folder / name).write_bytes((ROOT / name).read_bytes())
    print("Final procedure frozen before reading final participant features/results", flush=True)
    return plan


def shuffle_control(dev):
    scores = pd.read_csv(OUT / "development_cv.csv")
    ranking = scores.loc[(scores.setting == "zero") & (scores.candidate != "training_mean")].groupby("candidate").mae.mean()
    name = ranking.idxmin()
    rows = []
    diagnostic = []
    for seed in range(10):
        errors = []
        for person in sorted(dev.participant_id.unique()):
            test = dev.loc[dev.participant_id == person]
            train = strict_training(dev, test)
            if seed == 0:
                actual = predict(name, train, test)
                fitted = predict(name, train, train)
                available = dev.loc[dev.participant_id != person]
                sampler = np.random.default_rng(20261109)
                matched = pd.concat([available.loc[available.participant_id == p].sample(n=len(g), random_state=int(sampler.integers(2**31)))
                                     for p, g in train.groupby("participant_id")])
                assert len(matched) == len(train)
                assert set(matched.participant_id).isdisjoint(test.participant_id)
                diagnostic.append({"participant_id": person, "candidate": name, "train_trials": len(train),
                                   "training_mae": np.mean(abs(fitted - train.rating_arousal.to_numpy())),
                                   "strict_mae": np.mean(abs(actual - test.rating_arousal.to_numpy())),
                                   "size_matched_video_overlap_mae": np.mean(abs(predict(name, matched, test) - test.rating_arousal.to_numpy())),
                                   "matched_shared_video_rows": int(matched.video.isin(test.video).sum())})
            rng = np.random.default_rng(20261109 + seed)
            train["rating_arousal"] = train.groupby("participant_id").rating_arousal.transform(lambda y: rng.permutation(y.to_numpy()))
            errors.append(np.mean(abs(predict(name, train, test) - test.rating_arousal.to_numpy())))
        rows.append({"candidate": name, "seed": seed, "mae": float(np.mean(errors)),
                     "scope": "Development sanity check; candidate chosen on unshuffled CV, not a formal permutation significance test"})
    pd.DataFrame(rows).to_csv(OUT / "development_shuffle_control.csv", index=False)
    pd.DataFrame(diagnostic).to_csv(OUT / "development_generalization_diagnostic.csv", index=False)
    print("Development shuffle control", name, "actual", ranking[name], "shuffled mean", np.mean([r["mae"] for r in rows]), flush=True)


def final(dev):
    plan = json.loads((OUT / "study_plan.json").read_text())
    assert plan["source_hashes"] == hashes()
    features = extract_clean(ROOT / "sample", plan["fresh_ids"], OUT / "features")
    audited = reconcile(features, ROOT / "sample")
    audited.to_csv(OUT / "fresh_label_audit.csv", index=False)
    fresh = analysis_labels(audited, "official_csv")
    fresh.to_csv(OUT / "fresh_features.csv", index=False)
    assert set(fresh.participant_id) == set(plan["fresh_ids"])
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    rows, selections, splits = [], [], []
    def record(setting, person, trials, name, pred):
        for (_, trial), value in zip(trials.iterrows(), pred):
            rows.append({"setting": setting, "participant_id": person, "start_marker": trial.start_marker,
                         "model": name, "target": trial.rating_arousal, "prediction": float(value), "missing_gsr_fraction": 0})
    for person in plan["fresh_ids"]:
        test = chronological(fresh.loc[fresh.participant_id == person]); query = query_mask(test)
        if not query.any(): raise ValueError("No calibration queries")
        pool = strict_training(dev, test)
        winners, scores = select(pool)
        scores.to_csv(OUT / f"inner_{person}.csv", index=False)
        selections.append({"participant_id": person, **winners, "train_rows": len(pool), "test_rows": len(test)})
        splits.append({"test_id": person, "train_ids": sorted(pool.participant_id.unique().tolist()),
                       "train_videos": sorted(pool.video.unique().tolist()), "test_videos": sorted(test.video.unique().tolist()),
                       "calibration_markers": test.start_marker.iloc[:5].tolist()})
        pred = {name: predict(name, pool, test) for name in set(ZERO_BASELINES + list(winners.values()))}
        for name in ZERO_BASELINES: record("zero", person, test, name, pred[name])
        record("zero", person, test, "selected", pred[winners["zero"]])
        targets = test.rating_arousal.iloc[:5].to_numpy(); queries = test.iloc[5:].loc[query]
        cp = {"selected": calibrated(pred[winners["calibrated"]], targets, 5)[query],
              "calibration_shrunk_mean": calibrated(pred["training_mean"], targets, 5)[query],
              "zero_selected": pred[winners["zero"]][5:][query], "training_mean": pred["training_mean"][5:][query]}
        for name in ("old_raw", "cal_10", "eda_1000", "eeg_1000", "fusion_1000"):
            cp[name] = calibrated(pred[name], targets, 5)[query]
        for name, values in cp.items(): record("calibrated", person, queries, name, values)
        print(f"Final {person}: {winners}; {len(test)} rated / {len(queries)} queries", flush=True)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(OUT / "selections.csv", index=False)
    (OUT / "split_audit.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    for setting, group in predictions.groupby("setting"):
        _, folds, summary, paired = compare(group)
        for name, table in [("folds", folds), ("summary", summary), ("paired", paired)]: table.to_csv(OUT / f"{setting}_{name}.csv", index=False)
        print(setting, summary[["model", "participant_macro_mae"]].to_string(index=False), flush=True)
    (OUT / "run_config.json").write_text(json.dumps({"plan": plan, "source_hashes": hashes(), "development_trials": len(dev),
        "fresh_trials": len(fresh), "queries": int(((predictions.setting == "calibrated") & (predictions.model == "selected")).sum())}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["development", "shuffle", "freeze", "final"], default="development")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        dev = load_development(); dev.to_csv(OUT / "development_features.csv", index=False)
        if args.stage == "development":
            winners, scores = select(dev)
            scores.to_csv(OUT / "development_cv.csv", index=False)
            (OUT / "development_config.json").write_text(json.dumps({"source_hashes": hashes(), "winners": winners}, indent=2))
            print(winners, flush=True)
            print(scores.groupby(["setting", "candidate"]).mae.mean().to_string(), flush=True)
        elif args.stage == "shuffle": shuffle_control(dev)
        elif args.stage == "freeze": freeze()
        else: final(dev)
