"""Verify saved experiments and compare against additional constant predictors.

Constants are secondary diagnostics, added after protocol freeze; they never
enter model selection or change the primary prespecified median comparison.
"""
import json

import numpy as np
import pandas as pd

from improve_models import CANDIDATES, OUT, compare, source_hashes, strict_training


def participant_median(train):
    values = train.rating_arousal.to_numpy()
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    half = weights.sum() / 2
    index = np.searchsorted(cumulative, half - 1e-12)
    if np.isclose(cumulative[index], half, rtol=0, atol=1e-12) and index + 1 < len(values):
        return float((values[index] + values[index + 1]) / 2)
    return float(values[index])


def main():
    config = json.loads((OUT / "run_config.json").read_text())
    plan = config["plan"]
    assert plan["source_hashes"] == config["verified_source_hashes"] == source_hashes()
    dev = pd.read_csv(OUT / "development_features.csv")
    fresh = pd.read_csv(OUT / "fresh_features.csv")
    pred = pd.read_csv(OUT / "predictions.csv")
    selected = pd.read_csv(OUT / "selections.csv")
    assert len(dev) == 611 and len(fresh) == 338
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    assert set(fresh.participant_id) == set(plan["fresh_test_ids"])
    assert len(pred) == len(fresh) * 6 * 3
    assert pred.prediction.between(1, 9).all() and np.isfinite(pred.prediction).all()
    assert not pred.duplicated(["participant_id", "start_marker", "model", "missing_gsr_fraction"]).any()
    assert pred.groupby(["model", "missing_gsr_fraction"]).size().eq(len(fresh)).all()
    joined = pred.merge(fresh[["participant_id", "start_marker", "video", "rating_arousal"]],
                        on=["participant_id", "start_marker"], how="left", validate="many_to_one",
                        suffixes=("", "_source"), indicator=True)
    assert joined._merge.eq("both").all() and joined.video.eq(joined.video_source).all()
    np.testing.assert_array_equal(joined.target, joined.rating_arousal)
    full_missing = pred.loc[pred.missing_gsr_fraction == 1].pivot(
        index=["participant_id", "start_marker"], columns="model", values="prediction")
    np.testing.assert_allclose(full_missing.old_gated, full_missing.old_eeg)
    splits = json.loads((OUT / "split_audit.json").read_text())
    extra = []
    for split in splits:
        person = split["test_id"]
        assert set(split["training_ids"]) <= set(plan["development_ids"])
        assert set(split["training_videos"]).isdisjoint(split["test_videos"])
        test = fresh.loc[fresh.participant_id == person]
        train = strict_training(dev, test)
        assert set(train.participant_id) == set(split["training_ids"])
        assert set(train.video) == set(split["training_videos"])
        inner = pd.read_csv(OUT / f"inner_selection_{person}.csv")
        assert set(inner.validation_id) <= set(plan["development_ids"])
        assert set(inner.candidate) == set(CANDIDATES)
        assert not inner.duplicated(["validation_id", "candidate"]).any()
        assert inner.groupby("candidate").size().eq(train.participant_id.nunique()).all()
        for validation_id, scores in inner.groupby("validation_id"):
            valid = train.loc[train.participant_id == validation_id]
            inner_train = strict_training(train, valid)
            assert set(inner_train.video).isdisjoint(test.video)
            assert scores.train_rows.eq(len(inner_train)).all()
            assert scores.validation_rows.eq(len(valid)).all()
        winner = inner.groupby("candidate").mae.mean().reindex(CANDIDATES).idxmin()
        assert winner == selected.set_index("participant_id").loc[person, "selected_model"]
        for name, value in [("training_mean", float(train.rating_arousal.mean())),
                            ("participant_balanced_median", participant_median(train))]:
            for _, row in test.iterrows():
                extra.append({"participant_id": person, "start_marker": row.start_marker, "video": row.video,
                              "missing_gsr_fraction": 0, "model": name,
                              "target": row.rating_arousal, "prediction": value})
    natural_selected = pred.loc[(pred.model == "selected") & (pred.missing_gsr_fraction == 0)]
    diagnostic, folds, summary, paired = compare(pd.concat([natural_selected, pd.DataFrame(extra)], ignore_index=True))
    for name, table in [("predictions", diagnostic), ("folds", folds), ("summary", summary), ("paired", paired)]:
        table.to_csv(OUT / f"constant_diagnostic_{name}.csv", index=False)
    report = {"passed": True, "development_trials": len(dev), "fresh_trials": len(fresh),
              "fresh_participants": fresh.participant_id.nunique(), "predictions_checked": len(pred),
              "source_hashes_unchanged": True, "selection_recomputed_from_inner_scores": True,
              "all_models_use_identical_trials": True, "full_missing_gsr_fallback_verified": True,
              "constant_diagnostic": "Secondary, added after protocol freeze; primary analysis unchanged"}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
