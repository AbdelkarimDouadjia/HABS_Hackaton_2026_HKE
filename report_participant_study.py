"""Independent split/target/selection audit and scientific figures for participant study."""
import json

import numpy as np
import pandas as pd

from improve_models import strict_training
from participant_study import (CALIBRATION_N, CANDIDATES, OUT, SHRINKAGE, calibrated,
                               chronological, hashes, query_mask)


def audit():
    config = json.loads((OUT / "run_config.json").read_text())
    plan = config["plan"]
    assert plan["source_hashes"] == hashes() == config["source_hashes"]
    dev = pd.read_csv(OUT / "development_features.csv")
    fresh = pd.read_csv(OUT / "fresh_features.csv")
    predictions = pd.read_csv(OUT / "predictions.csv")
    choices = pd.read_csv(OUT / "selections.csv").set_index("participant_id")
    splits = json.loads((OUT / "split_audit.json").read_text())
    assert set(dev.participant_id) == set(plan["development_ids"])
    assert set(fresh.participant_id) == set(plan["fresh_ids"])
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    assert not predictions.duplicated(["setting", "participant_id", "start_marker", "model"]).any()
    assert predictions.prediction.between(1, 9).all()
    target = predictions.merge(fresh[["participant_id", "start_marker", "rating_arousal"]],
                               on=["participant_id", "start_marker"], how="left", validate="many_to_one")
    np.testing.assert_array_equal(target.target, target.rating_arousal)
    for split in splits:
        person = split["test_id"]
        test = chronological(fresh.loc[fresh.participant_id == person])
        train = strict_training(dev, test)
        assert set(train.participant_id) == set(split["train_ids"])
        assert set(train.video) == set(split["train_videos"])
        assert set(train.video).isdisjoint(split["test_videos"])
        assert test.start_marker.iloc[:CALIBRATION_N].tolist() == split["calibration_markers"]
        scores = pd.read_csv(OUT / f"inner_{person}.csv")
        assert not scores.duplicated(["validation_id", "setting", "candidate", "k"]).any()
        assert set(scores.candidate) == set(CANDIDATES)
        zero = scores.loc[scores.setting == "zero"].groupby("candidate").mae.mean().reindex(CANDIDATES).idxmin()
        pairs = [(name, k) for name in CANDIDATES for k in SHRINKAGE]
        cal = scores.loc[scores.setting == "calibrated"].groupby(["candidate", "k"]).mae.mean().reindex(pairs).idxmin()
        assert zero == choices.loc[person, "zero_model"]
        assert cal == (choices.loc[person, "calibration_model"], choices.loc[person, "k"])
        for validation_id, inner in scores.groupby("validation_id"):
            valid = train.loc[train.participant_id == validation_id]
            inner_train = strict_training(train, valid)
            assert set(inner_train.video).isdisjoint(test.video)
            assert inner.train_rows.eq(len(inner_train)).all()
            for setting, subset in inner.groupby("setting"):
                expected = int(query_mask(chronological(valid)).sum()) if setting == "calibrated" else len(valid)
                assert subset.validation_rows.eq(expected).all()
        queries = query_mask(test)
        query_table = test.iloc[CALIBRATION_N:].loc[queries]
        assert set(query_table.video).isdisjoint(test.video.iloc[:CALIBRATION_N])
        for setting, expected in [("zero", test), ("calibrated", query_table)]:
            pred = predictions.loc[(predictions.participant_id == person) & (predictions.setting == setting)]
            assert pred.model.nunique() == 6
            assert pred.groupby("model").size().eq(len(expected)).all()
            assert set(pred.start_marker) == set(expected.start_marker)
        # Calibration-only predictors are reconstructed solely from the permitted five labels.
        actual = predictions.loc[(predictions.participant_id == person) & (predictions.setting == "calibrated")]
        cal_y = test.rating_arousal.iloc[:CALIBRATION_N].to_numpy()
        np.testing.assert_allclose(actual.loc[actual.model == "calibration_mean", "prediction"], cal_y.mean())
        np.testing.assert_allclose(actual.loc[actual.model == "calibration_median", "prediction"], np.median(cal_y))
        expected_shrunk = calibrated(np.full(len(test), train.rating_arousal.mean()), cal_y, 5)
        np.testing.assert_allclose(actual.loc[actual.model == "calibration_shrunk_mean", "prediction"], expected_shrunk[queries])
    report = {"passed": True, "development_participants": dev.participant_id.nunique(),
              "fresh_participants": fresh.participant_id.nunique(), "development_trials": len(dev),
              "fresh_trials": len(fresh), "query_trials": config["fresh_query_trials"],
              "predictions_checked": len(predictions), "source_hashes_unchanged": True,
              "inner_selections_verified": True, "identical_query_coverage_verified": True,
              "calibration_query_disjoint": True, "primary_baseline": "training_mean"}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"selected": "Validation-selected approach", "training_mean": "Training mean",
             "balanced_mean": "Participant-balanced mean", "balanced_median": "Participant-balanced median",
             "old_gsr": "Original GSR", "old_ridge": "Original fusion", "zero_selected": "Zero-rating approach on queries",
             "calibration_mean": "First-five rating mean", "calibration_median": "First-five rating median",
             "calibration_shrunk_mean": "Shrunk first-five mean"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    for ax, setting, title in zip(axes, ["zero", "calibrated"], ["No participant ratings · all rated trials", "Five ratings given · separate query trials"]):
        summary = pd.read_csv(OUT / f"{setting}_summary.csv").sort_values("participant_macro_mae")
        ax.errorbar(summary.participant_macro_mae, np.arange(len(summary)),
                    xerr=np.vstack([summary.participant_macro_mae - summary.ci_low, summary.ci_high - summary.participant_macro_mae]),
                    fmt="o", capsize=4, color="#176c81")
        ax.set_yticks(np.arange(len(summary)), [names[n] for n in summary.model])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Participant-macro MAE (lower is better)")
    fig.suptitle("Participant normalization and rating adaptation · fresh people and unseen video IDs\n95% participant-bootstrap intervals; settings use different trial coverage", fontsize=13)
    fig.savefig(OUT / "fresh_comparison.png", dpi=170)
    plt.close(fig)
    stats = pd.read_csv(OUT / "development_rating_scales.csv").sort_values("mean")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    ax.plot(np.arange(1, len(stats) + 1), stats["mean"], "o", color="#176c81")
    ax.set_xlabel("Development participant (ordered by mean rating)")
    ax.set_ylabel("Mean arousal rating (1–9)")
    ax.set_ylim(1, 9)
    ax.set_title("Observed participant differences · development data only\nStimulus mix and state can also explain these differences", fontsize=12)
    fig.savefig(OUT / "development_rating_differences.png", dpi=170)
    plt.close(fig)


def constant_diagnostic():
    """Exploratory contrast for the fixed calibration-only baseline; no model changes."""
    folds = pd.read_csv(OUT / "calibrated_folds.csv").pivot(index="participant_id", columns="model", values="mae")
    gain = (folds.training_mean - folds.calibration_shrunk_mean).to_numpy()
    indices = np.random.default_rng(20261107).integers(0, len(gain), (10000, len(gain)))
    interval = np.quantile(gain[indices].mean(axis=1), [.025, .975])
    table = pd.DataFrame([{"scope": "Exploratory secondary contrast; model and k=5 were fixed before fresh scoring",
                           "baseline": "training_mean", "method": "calibration_shrunk_mean",
                           "baseline_minus_method": gain.mean(), "ci_low": interval[0], "ci_high": interval[1],
                           "participants_improved": int((gain > 0).sum()), "participants": len(gain)}])
    table.to_csv(OUT / "calibration_constant_diagnostic.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    audit()
    figures()
    constant_diagnostic()
