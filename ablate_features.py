"""Development-only feature ablation; does not choose or alter the final-test method."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from improve_models import FEATURES, OUT, model_spec, strict_training


def main():
    data = pd.read_csv(OUT / "development_features.csv")
    plan = json.loads((OUT / "study_plan.json").read_text())
    assert set(data.participant_id) == set(plan["development_ids"])
    assert set(data.participant_id).isdisjoint(plan["fresh_test_ids"])
    rows = []
    for person in sorted(data.participant_id.unique()):
        valid = data.loc[data.participant_id == person]
        train = strict_training(data, valid)
        counts = train.participant_id.map(train.participant_id.value_counts()).to_numpy()
        weights = 1 / counts
        weights /= weights.mean()
        for alpha in (100, 1000):
            for name in ("old", "eeg", "gsr", "all"):
                columns = FEATURES[name]
                _, model = model_spec(f"all_ridge_{alpha}")
                model.fit(train[columns].to_numpy(), train.rating_arousal.to_numpy(), model__sample_weight=weights)
                pred = np.clip(model.predict(valid[columns].to_numpy()), 1, 9)
                assert np.isfinite(pred).all()
                rows.append({"participant_id": person, "features": name, "alpha": alpha,
                             "feature_count": len(columns), "test_trials": len(valid),
                             "mae": float(np.mean(abs(valid.rating_arousal.to_numpy() - pred)))})
    folds = pd.DataFrame(rows)
    assert folds.groupby(["features", "alpha"]).test_trials.sum().eq(len(data)).all()
    summary = folds.groupby(["features", "alpha"], as_index=False).agg(participant_macro_mae=("mae", "mean"))
    folds.to_csv(OUT / "development_ablation_folds.csv", index=False)
    summary.to_csv(OUT / "development_ablation_summary.csv", index=False)
    (OUT / "development_ablation_config.json").write_text(json.dumps({
        "scope": "Exploratory development-only; final nested search unchanged",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "development_ids": plan["development_ids"], "alphas": [100, 1000],
        "weighting": "Equal total fitting weight per participant, normalized to mean one"
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
