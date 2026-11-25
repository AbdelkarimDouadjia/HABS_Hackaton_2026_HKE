# Generated from research/h100/ratings.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""Rating prediction on locked recorded-ID and stimulus-theme splits."""
from hashlib import sha256

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import FEATURES, MODALITIES, QUALITY, RATINGS

CONTEXT_CATEGORICAL = ["cohort", "video", "theme", "category"]
CONTEXT_NUMERIC = ["day", "duration", "order", "exposure"]


def fraction(value, seed, namespace):
    return int.from_bytes(sha256(f"{seed}/{namespace}/{value}".encode()).digest()[:8], "big") / 2**64


def eval_populations(frame, cfg):
    # A clip with conflicting themes could cross roles under different labels.
    eligible = frame[frame.theme.ne("")].copy()
    counts = eligible.groupby("video").theme.nunique()
    eligible = eligible[eligible.video.isin(counts[counts.eq(1)].index)].copy()
    id_held = {x for x in eligible.participant_id.unique() if fraction(x, cfg["seed"], "id") < cfg["holdout_fraction"]}
    theme_held = {x for x in eligible.theme.unique() if fraction(x, cfg["seed"], "theme") < cfg["holdout_fraction"]}
    i = eligible.participant_id.isin(id_held)
    t = eligible.theme.isin(theme_held)
    populations = {
        "unseen_ids_seen_videos": (eligible[~i], eligible[i]),
        "unseen_themes_seen_ids": (eligible[~t], eligible[t]),
        "unseen_ids_and_themes": (eligible[~i & ~t], eligible[i & t]),
    }
    if cfg.get("full_data_protocol"):
        trial_hold = np.fromiter(
            (fraction(f"{p}/{d}/{start}/{v}", cfg["seed"], "trial") < cfg["holdout_fraction"]
             for p, d, start, v in eligible[["participant_id", "day", "start_s", "video"]].itertuples(index=False, name=None)),
            dtype=bool, count=len(eligible))
        same_grid = eligible[~i & ~t]
        held_trials = eligible[~i & ~t & trial_hold]
        same_train = same_grid.loc[~same_grid.index.isin(held_trials.index)]
        seen = held_trials[held_trials.participant_id.isin(same_train.participant_id) & held_trials.video.isin(same_train.video)]
        assert set(same_train.index).isdisjoint(seen.index)
        yield "held_trials_seen_ids_seen_videos", same_train, seen, len(frame) - len(eligible)
    for regime, (train, test) in populations.items():
        if regime == "unseen_ids_seen_videos":
            test = test[test.video.isin(train.video)]
        if regime == "unseen_themes_seen_ids":
            test = test[test.participant_id.isin(train.participant_id)]
        if regime != "unseen_themes_seen_ids":
            assert set(train.participant_id).isdisjoint(test.participant_id)
        if regime != "unseen_ids_seen_videos":
            assert set(train.theme).isdisjoint(test.theme) and set(train.video).isdisjoint(test.video)
        yield regime, train, test, len(frame) - len(eligible)


def id_weights(frame):
    count = frame.groupby("participant_id").participant_id.transform("size")
    return count.rdiv(len(frame) / frame.participant_id.nunique()).to_numpy()


def columns(numeric, categorical):
    assert not set(numeric + categorical) & set(RATINGS + ["participant_id", "marker", "end_marker"])
    transformers = []
    if numeric:
        transformers.append(("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                                      StandardScaler()), numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(transformers)


def fit_predict(train, test, target, numeric, categorical, cfg, nonlinear=False):
    estimator = (HistGradientBoostingRegressor(max_iter=75, max_leaf_nodes=9, min_samples_leaf=50,
                                               l2_regularization=5, random_state=cfg["seed"])
                 if nonlinear else Ridge(alpha=cfg["ridge_alpha"]))
    fit = make_pipeline(columns(numeric, categorical), estimator)
    fit.fit(train, train[target], **{f"{fit.steps[-1][0]}__sample_weight": id_weights(train)})
    return fit.predict(test).clip(1, 9)


def gated(train, test):
    out = []
    for frame in [train, test]:
        pieces = []
        for name, cols in MODALITIES.items():
            baseline = train[cols].median().fillna(0)
            centered = frame[cols].sub(baseline).fillna(0)
            pieces.append(centered.mul(frame[f"q_{name}"], axis=0))
        out.append(frame.drop(columns=FEATURES).join(pieces))
    return out


def shuffled(frame, seed):
    out = frame.copy()
    valid = []
    rng = np.random.default_rng(seed)
    for _, rows in frame.groupby("video", sort=True):
        rows = rows.sort_values("participant_id", kind="stable")
        largest = int(rows.participant_id.value_counts().max())
        n = len(rows)
        if 2 * largest > n:
            continue
        advance = int(rng.integers(largest, n - largest + 1))
        source = np.roll(rows.index.to_numpy(), advance)
        assert np.all(frame.loc[source, "participant_id"].to_numpy() != rows.participant_id.to_numpy())
        out.loc[rows.index, FEATURES] = frame.loc[source, FEATURES].to_numpy()
        valid.extend(rows.index.tolist())
    return out.loc[valid]


def interval(values, frame, cfg):
    ids, iv = np.unique(frame.participant_id.to_numpy(), return_inverse=True)
    themes, tv = np.unique(frame.theme.to_numpy(), return_inverse=True)
    denominator = np.zeros((len(ids), len(themes)))
    sums = np.zeros_like(denominator)
    np.add.at(denominator, (iv, tv), 1)
    np.add.at(sums, (iv, tv), values)
    means = sums.sum(axis=1) / denominator.sum(axis=1)
    rng = np.random.default_rng(cfg["seed"])
    boot = rng.choice(means, (cfg["bootstrap_draws"], len(ids))).mean(axis=1)
    crossed = np.empty(0)
    if len(themes) > 1:
        wt = rng.multinomial(len(themes), np.full(len(themes), 1 / len(themes)), size=cfg["bootstrap_draws"])
        wi = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=cfg["bootstrap_draws"])
        n = wt @ denominator.T
        w = wi * (n > 0)
        cell = np.divide(wt @ sums.T, n, out=np.zeros_like(n), where=n > 0)
        available = w.sum(axis=1) > 0
        crossed = (cell * w).sum(axis=1)[available] / w.sum(axis=1)[available]
    ordered = np.sort(means)
    return {
        "gain": float(means.mean()), "id_interval_95": np.quantile(boot, [.025, .975]).tolist(),
        "crossed_id_theme_interval_95": np.quantile(crossed, [.025, .975]).tolist() if crossed.size else None,
        "ids_improved": int((means > 1e-10).sum()), "ids_worsened": int((means < -1e-10).sum()),
        "gain_after_largest_improvement_removed": float(ordered[:-1].mean()) if len(ordered) > 1 else None,
        "gain_after_two_largest_improvements_removed": float(ordered[:-2].mean()) if len(ordered) > 2 else None,
    }


def score(target, prediction, test):
    actual = test[target].to_numpy()
    losses = np.abs(prediction - actual)
    values = []
    for index in test.groupby("participant_id", sort=True).indices.values():
        if len(index) >= 3 and np.std(actual[index]) > 1e-9 and np.std(prediction[index]) > 1e-9:
            values.append(float(np.corrcoef(actual[index], prediction[index])[0, 1]))
    group_weight = id_weights(test)
    return {"mae": float(np.average(losses, weights=group_weight)), "unweighted_trial_mae": float(losses.mean()),
            "mean_within_id_correlation": float(np.mean(values)) if values else None,
            "correlation_ids": len(values)}, losses


def grid_digest(frame):
    keys = frame[["participant_id", "day", "start_s", "video"]].sort_values(
        ["participant_id", "day", "start_s", "video"], kind="stable")
    return sha256(keys.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def session_count(frame):
    return len(frame[["participant_id", "day"]].drop_duplicates())


def predictor_sets(full_data=False):
    quality = CONTEXT_NUMERIC + QUALITY
    sets = {
        "stimulus_context": (CONTEXT_NUMERIC, CONTEXT_CATEGORICAL),
        "eeg_only": (MODALITIES["EEG"], []),
        "peripheral_only": (FEATURES[len(MODALITIES["EEG"]):], []),
        "all_sensors_only": (FEATURES, []),
        "quality_only": (QUALITY, []),
        "context_plus_quality": (quality, CONTEXT_CATEGORICAL),
        "context_plus_sensors": (CONTEXT_NUMERIC + FEATURES, CONTEXT_CATEGORICAL),
        "context_plus_quality_plus_sensors": (quality + FEATURES, CONTEXT_CATEGORICAL),
        "context_plus_quality_plus_EEG": (quality + MODALITIES["EEG"], CONTEXT_CATEGORICAL),
        "context_plus_quality_plus_peripheral": (quality + FEATURES[len(MODALITIES["EEG"]):], CONTEXT_CATEGORICAL),
        "quality_gated_context_plus_quality_plus_sensors": (quality + FEATURES, CONTEXT_CATEGORICAL),
        "nonlinear_context_plus_quality_plus_sensors_fixed": (quality + FEATURES, CONTEXT_CATEGORICAL),
    }
    if full_data:
        sets["context_plus_EEG"] = (CONTEXT_NUMERIC + MODALITIES["EEG"], CONTEXT_CATEGORICAL)
        sets["context_plus_peripheral"] = (CONTEXT_NUMERIC + FEATURES[len(MODALITIES["EEG"]):], CONTEXT_CATEGORICAL)
    for modality, omitted in MODALITIES.items():
        sets[f"no_{modality}"] = (quality + [x for x in FEATURES if x not in omitted], CONTEXT_CATEGORICAL)
    return sets


def evaluate(frame, cfg):
    arms = predictor_sets(cfg.get("full_data_protocol", False))
    all_reports = {}
    for regime, train, test, excluded in eval_populations(frame, cfg):
        report = {
            "train_rows": len(train), "test_rows": len(test), "train_ids": train.participant_id.nunique(),
            "test_ids": test.participant_id.nunique(), "test_themes": test.theme.nunique(),
            "test_videos": test.video.nunique(), "missing_or_ambiguous_theme_rows": excluded,
            "eligible_query_sessions": session_count(test), "evaluated_sessions": 0,
            "train_key_sha256": grid_digest(train), "query_key_sha256": grid_digest(test),
        }
        all_reports[regime] = report
        if (len(train) < 30 or report["test_ids"] < cfg["minimum_eval_ids"] or
                report["test_themes"] < cfg["minimum_eval_themes"]):
            report["status"] = "insufficient_split_coverage"
            continue
        report["status"] = "evaluated"
        report["evaluated_sessions"] = session_count(test)
        fit_gated, test_gated = gated(train, test)
        assert fit_gated.index.equals(train.index) and test_gated.index.equals(test.index)
        assert fit_gated[QUALITY].equals(train[QUALITY]) and test_gated[QUALITY].equals(test[QUALITY])
        base_name, full_name = "context_plus_quality", "context_plus_quality_plus_sensors"
        gated_name = "quality_gated_context_plus_quality_plus_sensors"
        nonlinear_name = "nonlinear_context_plus_quality_plus_sensors_fixed"
        peripheral = "context_plus_quality_plus_peripheral"
        nested = [full_name, gated_name, "context_plus_quality_plus_EEG", peripheral,
                  *[f"no_{modality}" for modality in MODALITIES]]
        if cfg.get("run_nonlinear", True):
            nested.append(nonlinear_name)
        report["predictors"] = {name: {"numeric": arms[name][0], "categorical": arms[name][1]}
                                for name in arms if name != nonlinear_name or nonlinear_name in nested}
        shuffled_train = shuffled(train, cfg["seed"])
        shuffled_test = shuffled(test, cfg["seed"] + 1)
        for target in RATINGS:
            predictions = {
                "constant_train_mean": np.repeat(np.average(train[target], weights=id_weights(train)), len(test)),
                **{arm: fit_predict(train, test, target, num, cat, cfg) for arm, (num, cat) in arms.items()
                   if arm not in (gated_name, nonlinear_name, "no_EEG")},
                gated_name: fit_predict(fit_gated, test_gated, target, *arms[gated_name], cfg),
            }
            assert arms["no_EEG"] == arms[peripheral]
            predictions["no_EEG"] = predictions[peripheral]
            if nonlinear_name in nested:
                predictions[nonlinear_name] = fit_predict(train, test, target, *arms[nonlinear_name], cfg, nonlinear=True)
            metrics = {name: score(target, pred, test) for name, pred in predictions.items()}
            gains = {name: interval(metrics["stimulus_context"][1] - losses, test, cfg)
                     for name, (_, losses) in metrics.items() if name != "stimulus_context"}
            nested_gains = {name: interval(metrics[base_name][1] - metrics[name][1], test, cfg) for name in nested}
            conditional = {name: interval(metrics[name][1] - metrics[full_name][1], test, cfg)
                           for name in (gated_name, *[f"no_{modality}" for modality in MODALITIES])}
            if cfg.get("full_data_protocol"):
                baseline_mae = metrics[base_name][0]["mae"]
                nested_gains[full_name]["crossed_id_video_interval_95"] = interval(
                    metrics[base_name][1] - metrics[full_name][1],
                    test.assign(theme=test.video), cfg)["crossed_id_theme_interval_95"]
                for gain in nested_gains.values():
                    gain["relative_gain_pct"] = 100 * gain["gain"] / baseline_mae if baseline_mae else None
            result = {"metrics": {name: metric for name, (metric, _) in metrics.items()},
                      "paired_gain_vs_context": gains, "paired_incremental_physiology": nested_gains[full_name],
                      "paired_gain_vs_context_plus_quality": nested_gains,
                      "paired_gain_full_vs_ablation_or_gate": conditional}
            if len(shuffled_train) >= 30 and shuffled_test.participant_id.nunique() >= cfg["minimum_eval_ids"]:
                matched_train = train.loc[shuffled_train.index]
                matched_test = test.loc[shuffled_test.index]
                assert matched_train.index.equals(shuffled_train.index) and matched_test.index.equals(shuffled_test.index)
                assert matched_train[QUALITY].equals(shuffled_train[QUALITY])
                assert matched_test[QUALITY].equals(shuffled_test[QUALITY])
                pred = fit_predict(shuffled_train, shuffled_test, target, *arms[full_name], cfg)
                real_pred = fit_predict(matched_train, matched_test, target, *arms[full_name], cfg)
                base_pred = fit_predict(matched_train, matched_test, target, *arms[base_name], cfg)
                real, real_error = score(target, real_pred, matched_test)
                null, null_error = score(target, pred, matched_test)
                base, base_error = score(target, base_pred, matched_test)
                result["video_matched_shuffle"] = {"train_rows": len(matched_train), "rows": len(matched_test),
                    "ids": matched_test.participant_id.nunique(), "query_key_sha256": grid_digest(matched_test),
                    "real": real, "shuffled": null, "context_plus_quality": base,
                    "paired_gain_real_vs_shuffled": interval(null_error - real_error, matched_test, cfg),
                    "paired_gain_real_vs_context_plus_quality": interval(base_error - real_error, matched_test, cfg)}
            else:
                result["video_matched_shuffle"] = {"status": "insufficient_same_video_donors"}
            report[target] = result
    return all_reports


def prior_study(frame, cfg):
    """Same late, held-ID/held-theme grid for two prospective arms and current physiology."""
    train, held = next((tr, te) for name, tr, te, _ in eval_populations(frame, cfg)
                       if name == "unseen_ids_and_themes")
    eligible = frame[frame.video.isin(train.video) & frame.theme.isin(train.theme)]
    m = held.order.gt(10) & held.exposure.eq(1)
    query = held[m].copy()
    report = {"evaluated_sessions": 0, "train_ids": train.participant_id.nunique(),
              "test_ids": query.participant_id.nunique(), "queries": len(query),
              "query_key_sha256":grid_digest(query)}
    if len(train) < 30 or report["test_ids"] < 5 or query.theme.nunique() < 2:
        return {"held_ids_themes":report | {"status":"insufficient_split"}}
    numeric = [c for c in CONTEXT_NUMERIC if c != "duration"]
    for target in RATINGS:
        early = eligible[eligible.participant_id.isin(query.participant_id) & eligible.order.le(5)
                         & eligible.exposure.eq(1)].copy()
        if len(early):
            early["residual"] = early[target] - fit_predict(train,early,target,numeric,CONTEXT_CATEGORICAL,cfg)
        base = fit_predict(train,query,target,numeric,CONTEXT_CATEGORICAL,cfg)
        prior = np.array(base)
        for (pid,day),positions in query.groupby(["participant_id","day"]).indices.items():
            support = early[early.participant_id.eq(pid) & early.day.eq(day)]
            if len(support):
                support = support[support.end_s.le(query.iloc[positions].start_s.min())]
                prior[positions] += support.residual.sum() / (5 + len(support))
        retrospective = fit_predict(train,query,target,numeric+FEATURES,CONTEXT_CATEGORICAL,cfg)
        arms = {"prospective_context":base, "prospective_context_prior":prior.clip(1,9),
                "retrospective_context_current_physiology":retrospective}
        scores = {name:score(target,y,query) for name,y in arms.items()}
        report[target] = {name:{"mae":metric["mae"],"vs_context":interval(
            scores["prospective_context"][1]-error,query,cfg)} for name,(metric,error) in scores.items()}
    return {"held_ids_themes":report | {"evaluated_sessions":session_count(query),"status":"scored"}}
