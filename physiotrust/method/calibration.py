# Generated from research/h100/calibration.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""Matched chronological calibration, with independent complete-case and available-case endpoints."""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from .schema import QUALITY, RATINGS
from .ratings import CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, columns, fraction, grid_digest, id_weights, interval, session_count

TARGETS = {
    "EEG": ["clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative", "clean_2_2_change"],
    "ECG": ["heart_rate_change", "rr_mad"],
    "EDA": ["eda_rise", "eda_late_change"],
    "Respiration": ["resp_log_amplitude", "resp_late_amp_ratio"],
}
OUTCOMES = sum(TARGETS.values(), [])
CHANGES = {"EEG": [TARGETS["EEG"][-1]], "ECG": [TARGETS["ECG"][0]], "EDA": TARGETS["EDA"],
           "Respiration": TARGETS["Respiration"][1:]}
LEVELS = {"EEG": TARGETS["EEG"][:3], "ECG": TARGETS["ECG"][1:], "Respiration": TARGETS["Respiration"][:1]}
TARGET_QUALITY = [f"q_{m}" for m in TARGETS]
COORDINATE_QUALITY = np.repeat(TARGET_QUALITY, [len(v) for v in TARGETS.values()])


def common(train, held, cfg, variant, missingness):
    if variant == "pre_video":
        numeric = [name for name in CONTEXT_NUMERIC if name != "duration"]
        categoric = CONTEXT_CATEGORICAL
    elif variant == "quality_only":
        numeric, categoric = QUALITY, []
    else:
        # Reported ratings are intentionally covariates only in this separate task.
        numeric, categoric = CONTEXT_NUMERIC + ["reported_arousal", "reported_valence"], CONTEXT_CATEGORICAL
        if variant == "observed_context_and_quality":
            numeric = numeric + TARGET_QUALITY
    rename = dict(zip(RATINGS, ["reported_arousal", "reported_valence"]))

    def fit(source, outcome):
        scale = outcome.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.)
        model = make_pipeline(columns(numeric, categoric), Ridge(alpha=cfg["ridge_alpha"]))
        model.fit(source.rename(columns=rename), outcome / scale, ridge__sample_weight=id_weights(source))
        return model.predict(held.rename(columns=rename)), scale

    if not missingness:
        predictions, scale = fit(train, train[OUTCOMES].to_numpy())
        return predictions, scale, dict.fromkeys(OUTCOMES, len(train))
    predictions = np.full((len(held), len(OUTCOMES)), np.nan)
    scales, counts = np.ones(len(OUTCOMES)), {}
    for i, feature in enumerate(OUTCOMES):
        observed = train.loc[train[feature].notna()]
        counts[feature] = len(observed)
        if len(observed) >= 30 and observed.participant_id.nunique() >= 2:
            predictions[:, i], scales[i] = fit(observed, observed[feature].to_numpy())
    return predictions, scales, counts


def support_and_queries(data, budget, support_ok=None, query_theme=None, valid_clips=None):
    """Freeze slots and query boundary before filtering measurement or held-stimulus eligibility."""
    def assign(day):
        if query_theme is None:
            positions = day.drop_duplicates("video").head(budget).copy()
        else:
            # In the held-stimulus experiment, repeats also occupy their original slots.
            positions = day.head(budget).copy()
        positions["support_eligible"] = ~positions.video.duplicated()
        if support_ok is not None:
            positions["support_eligible"] &= support_ok.loc[positions.index]
        return positions

    sessions = {}
    for pid, block in data.groupby("participant_id", sort=True):
        recent = block[block.day.eq(2)].sort_values(["start_s", "end_s"], kind="stable")
        if recent.empty:
            continue
        # A recorded code reused in another cohort is insufficient evidence for a day-to-day link.
        cohort = recent.cohort.iloc[0]
        assert recent.cohort.eq(cohort).all()
        older = block[block.day.eq(1) & block.cohort.eq(cohort)].sort_values(["start_s", "end_s"], kind="stable")
        source, prior = assign(recent), assign(older)
        if len(source) != budget:
            continue
        queries = recent[(recent.start_s >= source.end_s.max()) & ~recent.video.isin(source.video)]
        if query_theme is not None:
            queries = queries[queries.theme.isin(query_theme) & queries.video.isin(valid_clips)]
        if queries.empty:
            continue
        assert set(queries.index).isdisjoint(source.index) and set(queries.index).isdisjoint(prior.index)
        assert not set(queries.video) & set(source.video)
        assert source.end_s.max() <= queries.start_s.min()
        sessions[pid] = (source, prior, queries)
    return sessions


def correction(rows, residuals, missingness):
    support = rows[rows.support_eligible]
    values = residuals.loc[support.index].to_numpy()
    available = np.isfinite(values)
    if not missingness:
        available = np.broadcast_to(available.all(axis=1, keepdims=True), available.shape)
    counts = available.sum(axis=0)
    if not counts.any():
        return np.zeros(len(OUTCOMES)), np.zeros(len(OUTCOMES)), counts
    summed = np.where(available, values, 0).sum(axis=0)
    # n/(n+5) times the mean is sum/(n+5), including exact zero support.
    quality_values = support.loc[:, COORDINATE_QUALITY].to_numpy()
    quality = np.array([np.median(quality_values[available[:, i], i]) if n else 0 for i, n in enumerate(counts)])
    return summed / (counts + 5.), quality, counts


def paired_predictions(data, train, cfg, variant, query_theme=None, valid_clips=None, missingness=False):
    max_budget = max(cfg["budgets"])
    endpoint_name = "coordinate_available_case" if missingness else "strict_complete_case"
    assert set(train.index).isdisjoint(data.index)
    assert set(train.participant_id).isdisjoint(data.participant_id)
    if not missingness:
        train = train.dropna(subset=OUTCOMES)
    support_ok = None
    if query_theme is not None:
        support_ok = data.video.isin(valid_clips) & data.theme.ne("") & ~data.theme.isin(query_theme)
        assert not set(train.theme) & set(query_theme)
    sessions = support_and_queries(data, max_budget, support_ok, query_theme, valid_clips)
    unavailable = {"status": "insufficient_matched_day2_coverage", "endpoint": endpoint_name, "recorded_ids": 0,
                   "train_rows": len(train), "evaluated_sessions": 0}
    if len(sessions) < cfg["minimum_eval_ids"] or len(train) < 30:
        return unavailable | {"eligible_slot_sessions": len(sessions)}
    pred, scale, train_counts = common(train, data, cfg, variant, missingness)
    common_values = pd.DataFrame(pred, index=data.index, columns=OUTCOMES)
    outcome = data[OUTCOMES] / scale
    residuals = outcome - common_values
    frozen = np.concatenate([np.repeat(cfg["modality_weights"][name], len(cols)) for name, cols in TARGETS.items()])
    for pid, (recent, old, queries) in list(sessions.items()):
        present = residuals.loc[queries.index].notna()
        queries = queries.loc[(present.any(axis=1) if missingness else present.all(axis=1))]
        if queries.empty:
            del sessions[pid]
        else:
            sessions[pid] = (recent, old, queries)
            if query_theme is not None:
                assert set(queries.video).isdisjoint(train.video)
                eligible_support = pd.concat([recent, old]).query("support_eligible")
                assert set(eligible_support.video).isdisjoint(queries.video)
                assert not set(eligible_support.theme) & set(query_theme)
    if len(sessions) < cfg["minimum_eval_ids"]:
        return unavailable | {"recorded_ids": len(sessions)}
    q = pd.concat([value[2] for value in sessions.values()]).sort_index()
    baseline = common_values.loc[q.index]
    targets = outcome.loc[q.index]
    baseline_error = (targets - baseline).abs()
    previous_indices = []
    for _, prior, queries in sessions.values():
        if len(prior) == max_budget:
            previous_indices.extend(queries.index[~queries.video.isin(prior.video)])
    matched_crossday = q.loc[q.index.intersection(previous_indices)]
    crossday_ids = set(matched_crossday.participant_id)
    groups = {"overall": TARGETS, "levels": LEVELS, "changes": CHANGES}
    keys = q[["participant_id", "video", "theme"]].drop_duplicates(["participant_id", "video"])

    def aggregate(table, trials):
        grouped = table.assign(participant_id=trials.participant_id, video=trials.video)
        sums = grouped.groupby(["participant_id", "video"], sort=True).mean().reset_index()
        return sums.merge(keys, on=["participant_id", "video"], validate="one_to_one")

    def summarize(trials, errors, by_modality=False):
        number = trials.participant_id.nunique()
        coverage = {"recorded_ids": number, "rows": len(trials), "query_key_sha256": grid_digest(trials),
                    "partially_observed_rows": int(baseline_error.loc[trials.index].isna().any(axis=1).sum()),
                    "evaluated_sessions": 0}
        if number < cfg["minimum_eval_ids"]:
            return coverage | {"status": "insufficient_grid_coverage"}
        reports = {}
        base = baseline_error.loc[trials.index]
        endpoints = groups | ({f"modality_{name}": {name: cols} for name, cols in TARGETS.items()}
                              if by_modality else {})
        for endpoint, modalities in endpoints.items():
            positions = list(modalities.values())

            def reduced(arr):
                return pd.concat([arr[cols].mean(axis=1) for cols in positions], axis=1).mean(axis=1)

            base_scores = reduced(base)
            eligible = trials.loc[base_scores.notna()]
            endpoint_coverage = {"rows": len(eligible), "recorded_ids": eligible.participant_id.nunique(),
                                 "evaluated_sessions": 0, "query_key_sha256": grid_digest(eligible)}
            if endpoint_coverage["recorded_ids"] < cfg["minimum_eval_ids"]:
                reports[endpoint] = {"coverage": endpoint_coverage | {"status": "insufficient_grid_coverage"}}
                continue
            paired = {}
            for name, values in errors.items():
                scored = values.loc[trials.index]
                assert scored.index.equals(trials.index) and scored.notna().equals(base.notna())
                arm_scores = reduced(scored)
                gains = aggregate(pd.DataFrame({"gain": base_scores - arm_scores, "error": arm_scores}).loc[eligible.index], eligible)
                detail = {"normalized_mae": float(gains.groupby("participant_id").error.mean().mean()),
                          "vs_common": interval(gains.gain.to_numpy(), gains, cfg) if name != "common" else None}
                if cfg.get("full_data_protocol") and detail["vs_common"] is not None:
                    base_mae = paired["common"]["normalized_mae"]
                    detail["vs_common"]["relative_gain_pct"] = 100 * detail["vs_common"]["gain"] / base_mae if base_mae else None
                    if endpoint == "overall" and by_modality and name == "full":
                        detail["vs_common"]["crossed_id_video_interval_95"] = interval(
                            gains.gain.to_numpy(), gains.assign(theme=gains.video), cfg)["crossed_id_theme_interval_95"]
                if name not in ("common", "full"):
                    full_values = reduced(errors["full"].loc[trials.index])
                    pair = aggregate(pd.DataFrame({"gain": full_values - arm_scores}).loc[eligible.index], eligible)
                    detail["vs_full"] = interval(pair.gain.to_numpy(), pair, cfg)
                    if cfg.get("full_data_protocol"):
                        full_mae = paired["full"]["normalized_mae"]
                        detail["vs_full"]["relative_gain_pct"] = 100 * detail["vs_full"]["gain"] / full_mae if full_mae else None
                        if endpoint == "overall" and by_modality and name == "frozen_weights":
                            detail["vs_full"]["crossed_id_video_interval_95"] = interval(
                                pair.gain.to_numpy(), pair.assign(theme=pair.video), cfg)["crossed_id_theme_interval_95"]
                paired[name] = detail
            reports[endpoint] = paired | {"coverage": endpoint_coverage | {"evaluated_sessions": session_count(eligible)}}
        return coverage | {"evaluated_sessions": reports["overall"]["coverage"]["evaluated_sessions"], "outcomes": reports}

    schedule = {}
    main_arms = ("full", "frozen_weights", "reliability_weighted", "wrong_id")
    cross_arms = ("full", "frozen_weights", "day1_same_budget", "session_aware_same_budget")
    for k in cfg["budgets"]:
        shifts = {name: pd.DataFrame(0., index=q.index, columns=OUTCOMES) for name in set(main_arms + cross_arms)}
        counts = Counter()
        by_coordinate = {name: np.zeros(len(OUTCOMES), dtype=int) for name in ("recent", "day1", "mixed")}
        zero_coordinate = np.zeros(len(OUTCOMES), dtype=int)
        donor_metadata = {}
        matched_donor_indices = []
        if k:
            for pid, (rows, _, _) in sessions.items():
                chosen = rows.head(k)
                usable = chosen.loc[chosen.support_eligible]
                if not usable.empty:
                    donor_metadata[pid] = (rows.cohort.iloc[0], float(usable[TARGET_QUALITY].mean().mean()))
        for pid, (recent, old, queries) in sessions.items():
            update, quality, n = correction(recent.head(k), residuals, missingness)
            past, _, n_old = correction(old.head(k), residuals, missingness)
            donor_update = np.zeros(len(OUTCOMES))
            if pid in donor_metadata:
                cohort, recipient_quality = donor_metadata[pid]
                candidates = ((other, abs(other_quality - recipient_quality))
                              for other, (group, other_quality) in donor_metadata.items() if group == cohort and other != pid)
                selected = min(candidates, key=lambda x: (x[1], fraction(x[0], cfg["seed"], pid)), default=None)
                if selected is not None:
                    donor = sessions[selected[0]][0].head(k)
                    donor = donor[~donor.video.isin(queries.video)]
                    donor_update, _, n_donor = correction(donor, residuals, missingness)
                    counts["effective_wrong_id_profiles"] += int(n_donor.any())
                    if n.any() and np.array_equal(n, n_donor):
                        matched_donor_indices.extend(queries.index)
            k_recent = (k + 1) // 2
            combined = pd.concat([recent.head(k_recent), old.head(k - k_recent)])
            mixed, _, n_mixed = correction(combined, residuals, missingness)
            by_coordinate["recent"] += n
            zero_coordinate += n == 0
            counts["recent_profiles_with_observed_support"] += int(n.any())
            counts["recent_assigned_slots"] += k
            counts["recent_eligible_slots"] += int(recent.head(k).support_eligible.sum())
            if pid in crossday_ids:
                by_coordinate["day1"] += n_old
                by_coordinate["mixed"] += n_mixed
            for arm, shift in [("full", update), ("frozen_weights", update * frozen),
                               ("reliability_weighted", update * frozen * quality), ("wrong_id", donor_update * frozen),
                               ("day1_same_budget", past), ("session_aware_same_budget", mixed * frozen)]:
                shifts[arm].loc[queries.index] = shift
        errors = {"common": baseline_error, **{arm: (targets - baseline - shift).abs() for arm, shift in shifts.items()}}
        main = {arm: errors[arm] for arm in ("common", *main_arms)}
        cross = {arm: errors[arm] for arm in ("common", *cross_arms)}
        budget_report = {"support": dict(counts) | {
            "observations_by_coordinate": {name: dict(zip(OUTCOMES, values)) for name, values in by_coordinate.items()},
            "recent_zero_support_profiles_by_coordinate": dict(zip(OUTCOMES, zero_coordinate))},
            "main": summarize(q, main, cfg.get("full_data_protocol") and k in (max_budget, 5)), "matched_day1_and_day2": summarize(matched_crossday, cross)}

        # Compare the same frozen correction on the recipient and donor, with equal effective support.
        donor_grid = q.loc[q.index.intersection(matched_donor_indices)]
        donor_ids = donor_grid.participant_id.nunique()
        donor_report = {"recorded_ids": donor_ids, "rows": len(donor_grid), "evaluated_sessions": 0,
                        "query_key_sha256": grid_digest(donor_grid), "status": "insufficient_support_matched_donors"}
        if donor_ids >= cfg["minimum_eval_ids"]:
            own = main["frozen_weights"].loc[donor_grid.index]
            wrong = main["wrong_id"].loc[donor_grid.index]
            assert own.notna().equals(wrong.notna())
            modality_gains = [(wrong[cols] - own[cols]).mean(axis=1) for cols in TARGETS.values()]
            per_trial = pd.concat(modality_gains, axis=1).mean(axis=1)
            gain = aggregate(pd.DataFrame({"gain": per_trial}), donor_grid)
            donor_report |= {"evaluated_sessions": session_count(donor_grid), "status": "evaluated",
                             "paired_gain_frozen_vs_wrong_id": interval(gain.gain.to_numpy(), gain, cfg)}
        budget_report["matched_wrong_id_control"] = donor_report
        if missingness:
            partial_only = q.loc[baseline_error.isna().any(axis=1)]
            budget_report["partially_observed_queries_only"] = summarize(partial_only, main)
        schedule[str(k)] = budget_report
    first = schedule[str(cfg["budgets"][0])]
    for item in schedule.values():
        for name in first.keys() - {"support", "matched_wrong_id_control"}:
            assert item[name]["query_key_sha256"] == first[name]["query_key_sha256"]
    return {"status": "evaluated", "endpoint": endpoint_name, "train_rows": len(train),
            "train_ids": train.participant_id.nunique(), "train_key_sha256": grid_digest(train),
            "train_rows_by_coordinate": train_counts, "evaluated_sessions": session_count(q),
            "predicted_days": [2], "budgets": schedule}


def evaluate(frame, cfg, pre_video=False):
    h = {pid for pid in frame.participant_id.unique() if fraction(pid, cfg["seed"], "id") < cfg["holdout_fraction"]}
    train, held = frame[~frame.participant_id.isin(h)], frame[frame.participant_id.isin(h)]
    if pre_video:
        return {"pre_video": paired_predictions(held, train, cfg, "pre_video")}
    variant = "observed_context_and_quality"
    if cfg.get("calibration_mode") == "conditional":
        return {variant: paired_predictions(held, train, cfg, variant)}
    names = ["observed_context_no_quality", "quality_only"]
    if cfg.get("calibration_mode") != "calibration_sensitivities":
        names.insert(0, variant)
    out = {name: paired_predictions(held, train, cfg, name) for name in names}
    valid = frame[frame.theme.ne("")]
    themes = valid.groupby("video").theme.nunique()
    clips = set(themes[themes.eq(1)].index)
    valid = valid[valid.video.isin(clips)]
    novel = {theme for theme in valid.theme.unique() if fraction(theme, cfg["seed"], "theme") < cfg["holdout_fraction"]}
    true_train = valid[~valid.participant_id.isin(h) & ~valid.theme.isin(novel)]
    # Keep the held timeline unfiltered so ineligible clips still consume their original positions.
    out["held_id_and_theme_sensitivity"] = paired_predictions(
        held, true_train, cfg, "observed_context_and_quality", novel, clips)
    out["missingness_aware"] = paired_predictions(held, train, cfg, "observed_context_and_quality", missingness=True)
    return out
