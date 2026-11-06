"""Align offline ten-label selection with the best development joint prior."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort4_crossed_response_study as previous
import crossed_calibration_policy as policy
from report_continued_studies import comparisons

ROOT = previous.ROOT
OUT = ROOT / 'out/cohort4/joint_acquisition'
SETTING = previous.SHARED
KEYS, CORE = previous.KEYS, previous.CORE
PREFIX = 'joint_acquire__'


def hashes():
    names = ['cohort4_joint_acquisition_study.py', 'test_crossed_calibration_policy.py']
    names += [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'development_diagnostics.json',
         'development_selection.json', 'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **policy.hashes(), **{name: previous.previous.old.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    chosen = json.loads((previous.OUT / 'development_selection.json').read_text())[SETTING]
    assert chosen['model'] == 'crossedstudy__mse__combined__joint_s0.1'
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')
    result = result.loc[result.setting.eq(SETTING), CORE]
    assert len(result) == 385178 and result.model.nunique() == 458 and not result.duplicated(KEYS).any()
    return result


def evaluate(blind=False, pilot=False):
    frame, manifest, _ = previous.load()
    historical = json.loads((previous.OUT / 'development_diagnostics.json').read_text())
    people = sorted(frame.participant_id.unique())
    rows, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = previous.previous.old.fold(frame, pid)
        old_selected, query, allocation = previous.previous.old.allocate(train, valid)
        assert allocation == manifest[pid] == historical[pid]['allocation']
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        bank, diagnostic = previous.fit_bank(train, hidden, pilot=pilot)
        for base in ['assignment', 'combined', 'theme']:
            assert diagnostic[base] == historical[pid][base]
        metadata = valid[['intended_emotion', 'pre_default', 'video']].copy()
        video = policy.original.original.video_keys(metadata.video)
        allowed = np.flatnonzero(np.isin(video, video[np.concatenate(list(old_selected.values()))]))
        allocation_prior = bank['combined']['joint'][.1]
        chosen = {criterion: policy.select(metadata, allocation_prior, allowed, query, criterion)
            for criterion in ['mse', 'mae']}
        diagnostic.update(allocation=allocation, allowed_markers=valid.start_marker.iloc[allowed].tolist(),
            selected_markers={name: valid.start_marker.iloc[index].tolist() for name, index in chosen.items()})
        diagnostics[pid] = diagnostic
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            for base, entry in bank.items():
                np.testing.assert_array_equal(entry['raw'], previous.model.semantic_prediction(train, valid, base))
            for name in chosen:
                np.testing.assert_array_equal(chosen[name], policy.select(valid, allocation_prior, allowed, query, name))
        for strategy, indices in chosen.items():
            assert len(indices) == len(set(video[indices])) == 10
            assert set(video[indices]).isdisjoint(video[query])
            ordered, positions = policy.original.original.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = previous.predictions(hidden, positions, bank)
            if check_blind:
                other = previous.predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            take = [lookup[int(position)] for position in query]
            for head, values in result.items():
                pred = values[take]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                    rows.append({'participant_id': pid, 'setting': SETTING, 'model': PREFIX + strategy + '__' + head,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Joint-prior acquisition', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(rows)
    if not pilot:
        assert len(result) == 16820
    return result, diagnostics


def preflight():
    result, diagnostic = evaluate(blind=True, pilot=True)
    controls()
    assert result.model.nunique() == 20 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all_three_nuisance_and_prior_banks_match_previous': True, 'raw_selector_and_calibration_outcome_blinds': True,
        'same_query_set_and_own_ten_distinct_video_budgets': True, 'new_heads': 20}, indent=2))


def candidate(name):
    return name.startswith(PREFIX) and '__joint_' in name


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': previous.previous.old.environment(),
        'hypothesis': 'The joint intended/default response covariance changes which calibration trials reduce query uncertainty; the previous selector used the older intended-only theme prior.',
        'development_ids': 32, 'development_trials': 1427, 'queries': 841, 'setting': SETTING,
        'selection_provenance': 'Combined semantic mean/jointshrink.1 chosen from the preceding C4 DEVELOPMENT result. This experiment reuses those IDs; all intervals remain development-selected.',
        'design': 'Nonadaptive greedy MSE or Gaussian-SD query-risk proxy using the full joint24D covariance and design, same heterogeneous noise profile and21 training-noise prior weights. Selector sees intended/default/video metadata only, never held ratings.',
        'budget_and_queries': 'Exactly10 distinct calibration videos per policy. Candidates restricted to video identities in original3policy calibration union; same841 query keys, no participant or target-row drop.',
        'prediction': 'Exact preceding frozen fit_bank/predictions. Both new allocations evaluate all10 heads: four joint candidates and six matching intended-only controls. No new predictor/noise/mean parameters.',
        'controls': 'All458 previous offline heads plus12 new intended-only heads under the new allocations; strongest same-query reference across all controls.',
        'scope': 'C4development32 only, no cohorts pooled; outer and each nuisance inner fold exclude allheld-ID/videos, v5closed55/protected16 forbidden. Onlyown10 arousal exposed after selection.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Offline chosen10, not unchanged first10 improvement. GaussianSD is an MAE proxy, not exact mixture optimum. Favorable pre-task inputs, cross-cohort human overlap unknown.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 401998 and not combined.duplicated(KEYS).any()
    scores = previous.score(combined)
    assert len(scores) == 15296
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.previous.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(combined) == len(saved) == 401998
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_saved'], rtol=0, atol=1e-10)
    scores = previous.score(combined)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 15296
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    best = paired.loc[paired.model.map(candidate)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'all_prediction_rows_verified': len(saved),
        'scores_recomputed': len(scores), 'all_nuisance_and_prior_banks_match_previous': True,
        'three_real_raw_selector_and_calibration_outcome_blinds': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == hashes()}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[parser.parse_args().stage]()
