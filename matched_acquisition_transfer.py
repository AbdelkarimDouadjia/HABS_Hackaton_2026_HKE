"""Transfer the two fixed C3 acquisition criteria to other development cohorts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import calibration_policy_study as old
import cohort3_matched_acquisition_study as source
import cohort4_resting_reference_study as c4_controls
from report_continued_studies import comparisons

ROOT = source.ROOT
BASE = ROOT / 'out/matched_acquisition_transfer'
PREFIX = 'transferred_matched__'
KEYS, CORE = source.KEYS, source.CORE
SETTING = {'cohort2': 'offline10_common', 'cohort4': 'coverage10_common'}


def control_path(pool):
    return old.BASE / pool if pool == 'cohort2' else c4_controls.OUT


def hashes(pool):
    path = control_path(pool)
    paths = ['matched_acquisition_transfer.py', 'out/research_holdouts_v5.json',
        f'out/calibration_policy/{pool}/allocations.json',
        f'out/calibration_policy/{pool}/verification.json']
    paths += [str((path / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'verification.json']]
    dependencies = old.hashes(pool) if pool == 'cohort2' else c4_controls.hashes()
    return {**dependencies, **source.hashes(), **{name: old.sha(ROOT / name) for name in paths}}


def load(pool):
    frame, _ = old.SOURCES[pool].load_data()
    registry = json.loads(source.REGISTRY.read_text())
    number = 2 if pool == 'cohort2' else 4
    assert set(frame.participant_id) == set(registry[f'cohort{number}_allowed_development_ids'])
    protected = set(registry['additional_unscored_candidate_ids'])
    for key, values in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            protected.update(values)
    assert set(frame.participant_id).isdisjoint(protected)
    return frame


def controls(pool):
    path = control_path(pool)
    assert json.loads((path / 'verification.json').read_text())['passed']
    expected_hashes = old.hashes(pool) if pool == 'cohort2' else c4_controls.hashes()
    assert json.loads((path / 'development_config.json').read_text())['source_hashes'] == expected_hashes
    if pool == 'cohort4':
        assert json.loads((path / 'independent_verification.json').read_text())['passed']
    frame = pd.read_csv(path / 'development_predictions.csv')
    if pool == 'cohort2':
        frame['setting'] = SETTING[pool]
    frame = frame.loc[frame.setting.eq(SETTING[pool]), CORE]
    expected_heads, expected_rows = (123, 301473) if pool == 'cohort2' else (403, 338923)
    assert frame.model.nunique() == expected_heads and len(frame) == expected_rows
    assert not frame.duplicated(KEYS).any()
    return frame


def evaluate(pool, blind=False, pilot=False):
    frozen = hashes(pool)
    frame = load(pool)
    manifest = json.loads((old.BASE / pool / 'allocations.json').read_text())
    assert json.loads((old.BASE / pool / 'verification.json').read_text())['passed']
    assert manifest['config']['source_hashes'] == old.hashes(pool)
    people = sorted(frame.participant_id.unique())
    rows, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes(pool) == frozen
        train, valid = old.fold(frame, pid)
        chosen, query, allocation = old.allocate(train, valid)
        assert allocation == manifest['folds'][pid]
        residual, inner = source.MODEL.crossfit_residuals(train, 'theme')
        prior = source.MODEL.fit_prior(train, residual, .1, True)
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        raw = source.MODEL.semantic_prediction(train, hidden, 'theme')
        metadata = valid[['intended_emotion', 'video', 'start_s']]
        video = old.policy.video_keys(valid.video)
        allowed = np.flatnonzero(np.isin(video, video[np.concatenate(list(chosen.values()))]))
        selected = {criterion: source.policy.select(metadata, prior, allowed, query, criterion) for criterion in ['mse', 'mae']}
        diagnostics[pid] = {'allocation': allocation, 'inner_folds': inner,
            'residual_sha256': source.MODEL.array_sha(residual),
            'prior_sha256': source.MODEL.array_sha(np.r_[prior['mean'], prior['covariance'].ravel(), prior['profile'], prior['noise']]),
            'raw_sha256': source.MODEL.array_sha(raw),
            'selected_markers': {name: valid.start_marker.iloc[ix].tolist() for name, ix in {**chosen, **selected}.items()}}
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            np.testing.assert_array_equal(raw, source.MODEL.semantic_prediction(train, valid, 'theme'))
        for name, indices in {**chosen, **selected}.items():
            assert len(indices) == 10 and set(video[indices]).isdisjoint(video[query])
            ordered, positions = old.policy.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            values = source.predict(hidden, raw[positions], prior)
            if check_blind:
                np.testing.assert_array_equal(values, source.predict(ordered, raw[positions], prior))
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            pred = values[[lookup[int(position)] for position in query]]
            for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                rows.append({'participant_id': pid, 'setting': SETTING[pool], 'model': PREFIX + name,
                    'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Matched acquisition transfer', pool, 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), diagnostics


def run(pool, stage):
    out = BASE / pool
    out.mkdir(parents=True, exist_ok=True)
    if stage == 'preflight':
        result, diagnostic = evaluate(pool, blind=True, pilot=True)
        controls(pool)
        assert result.model.nunique() == 5 and len(diagnostic) == 1
        (out / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(pool),
            'query_outcome_blinds': True, 'fixed_five_heads': True}, indent=2))
        return
    if stage == 'development':
        plan = {'source_hashes': hashes(pool), 'environment': old.environment(), 'pool': pool,
            'hypothesis': 'Fixed C3 nested-theme/matched0.1hetero predictor and MSE/MAE acquisition transfer; no hyperparameters selected from this cohort.',
            'controls': 'All previous matched offline heads plus same new predictor under the three original allocations. New selectors limited to old calibration-video union, preserving every old query key.',
            'scope': 'Within-cohort development only; held-ID and every held-video excluded before every nested nuisance fit. Cohorts fitted and reported separately. Only own10 arousal; all other held ratings hidden.',
            'primary': 'New MSE/MAE allocation versus strongest previous OR transferred original-allocation head, not weaker chronological reference alone.',
            'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
            'large_gain_relative': .2, 'fresh_test_opened': False,
            'limits': 'Offline full-session metadata, favorable pre-task inputs. Development-selected intervals descriptive. Cross-cohort human identity overlap unknown.'}
        (out / 'study_plan.json').write_text(json.dumps(plan, indent=2))
        new, diagnostic = evaluate(pool)
        predictions = pd.concat([controls(pool), new], ignore_index=True)
        assert not predictions.duplicated(KEYS).any()
        scores = source.previous.previous.previous.score(predictions)
        predictions.to_csv(out / 'development_predictions.csv', index=False)
        scores.to_csv(out / 'development_cv.csv', index=False)
        scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(out / 'development_summary.csv', index=False)
        (out / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
        plan.update(new_prediction_rows=len(new), all_prediction_rows=len(predictions), score_rows=len(scores))
        (out / 'development_config.json').write_text(json.dumps(plan, indent=2))
        return
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes(pool) and config['environment'] == old.environment()
    new, diagnostic = evaluate(pool, blind=True)
    assert diagnostic == json.loads((out / 'development_diagnostics.json').read_text())
    predictions = pd.concat([controls(pool), new], ignore_index=True)
    saved = pd.read_csv(out / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_actual'], merged[field + '_saved'], rtol=0, atol=1e-10)
    scores = source.previous.previous.previous.score(predictions)
    merged = scores.merge(pd.read_csv(out / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == config['score_rows']
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-10)
    is_control = lambda name: name not in [PREFIX + 'mse', PREFIX + 'mae']
    paired = comparisons(scores, 'setting', is_control)
    paired.to_csv(out / 'paired_comparisons.csv', index=False)
    best = paired.loc[~paired.model.map(is_control)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (out / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'all_predictions_verified': len(saved),
        'all_scores_recomputed': len(scores), 'three_real_raw_and_calibration_outcome_blinds': True,
        'source_hashes_unchanged': config['source_hashes'] == hashes(pool), 'closed_or_reserved_ids_used': False}
    assert check['source_hashes_unchanged']
    (out / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', choices=list(SETTING), required=True)
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.pool, args.stage)
