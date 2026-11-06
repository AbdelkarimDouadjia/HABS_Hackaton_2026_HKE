"""Model-matched offline ten-label acquisition on the unchanged C3 shared queries."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_theme_study as previous
import matched_calibration_policy as policy
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/matched_acquisition'
DATA = previous.DATA
MODEL = policy.model
SETTING = previous.SHARED
KEYS, CORE = previous.KEYS, previous.CORE
PREFIX = 'matched_acquisition_'
REGISTRY = ROOT / 'out/research_holdouts_v5.json'


def hashes():
    paths = ['cohort3_matched_acquisition_study.py', 'test_matched_calibration_policy.py',
        'out/research_holdouts_v5.json', 'out/additional_participant_pool/input_protocol.json',
        'out/cohort3/prior_study/allocations.json',
        'out/cohort3/theme_study/development_predictions.csv',
        'out/cohort3/theme_study/development_config.json',
        'out/cohort3/theme_study/verification.json',
        'out/cohort3/theme_study/independent_verification.json']
    return {**previous.hashes(), **policy.hashes(),
        **{name: DATA.data.sha(ROOT / name) for name in paths}}


LOADED_HASHES = hashes()


def controls():
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    frame = pd.read_csv(previous.OUT / 'development_predictions.csv')
    frame = frame.loc[frame.setting.eq(SETTING), CORE]
    assert len(frame) == 85284 and frame.model.nunique() == 414 and not frame.duplicated(KEYS).any()
    return frame


def load_development():
    frame, verified = DATA.data.load_data()
    registry = json.loads(REGISTRY.read_text())
    assert set(frame.participant_id) == set(registry['cohort3_allowed_development_ids'])
    protected = set(registry['additional_unscored_candidate_ids'])
    for key, values in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            protected.update(values)
    assert set(frame.participant_id).isdisjoint(protected)
    assert len(frame) == 613 and frame.participant_id.nunique() == 18
    return frame, verified


def predict(ordered, raw, prior):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if len(known) != 10 or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite allowed arousal ratings required')
    mean = raw + MODEL.mean_values(prior, ordered)
    return np.clip(mean[10:] + MODEL.conditional_adjustment(prior, ordered, known - mean[:10]), 1, 9)


def evaluate(blind=False, pilot=False):
    frame, verified = load_development()
    manifest = json.loads((DATA.OUT / 'allocations.json').read_text())
    assert verified == manifest['config']['data_verification']
    historical = controls()
    people = sorted(frame.participant_id.unique())
    rows, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = DATA.fold(frame, pid)
        chosen, query, allocation = DATA.allocate(train, valid)
        assert allocation == manifest['folds'][pid]
        residual, inner = MODEL.crossfit_residuals(train, 'theme')
        prior = MODEL.fit_prior(train, residual, .1, True)
        metadata = valid[['intended_emotion', 'video', 'start_s']].copy()
        videos = policy.original.video_keys(metadata.video)
        old_selected = np.concatenate(list(chosen.values()))
        allowed = np.flatnonzero(np.isin(videos, videos[old_selected]))
        assert set(allowed).isdisjoint(query)
        no_labels = valid.copy()
        no_labels.rating_arousal = np.nan
        raw = MODEL.semantic_prediction(train, no_labels, 'theme')
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            np.testing.assert_array_equal(raw, MODEL.semantic_prediction(train, valid, 'theme'))
        selected = {criterion: policy.select(metadata, prior, allowed, query, criterion)
            for criterion in ['mse', 'mae']}
        diagnostics[pid] = {'allocation': allocation, 'allowed_markers': valid.start_marker.iloc[allowed].tolist(),
            'selected_markers': {name: valid.start_marker.iloc[ix].tolist() for name, ix in selected.items()},
            'inner_folds': inner, 'residual_sha256': MODEL.array_sha(residual),
            'prior_sha256': MODEL.array_sha(np.r_[prior['mean'], prior['covariance'].ravel(), prior['profile'], prior['noise']]),
            'raw_prediction_sha256': MODEL.array_sha(raw)}
        # The reference is directly refit in every fold; both use this exact semantic/prior bank.
        all_selected = {**selected, 'reference_coverage': chosen['coverage']}
        for name, indices in all_selected.items():
            assert len(indices) == len(set(videos[indices])) == 10
            assert set(videos[indices]).isdisjoint(videos[query])
            ordered, positions = policy.original.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            values = predict(hidden, raw[positions], prior)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                np.testing.assert_array_equal(values, predict(ordered, raw[positions], prior))
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            prediction = values[[lookup[int(position)] for position in query]]
            if name == 'reference_coverage':
                saved = historical.loc[historical.participant_id.eq(pid) & historical.model.eq('coverage__matched_theme_s0.1_hetero')].set_index('start_marker')
                np.testing.assert_allclose(prediction, saved.loc[valid.start_marker.iloc[query], 'prediction'], rtol=0, atol=1e-10)
                continue
            assert np.isfinite(prediction).all() and np.all((prediction >= 1) & (prediction <= 9))
            for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction):
                rows.append({'participant_id': pid, 'setting': SETTING, 'model': PREFIX + name,
                    'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Matched acquisition', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(rows)
    if not pilot:
        assert len(result) == 412
    return result, diagnostics, verified


def preflight():
    new, diagnostics, verified = evaluate(blind=True, pilot=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'new_heads': 2, 'same_query_keys': True, 'old_coverage_prediction_parity': True,
        'real_raw_and_calibrated_outcome_blinds': True, 'data_verification': verified}, indent=2))
    assert new.model.nunique() == 2 and len(diagnostics) == 1
    print('Matched acquisition real-fold preflight passed', flush=True)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': DATA.environment(),
        'development_ids': 18, 'development_trials': 613, 'queries': 206, 'setting': SETTING,
        'hypothesis': 'Align metadata-only ten-label allocation with the predictor personal residual covariance and category-noise profile, rather than using the legacy category-only homogeneous prior.',
        'policies': ['mse', 'mae'],
        'design': 'Greedy posterior expected variance or Gaussian SD decrease on fixed shared queries, averaged across the 21 training-only temperature-prior grid. Nonadaptive before any held-person rating. SD is a Gaussian MAE proxy, not an exact noise-mixture optimum.',
        'candidate_pool': 'All occurrences of video identities used by any original four allocation policies. Exactly ten distinct videos; no shared-query video may be selected. Old 206 query identities unchanged for every head.',
        'predictor': 'Exact existing nested-semantic theme Ridge20, matched shrink0.1 heterogeneous personal prior and 21-temperature posterior Gaussian-mixture median. Only each policy own10 arousal exposed.',
        'primary': 'Best of two new allocations versus strongest of ALL414 previous heads on identical queries; participant macro MAE. No weaker first10-only baseline substituted.',
        'folds': 'Strict held-ID and all held-video exclusion before outer fitting and every nested nuisance fold. C3 only; v5 protected IDs excluded.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Offline chosen10 setting, favorable pre-task theme availability. Development-selected intervals descriptive; no globally new-human claim, cross-cohort identities unresolved.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic, verified = evaluate()
    predictions = pd.concat([controls(), new], ignore_index=True)
    assert len(predictions) == 85696 and not predictions.duplicated(KEYS).any()
    scores = previous.previous.previous.score(predictions)
    assert len(scores) == 7488
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(data_verification=verified, new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == DATA.environment()
    new, diagnostics, verified = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    predictions = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(merged) == len(predictions) == len(saved) == 85696
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_saved'], rtol=0, atol=1e-10)
    scores = previous.previous.previous.score(predictions)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(merged) == len(scores) == len(old) == 7488
    np.testing.assert_allclose(merged.mae_new, merged.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not name.startswith(PREFIX))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    best = paired.loc[paired.model.str.startswith(PREFIX)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new),
        'cached_control_predictions_hash_verified': len(controls()), 'all_scores_recomputed': len(scores),
        'all_prediction_rows_verified': len(saved), 'every_fold_old_coverage_direct_refit_parity': True,
        'three_real_raw_and_calibration_outcome_blinds': True, 'source_hashes_unchanged': hashes() == config['source_hashes'],
        'closed_or_reserved_ids_used': False}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[args.stage]()
