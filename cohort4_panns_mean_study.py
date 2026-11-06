"""Prospective CNN14 readout; final gains require verified nonlinear controls too."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import panns_mean_readout as model
import cohort4_acoustic_mean_study as linear
import cohort4_nonlinear_acoustic_study as nonlinear
from report_continued_studies import comparisons

ROOT = linear.ROOT
INPUT = ROOT / 'out/cohort4/stimulus_panns'
OUT = INPUT / 'readout'
PREFIX = 'panns_mean__'
FULL, SHARED, KEYS, CORE = linear.FULL, linear.SHARED, linear.KEYS, linear.CORE
NEW_ROWS, SCORE_ROWS, ALL_SCORES = 144976, 4992, 59680
sha = linear.sha
NOMINATION_SHA = '96f8088fecfb69f28bcc2968057183859e309efdb5585ebb9e46b14d8c476713'
INPUT_SHA = 'b37fdddd72d83ae9e38df74ce72b25c13e392fea1066353313e2fa226ba40fa5'
FEATURES_SHA = 'cf4a4bc3a30799c7b8f80c7f4d176576b52258e0d7271232058d50552aef4201'


def nomination():
    path = OUT / 'prototype_nomination.json'
    assert sha(path) == NOMINATION_SHA
    note = json.loads(path.read_text())
    assert note['means'] == json.loads(json.dumps(model.MEANS)) and note['styles'] == model.STYLES
    for name, expected in note['source_hashes'].items():
        assert sha(ROOT / name) == expected
    assert note['parent_linear_plan_sha256'] == sha(linear.OUT / 'study_plan.json')
    assert note['nonlinear_control_plan_sha256'] == sha(nonlinear.OUT / 'study_plan.json')
    return note


def hashes():
    nomination()
    input_plan = json.loads((ROOT / 'stimulus_panns_protocol.json').read_text())
    files = ['cohort4_panns_mean_study.py', 'test_panns_study_controls.py', 'panns_mean_readout.py', 'test_panns_mean_readout.py',
        'stimulus_panns_protocol.json', 'out/cohort4/stimulus_panns/features.npz',
        'out/cohort4/stimulus_panns/feature_verification.json',
        'out/cohort4/stimulus_panns/readout/prototype_nomination.json',
        'out/cohort4/stimulus_panns/readout/prototype_unit.log',
        'out/cohort4/stimulus_panns/readout/control_unit_v2.log',
        'out/cohort4/stimulus_audio/nonlinear/study_plan.json']
    files += [str((linear.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json', 'development_config.json', 'development_predictions.csv', 'development_cv.csv',
         'development_diagnostics.json', 'verification.json', 'independent_verification.json']]
    # Bind the still-running control's full predictive source plan prospectively.
    # Its resulting artifacts are bound separately only after both control audits pass.
    control_hashes = nonlinear.hashes()
    assert json.loads((nonlinear.OUT / 'study_plan.json').read_text())['source_hashes'] == control_hashes
    input_hashes = {name: sha(ROOT / name) for name in input_plan['source_hashes']}
    assert input_plan['source_hashes'] == input_hashes
    return {**control_hashes, **input_hashes,
        **{name: sha(ROOT / name) for name in files}}


def load():
    nomination()
    assert sha(ROOT / 'stimulus_panns_protocol.json') == INPUT_SHA
    proof = json.loads((INPUT / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['weights_sources_environment_unchanged']
    assert proof['participant_outcome_columns_read'] == [] and not proof['predictive_performance_computed']
    assert proof['protocol_sha256'] == INPUT_SHA and proof['features_sha256'] == FEATURES_SHA == sha(INPUT / 'features.npz')
    frame, _, manifest, transfer = linear.load()
    with np.load(INPUT / 'features.npz', allow_pickle=False) as saved:
        names, available = saved['video'].astype(str), saved['available'].copy()
        arrays = {'embedding': saved['mean'].copy(), 'tags': saved['tags'].copy(), 'available': available}
    assert arrays['embedding'].shape == (244, 2048) and arrays['tags'].shape == (244, 527)
    assert available.dtype == bool and len(set(names)) == 244
    for view in ['embedding', 'tags']:
        assert np.isfinite(arrays[view][available]).all() and np.isnan(arrays[view][~available]).all()
    assert np.all((arrays['tags'][available] >= 0) & (arrays['tags'][available] <= 1))
    lookup = {name.casefold(): i for i, name in enumerate(names)}
    assert len(lookup) == 244
    frame = frame.copy()
    frame['audio_row'] = [lookup[str(video).casefold()] for video in frame.video]
    frame['audio_available'] = available[frame.audio_row.to_numpy(dtype=int)]
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32 and set(frame.audio_row) == set(range(244))
    return frame, arrays, manifest, transfer


def evaluate(blind=False, pilot=False):
    frame, arrays, manifest, transfer = load()
    historic = json.loads((linear.OUT / 'development_diagnostics.json').read_text())
    people = sorted(frame.participant_id.unique())
    sources = ['cohort4_panns_mean_study.py', 'panns_mean_readout.py', 'acoustic_mean_readout.py']
    guard = {name: sha(ROOT / name) for name in sources}
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert guard == {name: sha(ROOT / name) for name in sources}
        tick = time.monotonic()
        train, valid = linear.policy_data.fold(frame, pid)
        assert model.key_sha(train) == manifest[pid]['training_keys_sha256']
        bank, diagnostic = model.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
            assert diagnostic['models']['semantic'][key] == historic[pid]['models']['semantic'][key]
        check = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check:
            poison = valid.copy(); poison.rating_arousal = 'unread query outcome'
            alternate, _ = model.fit_means(train, poison, arrays)
            for name in model.MEANS:
                np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in manifest[pid]['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        diagnostic.update(allocation=manifest[pid], selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            chosen = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(chosen) == len(set(chosen)) == 10
            assert set(model.video_keys(valid.video.iloc[chosen])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered, positions = linear.policy_data.policy.ordered(valid, chosen)
            hidden = ordered.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
            values = model.predictions(hidden, positions, bank)
            if check:
                alternate = model.predictions(ordered, positions, bank)
                for name in values:
                    np.testing.assert_array_equal(values[name], alternate[name])
            diagnostic['selected_markers'][strategy] = markers
            query_lookup = {int(position): i for i, position in enumerate(positions[10:])}
            for setting, query in [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else []):
                take = [query_lookup[int(position)] for position in query]
                for name, prediction in values.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting,
                            'model': PREFIX + strategy + '__' + name, 'start_marker': trial.start_marker,
                            'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('PANNs mean', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS and not result.duplicated(KEYS).any()
    return result, diagnostics


def preflight():
    unit = (OUT / 'control_unit_v2.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    result, diagnostic = evaluate(blind=True, pilot=True)
    assert len(diagnostic) == 1 and result.model.nunique() == 104
    with (OUT / 'preflight.json').open('x') as file:
        json.dump({'passed': True, 'source_hashes': hashes(), 'all52_heads_each_allocation': True,
            'semantic_raw_residual_and_prior_hashes_match_parent': True,
            'raw_and_calibration_real_query_outcome_blinds': True,
            'predictive_error_statistics_computed': False}, file, indent=2)


def plan():
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    config = {'source_hashes': hashes(), 'environment': linear.policy_data.environment(),
        'prototype_nomination_sha256': NOMINATION_SHA, 'input_protocol_sha256': INPUT_SHA,
        'hypothesis': 'Fixed pretrained AudioSet representations may explain arousal beyond hand-built acoustics and context priors.',
        'development_ids': 32, 'development_rows': 1427, 'unique_clips': 244, 'queries': {FULL: 1106, SHARED: 841},
        'new_prediction_rows': NEW_ROWS, 'new_score_rows': SCORE_ROWS, 'means': model.MEANS, 'styles': model.STYLES,
        'model': nomination()['regression'], 'priors': nomination()['priors'], 'missing': nomination()['missing'],
        'features': 'Global2048embedding/527eventprobabilities only. NOTphase features. ExactfrozenCNN14 from verifiedinput; training-fold COLUMNnormalization, no rowL2. Tags have explicitnames, despite internallegacysecond-view slot.',
        'controls': 'All48928verifiedlinear-parent scores plus ALL5760new nonlinear-control scores, each only after fullrefit+independent verification. Retained by immutable reference, no giantCSVduplication. Finalbaseline strongestALLold/newsemantic controls in SAMEqueryregime.',
        'future_control_binding': {'predictive_plan_sha256': sha(nonlinear.OUT / 'study_plan.json'),
            'new_control_predictions': 167280, 'new_control_scores': 5760,
            'rule': 'No finalperformance comparison/gate until the named prospectivelybound control study passes bothaudits. Its outputdigests go incontrol_binding.json and are checked again independently. Newcandidate predictions/refit canrun whilecontrolstillrunning.'},
        'verification': 'Fullnewpredictionrefit; three real raw/calibrationblinds; independentofficialtargets/ID+everyvideo/nestedkeys/own10budgets/availability/fallbacks/controlsignatures/scores. Laterindependent selection/CIs/gates using ALLverifiedcontrols. CSV rtol0atol1e-12; internalfallbackexact.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C4existing32developmentonly; all55closed/16protected/14reservedeligible sessions excluded. Originalcontinuous1..9A, no rounding/queryA/V/D/postreport/outlier/demographic/identityregressors. Own10eachprocedure, no unionlabels.',
        'limits': nomination()['limits'] + ' Intervalsdevelopment-selected/descriptive. No gainclaim untilfinalcontrolbinding+independentselection pass.'}
    with (OUT / 'study_plan.json').open('x') as file:
        json.dump(config, file, indent=2)
    print('Frozen PANNs predictive plan', sha(OUT / 'study_plan.json'), flush=True)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == linear.policy_data.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Scored predictions are immutable')
    predictions, diagnostics = evaluate()
    assert config['source_hashes'] == hashes()
    scores = linear.score(predictions)
    assert len(scores) == SCORE_ROWS
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == linear.policy_data.environment()
    replay, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = replay.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(replay) == len(saved) == NEW_ROWS
    for column in ['target', 'prediction']:
        np.testing.assert_allclose(merged[column + '_actual'], merged[column + '_saved'], rtol=0, atol=1e-12)
    scores, saved_scores = linear.score(replay), pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == len(saved_scores) == SCORE_ROWS
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    assert config['source_hashes'] == hashes()
    with (OUT / 'verification.json').open('x') as file:
        json.dump({'passed': True, 'all_new_predictions_refit': NEW_ROWS, 'all_new_scores_recomputed': SCORE_ROWS,
            'three_real_outcome_blinds': True, 'all_nested_prior_diagnostics_replayed': True,
            'source_environment_unchanged': True, 'final_control_comparison_pending': True}, file, indent=2)


def independently_verified_predictions():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and json.loads((OUT / 'verification.json').read_text())['passed']
    assert config['environment'] == linear.policy_data.environment()
    artifact_sha = prediction_ledger()
    frame, _, manifest, transfer = load()
    diagnostics = json.loads((OUT / 'development_diagnostics.json').read_text())
    historic = json.loads((linear.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(OUT / 'development_predictions.csv')
    assert len(predictions) == NEW_ROWS and not predictions.duplicated(KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id) and len(diagnostics) == 32
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    targets = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(targets) == len(predictions)
    np.testing.assert_allclose(targets.target, targets.rating_arousal, rtol=0, atol=1e-12)
    vk = model.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = diagnostics[pid], manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid) & ~np.isin(vk(frame.video), vk(person.video))]
        assert model.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id']) & ~np.isin(vk(train.video), vk(held.video))]
            assert len(inner) == item['train_rows'] and inner.participant_id.nunique() == item['train_ids']
            assert model.key_sha(inner) == item['training_keys_sha256']
        assert set(record['models']) == set(model.MEANS)
        sufficient = train.audio_available.sum() >= 30 and train.loc[train.audio_available].participant_id.nunique() >= 3
        for name in model.MEANS:
            expected = len(person) if name == 'semantic' else int(person.audio_available.sum()) if sufficient else 0
            assert record['models'][name]['available_rows'] == expected
        for key in ['raw_sha256', 'residual_sha256', 'reference_sha256', 'joint_covariance_sha256']:
            assert record['models']['semantic'][key] == historic[pid]['models']['semantic'][key]
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        video = vk(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(video[10:], video[:10])]])
        common = set(allocation['query_markers'])
        group = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in group.groupby(['setting', 'model']):
            query = full if setting == FULL else common
            assert setting in [FULL, SHARED] and len(head) == len(query) and set(head.start_marker) == query
            assert name.startswith(PREFIX)
            strategy, mean, style = name[len(PREFIX):].split('__')
            assert mean in model.MEANS and style in model.STYLES
            assert strategy in ['chronological', 'mse'] and (strategy == 'chronological' or setting == SHARED)
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            lookup = ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen, 'video'])).isdisjoint(vk(lookup.loc[list(query), 'video']))
            if mean != 'semantic':
                missing = query & set(person.loc[~person.audio_available, 'start_marker'])
                if record['models'][mean]['available_rows'] == 0:
                    missing = query
                if missing:
                    reference_name = PREFIX + strategy + '__semantic__' + style
                    ref = group.loc[group.setting.eq(setting) & group.model.eq(reference_name)].set_index('start_marker')
                    np.testing.assert_array_equal(head.set_index('start_marker').loc[sorted(missing), 'prediction'], ref.loc[sorted(missing), 'prediction'])
    semantic = predictions.loc[predictions.model.str.contains('__semantic__')].copy()
    semantic['model'] = semantic.model.str.replace(PREFIX, linear.PREFIX, regex=False)
    references = [chunk.loc[chunk.model.str.startswith(linear.PREFIX) & chunk.model.str.contains('__semantic__')]
        for chunk in pd.read_csv(linear.OUT / 'development_predictions.csv', chunksize=100000)]
    reference = pd.concat(references, ignore_index=True)
    match = semantic.merge(reference, on=KEYS, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(match) == len(semantic) == len(reference) == 11152
    for column in ['target', 'prediction']:
        np.testing.assert_allclose(match[column + '_new'], match[column + '_old'], rtol=0, atol=1e-12)
    errors = predictions.assign(error=abs(predictions.target - predictions.prediction))
    scores = errors.groupby(KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(OUT / 'development_cv.csv')
    match = scores.merge(saved, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(match) == len(scores) == len(saved) == SCORE_ROWS
    np.testing.assert_allclose(match.mae_new, match.mae_saved, rtol=0, atol=1e-12)
    assert config['source_hashes'] == hashes() and artifact_sha == prediction_ledger()
    result = {'passed': True, 'official_targets_verified': len(targets), 'scores_independently_recomputed': len(scores),
        'outer_inner_ID_everyvideo_keys_and_own10_budgets_verified': True,
        'all1427trials_and_exact_missing_fallbacks_verified': True, 'semantic_parent_predictions_and_priors_match': True,
        'source_environment_unchanged': True, 'final_control_comparison_pending': True,
        'immutable_prediction_artifacts_sha256': artifact_sha,
        'closed_or_reserved_ids_scored': False}
    with (OUT / 'independent_prediction_verification.json').open('x') as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)


def prediction_ledger():
    return {name: sha(OUT / name) for name in ['study_plan.json', 'development_config.json',
        'development_predictions.csv', 'development_cv.csv', 'development_diagnostics.json', 'verification.json']}


def prediction_proof():
    report = json.loads((OUT / 'independent_prediction_verification.json').read_text())
    assert report['passed'] and report['immutable_prediction_artifacts_sha256'] == prediction_ledger()
    return report


def controls():
    for folder, signature in [(linear.OUT, linear.hashes()), (nonlinear.OUT, nonlinear.hashes())]:
        config = json.loads((folder / 'development_config.json').read_text())
        assert config['source_hashes'] == signature
        for name in ['verification.json', 'independent_verification.json']:
            assert json.loads((folder / name).read_text())['passed']
    nonlinear_plan = json.loads((OUT / 'study_plan.json').read_text())['future_control_binding']
    assert sha(nonlinear.OUT / 'study_plan.json') == nonlinear_plan['predictive_plan_sha256']
    old, extra = pd.read_csv(linear.OUT / 'development_cv.csv'), pd.read_csv(nonlinear.OUT / 'development_cv.csv')
    assert len(old) == 48928 and len(extra) == 5760 and extra.model.str.startswith(nonlinear.PREFIX).all()
    result = pd.concat([old, extra], ignore_index=True)
    assert len(result) == 54688 and not result.duplicated(KEYS[:-1]).any()
    return result


def candidate(name):
    return name.startswith(PREFIX) and '__panns_' in name


def control_ledger():
    return {str((folder / name).relative_to(ROOT)): sha(folder / name)
        for folder in [linear.OUT, nonlinear.OUT] for name in ['study_plan.json', 'development_config.json',
            'development_predictions.csv', 'development_cv.csv', 'development_diagnostics.json',
            'development_selection.json', 'verification.json', 'independent_verification.json']}


def finalize():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and prediction_proof()['passed']
    prior = controls()
    ledger = control_ledger()
    scores = pd.read_csv(OUT / 'development_cv.csv')
    all_scores = pd.concat([prior, scores], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    paired = comparisons(all_scores, 'setting', lambda name: not candidate(name))
    paired = paired.loc[paired.model.str.startswith(PREFIX)]
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    choices = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        choices[setting] = choice
    assert ledger == control_ledger() and config['source_hashes'] == hashes() and prediction_proof()['passed']
    with (OUT / 'control_binding.json').open('x') as file:
        json.dump({'passed': True, 'prospective_nonlinear_plan_sha256': config['future_control_binding']['predictive_plan_sha256'],
            'historic_scores': 54688, 'control_artifact_sha256': ledger}, file, indent=2)
    with (OUT / 'development_selection.json').open('x') as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2), flush=True)


def independently_verified_selection():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert prediction_proof()['passed']
    binding = json.loads((OUT / 'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == control_ledger()
    assert binding['prospective_nonlinear_plan_sha256'] == config['future_control_binding']['predictive_plan_sha256']
    all_scores = pd.concat([controls(), pd.read_csv(OUT / 'development_cv.csv')], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    selected = json.loads((OUT / 'development_selection.json').read_text())
    for setting, group in all_scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        mask = means.index.map(candidate)
        choice = selected[setting]; best, baseline = choice['model'], choice['baseline']
        assert best in means.index[mask] and baseline in means.index[~mask]
        assert means[best] <= means[mask].min() + 1e-12 and means[baseline] <= means[~mask].min() + 1e-12
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        assert len(wide) == 32 and wide.notna().all().all()
        delta = (wide[baseline] - wide[best]).to_numpy()
        indices = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([means[best], means[baseline], delta.mean(), delta.mean() / means[baseline], low, high],
            [choice[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert choice['ids'] == 32 and choice['improved_ids'] == improved
        assert choice['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
        assert choice['large_development_gain'] == bool(delta.mean() / means[baseline] >= .2) and not choice['fresh_test_opened']
    assert config['source_hashes'] == hashes() and binding['control_artifact_sha256'] == control_ledger() and prediction_proof()['passed']
    with (OUT / 'independent_verification.json').open('x') as file:
        json.dump({'passed': True, 'new_predictions_refit_and_independently_verified': NEW_ROWS,
            'new_scores': SCORE_ROWS, 'historic_control_scores': 54688,
            'prospectively_bound_nonlinear_control_fullrefit_and_independent_proofs_verified': True,
            'strongest_ALLcontrols_in_each_SAMEregime_verified': True,
            'selection_CIs_and_unrounded_gates_independently_recomputed': True,
            'source_and_control_artifact_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}, file, indent=2)


def open_control_handle(pid):
    proof = nonlinear.OUT / 'independent_verification.json'
    if proof.exists():
        return None, None
    win = ctypes.WinDLL('kernel32', use_last_error=True)
    win.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]; win.OpenProcess.restype = wintypes.HANDLE
    win.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]; win.WaitForSingleObject.restype = wintypes.DWORD
    win.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = win.OpenProcess(0x00100000, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), 'Inspect original nonlinear tool handle68332 before deciding whether it stopped')
    return win, handle


def wait_controls(win, handle):
    proof = nonlinear.OUT / 'independent_verification.json'
    if proof.exists():
        controls()
        return
    if handle is None:
        raise RuntimeError('The already-verified control proof disappeared')
    deadline = time.monotonic() + 4 * 60 * 60
    while not proof.exists():
        status = win.WaitForSingleObject(handle, 0)
        if status == 0:
            raise RuntimeError('Named control coordinator stopped without its independent proof; inspect its original tool handle')
        if status != 258:
            raise RuntimeError('Unexpected Windows process-wait status')
        if time.monotonic() > deadline:
            raise TimeoutError('Observation deadline; inspect original live control handle without restarting it')
        time.sleep(10)
    controls()


def sequence(pid):
    state = OUT / 'sequence_state.json'
    if state.exists() or (OUT / 'study_plan.json').exists():
        raise FileExistsError('Do not start duplicate work or overwrite a plan')
    def note(stage, **extra):
        value = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
        state.write_text(json.dumps(value, indent=2)); print(json.dumps(value), flush=True)
    win, handle = open_control_handle(pid)
    try:
        sequence_stages(pid, note, win, handle)
    finally:
        if handle is not None:
            win.CloseHandle(handle)


def sequence_stages(pid, note, win, handle):
    for label, stage in [('preflight', 'preflight'), ('freeze', 'plan'), ('development', 'development'),
            ('audit', 'audit'), ('independent_predictions', 'verify_predictions'),
            ('waiting_for_control_proofs', None), ('finalize', 'finalize'), ('independent_selection', 'verify_selection')]:
        note(label, control_coordinator_pid=pid)
        try:
            if stage is None:
                wait_controls(win, handle)
            else:
                with (OUT / (label + '.log')).open('x', encoding='utf-8') as log:
                    result = subprocess.run([sys.executable, __file__, '--stage', stage], cwd=ROOT,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{label} failed; preserve the stage log and frozen sources')
        except Exception:
            note('failed', failed_stage=label)
            raise
    assert json.loads((OUT / 'independent_verification.json').read_text())['passed']
    note('completed_all_stages')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit', 'verify_predictions', 'finalize', 'verify_selection', 'sequence'], required=True)
    parser.add_argument('--control-coordinator-pid', type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == 'sequence':
            if args.control_coordinator_pid is None:
                parser.error('A specific live control coordinator PID is required')
            sequence(args.control_coordinator_pid)
        else:
            {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit,
                'verify_predictions': independently_verified_predictions, 'finalize': finalize,
                'verify_selection': independently_verified_selection}[args.stage]()
