"""Fixed affect directions on the original C4 development IDs and query sets."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import affect_mean_readout as model
import cohort4_personal_audio_study as parent
import verify_stimulus_affect as inputs
from report_continued_studies import comparisons

ROOT = parent.ROOT
INPUT = ROOT / 'out/cohort4/stimulus_affect'
OUT = INPUT / 'readout'
SEM_PARENT = parent.parent
linear = parent.linear
PREFIX = 'affect_mean__'
FULL, SHARED, KEYS, CORE = parent.FULL, parent.SHARED, parent.KEYS, parent.CORE
NEW_ROWS, SCORE_ROWS, ALL_SCORES = 144976, 4992, 71392
sha = parent.sha
NOMINATION_SHA = '026795541dcbf47075b01a5c6004fe388b502fbc4e848b7fff9efefaa6ad714c'


def nomination():
    path = OUT / 'prototype_nomination.json'
    assert sha(path) == NOMINATION_SHA
    note = json.loads(path.read_text())
    assert note['means'] == json.loads(json.dumps(model.MEANS)) and note['styles'] == model.STYLES
    for name, expected in note['source_hashes'].items():
        assert sha(ROOT / name) == expected
    for key, name in [('parent_predictive_plan_sha256','study_plan.json'),
            ('parent_independent_proof_sha256','independent_verification.json'),
            ('parent_prediction_proof_sha256','independent_prediction_verification.json'),
            ('parent_control_binding_sha256','control_binding.json')]:
        assert note[key] == sha(parent.OUT / name)
    return note


def hashes():
    nomination()
    inherited = parent.hashes()
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == inherited
    assert json.loads(inputs.PROTOCOL.read_text())['source_hashes'] == inputs.hashes()
    files = ['cohort4_affect_mean_study.py','create_affect_study_sources.py','test_affect_study_controls.py',
        'affect_mean_readout.py','test_affect_mean_readout.py','nominate_affect_readout.py',
        'stimulus_affect_protocol.json','out/cohort4/stimulus_affect/features.npz',
        'out/cohort4/stimulus_affect/extraction.json','out/cohort4/stimulus_affect/feature_verification.json',
        'out/cohort4/stimulus_affect/readout/unit.log',
        'out/cohort4/stimulus_affect/readout/control_unit.log',
        'out/cohort4/stimulus_affect/readout/prototype_nomination.json',
        'out/cohort4/stimulus_affect/readout/source_reuse.json']
    files += [str((parent.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
         'development_diagnostics.json','development_selection.json','calibration_control_selection.json',
         'verification.json','independent_prediction_verification.json','control_binding.json','independent_verification.json']]
    return {**inherited, **inputs.hashes(), **{name:sha(ROOT/name) for name in files}}


def load():
    note = nomination()
    assert sha(inputs.PROTOCOL) == note['input_protocol_sha256']
    proof = json.loads((INPUT / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['protocol_sha256'] == note['input_protocol_sha256']
    assert proof['participant_outcome_columns_read'] == [] and not proof['predictive_performance_computed']
    assert proof['features_sha256'] == note['features_sha256'] == sha(INPUT / 'features.npz')
    frame, _, manifest, transfer = parent.load()
    with np.load(INPUT / 'features.npz', allow_pickle=False) as saved:
        names = saved['video'].astype(str)
        arrays = {name:saved[name].copy() for name in ['mean','sequence','available']}
    assert arrays['mean'].shape == (244,18) and arrays['sequence'].shape == (244,45)
    assert arrays['available'].dtype == bool and len(set(names)) == 244
    for view in ['mean','sequence']:
        assert np.isfinite(arrays[view][arrays['available']]).all()
        assert np.isnan(arrays[view][~arrays['available']]).all()
    lookup = {name.casefold():i for i,name in enumerate(names)}
    assert len(lookup) == 244
    frame = frame.copy()
    # Keep the established row-slot name; it indexes only the explicitly bound affect arrays here.
    frame['audio_row'] = [lookup[str(video).casefold()] for video in frame.video]
    frame['audio_available'] = arrays['available'][frame.audio_row.to_numpy(dtype=int)]
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32 and set(frame.audio_row) == set(range(244))
    return frame, arrays, manifest, transfer


def candidate(name):
    return name.startswith(PREFIX) and '__affect_' in name


def plan():
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    note = nomination()
    config = {'source_hashes': hashes(), 'environment': linear.policy_data.environment(),
        'prototype_nomination_sha256': NOMINATION_SHA, 'input_protocol_sha256': note['input_protocol_sha256'],
        'hypothesis': note['hypothesis'], 'development_ids':32, 'development_rows':1427,
        'unique_clips':244, 'queries':{FULL:1106,SHARED:841},
        'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,
        'means':model.MEANS,'styles':model.STYLES,'normalization':note['normalization'],
        'model':note['model'],'priors':note['personal'],'missing':note['missing'],'controls':note['controls'],
        'required_parent_control':{'predictive_plan_sha256':sha(parent.OUT/'study_plan.json'),
            'control_scores':66400,'rule':'All parents fully verified and source/prediction/control/proof digests bound before evaluation.'},
        'verification':'Full refit, three real raw/calibration query blinds; independent official targets, outer/inner ID/every-video exclusions, own10budgets, exactfallbacks, parentSEMpriors/predictions, scores/strongestbaseline/pairedCI/unroundedgates. ExternalCSV absolute tolerance1e-12; internalfallbackexact.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,
        'scope':'Existing C4development32only;55closed/16protected/14reserved untouched. Originalcontinuous1..9A. NoqueryA/V/D/postreport/flag/demographic/identity/video-valuedpredictors.',
        'limits':note['limits']}
    assert len(controls()) == 66400
    with (OUT/'study_plan.json').open('x') as stream:
        json.dump(config,stream,indent=2)
    print('Frozen affect predictive plan',sha(OUT/'study_plan.json'),flush=True)

def controls():
    config = json.loads((parent.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == parent.hashes()
    assert parent.prediction_proof()['passed']
    assert json.loads((parent.OUT / 'independent_verification.json').read_text())['passed']
    binding = json.loads((parent.OUT / 'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == parent.control_ledger()
    earlier = parent.controls()
    latest = pd.read_csv(parent.OUT / 'development_cv.csv')
    assert len(earlier) == 64672 and len(latest) == 1728
    result = pd.concat([earlier, latest], ignore_index=True)
    assert len(result) == 66400 and not result.duplicated(KEYS[:-1]).any()
    return result


def control_ledger():
    files = ['study_plan.json', 'development_config.json', 'development_predictions.csv',
        'development_cv.csv', 'development_diagnostics.json', 'development_selection.json',
        'verification.json', 'independent_prediction_verification.json', 'control_binding.json',
        'independent_verification.json']
    return {**parent.control_ledger(),
        **{str((parent.OUT / name).relative_to(ROOT)): sha(parent.OUT / name) for name in files}}


def preflight():
    unit = (OUT / 'control_unit.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    result, diagnostic = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostic) == 1 and result.model.nunique() == 104
    with (OUT / 'preflight.json').open('x') as file:
        json.dump({'passed': True, 'source_hashes': hashes(), 'all52_heads_each_allocation': True,
            'semantic_raw_residual_and_prior_hashes_match_parent': True,
            'raw_and_calibration_real_query_outcome_blinds': True,
            'predictive_error_statistics_computed': False}, file, indent=2)


def evaluate(blind=False, pilot=False):
    frame, arrays, manifest, transfer = load()
    historic = json.loads((SEM_PARENT.OUT / 'development_diagnostics.json').read_text())
    people = sorted(frame.participant_id.unique())
    sources = ['cohort4_affect_mean_study.py', 'affect_mean_readout.py', 'acoustic_mean_readout.py']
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
        print('Affect mean', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS and not result.duplicated(KEYS).any()
    return result, diagnostics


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
    historic = json.loads((SEM_PARENT.OUT / 'development_diagnostics.json').read_text())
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
    semantic['model'] = semantic.model.str.replace(PREFIX, SEM_PARENT.PREFIX, regex=False)
    references = [chunk.loc[chunk.model.str.startswith(SEM_PARENT.PREFIX) & chunk.model.str.contains('__semantic__')]
        for chunk in pd.read_csv(SEM_PARENT.OUT / 'development_predictions.csv', chunksize=100000)]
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
        json.dump({'passed': True, 'parent_predictive_plan_sha256': config['required_parent_control']['predictive_plan_sha256'],
            'historic_scores': 66400, 'control_artifact_sha256': ledger}, file, indent=2)
    with (OUT / 'development_selection.json').open('x') as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2), flush=True)


def independently_verified_selection():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert prediction_proof()['passed']
    binding = json.loads((OUT / 'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == control_ledger()
    assert binding['parent_predictive_plan_sha256'] == config['required_parent_control']['predictive_plan_sha256']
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
            'new_scores': SCORE_ROWS, 'historic_control_scores': 66400,
            'parent_and_all_earlier_control_proofs_verified': True,
            'strongest_ALLcontrols_in_each_SAMEregime_verified': True,
            'selection_CIs_and_unrounded_gates_independently_recomputed': True,
            'source_and_control_artifact_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}, file, indent=2)


def sequence():
    state = OUT / 'sequence_state.json'
    if state.exists() or (OUT / 'study_plan.json').exists():
        raise FileExistsError('Do not start duplicate work or overwrite a frozen plan')
    def note(stage, **extra):
        value = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
        state.write_text(json.dumps(value, indent=2)); print(json.dumps(value), flush=True)
    for label, stage in [('preflight', 'preflight'), ('freeze', 'plan'), ('development', 'development'),
            ('audit', 'audit'), ('independent_predictions', 'verify_predictions'),
            ('finalize', 'finalize'), ('independent_selection', 'verify_selection')]:
        note(label)
        try:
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
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit', 'verify_predictions',
        'finalize', 'verify_selection', 'sequence'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit,
            'verify_predictions': independently_verified_predictions, 'finalize': finalize,
            'verify_selection': independently_verified_selection, 'sequence': sequence}[parser.parse_args().stage]()
