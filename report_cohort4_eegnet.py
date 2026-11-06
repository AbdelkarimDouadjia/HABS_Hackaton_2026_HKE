"""Replay waveform checkpoints, refit one real fold, and compare matched controls."""
import argparse
import hashlib
import importlib.metadata
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort4_eegnet_study as study
from report_continued_studies import comparisons


KEYS = ['participant_id', 'setting', 'model', 'start_marker']


def replay_deltas(train, valid, tensors, checkpoint_dir, device='cuda', refit=False):
    import torch
    study.configure()
    x, good = study.waveform_batch(train, tensors)
    z, available = study.waveform_batch(valid, tensors)
    weights = 1 / train.loc[good, 'participant_id'].map(train.loc[good, 'participant_id'].value_counts()).to_numpy()
    weights /= weights.mean()
    result = {}
    for mode in study.MODES:
        path = checkpoint_dir / f'{valid.participant_id.iloc[0]}__{mode}.pt'
        manifest = json.loads(path.with_suffix('.json').read_text())
        assert manifest['checkpoint_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert manifest['mode'] == mode and manifest['epochs'] == study.EPOCHS and manifest['seed'] == study.SEED
        assert manifest['train_rows'] == int(good.sum())
        keys = ['participant_id', 'day', 'start_marker', 'video']
        assert manifest['train_trial_keys'] == train.loc[good, [k for k in keys if k in train]].to_dict('records')
        y, scale = study.targets(train, mode)
        for name, values in [('waveforms', x[good]), ('targets', y[good]), ('weights', weights)]:
            assert manifest[name + '_sha256'] == study.checksum(values)
        np.testing.assert_array_equal(manifest['target_scale'], scale)
        assert (manifest['channels'], manifest['times'], manifest['outputs']) == (x.shape[1], x.shape[2], y.shape[1])
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = study.model_for(x.shape[1], x.shape[2], y.shape[1], device)
        model.load_state_dict(state, strict=True)
        predicted = study.infer(model, z, device)
        if refit:
            repeated, losses, repeated_state = study.fit_network(x[good], z, y[good], weights, device=device,
                progress_label='audit ' + str(valid.participant_id.iloc[0]) + ' ' + mode)
            np.testing.assert_array_equal(repeated, predicted)
            np.testing.assert_array_equal(losses, manifest['loss'])
            assert state.keys() == repeated_state.keys()
            for key in state:
                assert torch.equal(state[key], repeated_state[key]), key
        delta = predicted[:, 0] * scale[0]
        delta[~available] = 0
        result['eegnet_' + mode] = delta
        print('EEGNet checkpoint replay', valid.participant_id.iloc[0], mode, 'refit' if refit else '', flush=True)
    return result, available


def check_blinding(train, valid, tensors, deltas, available, predictions):
    blind = valid.copy()
    blind.loc[10:, 'rating_arousal'] = np.nan
    blind.aux_valence = np.nan
    x, quality = study.waveform_batch(valid, tensors)
    blinded_x, blinded_quality = study.waveform_batch(blind, tensors)
    np.testing.assert_array_equal(x, blinded_x)
    np.testing.assert_array_equal(quality, blinded_quality)
    alternate = study.assemble(train, blind, deltas, available)
    for setting, models in predictions.items():
        for name, prediction in models.items():
            np.testing.assert_array_equal(prediction, alternate[setting][name])
    blind.rating_arousal = 10 - valid.rating_arousal.to_numpy()
    changed = study.assemble(train, blind, deltas, available)
    for name, prediction in predictions['zero'].items():
        np.testing.assert_array_equal(prediction, changed['zero'][name])


def matched_controls(scores, saved, extra_sources=()):
    """Retain the strongest previously verified scalar competitors on identical queries."""
    import cohort4_duration_study as duration
    import cohort4_signal_study as fixed
    extra = []
    sources = [('fixed10', fixed), ('duration', duration), *extra_sources]
    for label, source in sources:
        config = json.loads((source.OUT / 'development_config.json').read_text())
        verified = json.loads((source.OUT / 'verification.json').read_text())
        assert verified['passed'] and config['source_hashes'] == source.hashes()
        old = pd.read_csv(source.OUT / 'development_cv.csv')
        predictions = pd.read_csv(source.OUT / 'development_predictions.csv')
        for setting, group in old.groupby('setting'):
            anchor = 'intended_median' if setting == 'zero' else 'offset_0.5'
            best = group.groupby('model').mae.mean().idxmin()
            selected = group.loc[group.model.eq(best)].copy()
            reference = saved.loc[saved.setting.eq(setting) & saved.model.eq(anchor),
                ['participant_id', 'start_marker', 'target']]
            targets = predictions.loc[predictions.setting.eq(setting) & predictions.model.eq(best),
                ['participant_id', 'start_marker', 'target']]
            matched = reference.merge(targets, on=['participant_id', 'start_marker'], validate='one_to_one', suffixes=('_new', '_old'))
            assert len(matched) == len(reference) == len(targets)
            np.testing.assert_array_equal(matched.target_new, matched.target_old)
            own = scores.loc[scores.setting.eq(setting) & scores.model.eq(anchor)]
            counts = own.merge(selected, on='participant_id', validate='one_to_one', suffixes=('_new', '_old'))
            assert len(counts) == len(own) == len(selected)
            np.testing.assert_array_equal(counts.query_rows_new, counts.query_rows_old)
            np.testing.assert_array_equal(counts.train_rows_new, counts.train_rows_old)
            selected['model'] = label + '__' + best
            extra.append(selected)
    return pd.concat([scores, *extra], ignore_index=True)


def audit():
    config = json.loads((study.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == study.hashes()
    for name, version in config['environment'].items():
        assert importlib.metadata.version(name) == version, name
    frame, verified, tensors = study.load_data()
    assert verified == config['feature_verification']
    scores = pd.read_csv(study.OUT / 'development_cv.csv')
    saved = pd.read_csv(study.OUT / 'development_predictions.csv')
    assert not scores.duplicated(KEYS[:-1]).any() and not saved.duplicated(KEYS).any()
    people = sorted(frame.participant_id.unique())
    blind_ids = [people[0], people[len(people) // 2], people[-1]]
    records = []
    for pid in people:
        valid = study.data.fixed.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = study.data.fixed.context.strict_training(frame, valid)
        assert set(train.participant_id).isdisjoint(valid.participant_id)
        assert set(train.video).isdisjoint(valid.video)
        query = valid.iloc[10:].loc[study.data.fixed.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        assert set(query.video).isdisjoint(valid.video.iloc[:10])
        deltas, available = replay_deltas(train, valid, tensors, study.OUT / 'checkpoints', refit=pid == people[0])
        predictions = study.assemble(train, valid, deltas, available)
        if pid in blind_ids:
            check_blinding(train, valid, tensors, deltas, available, predictions)
        for setting, models in predictions.items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                row = scores.loc[scores.participant_id.eq(pid) & scores.setting.eq(setting) & scores.model.eq(name)].iloc[0]
                assert row.train_rows == len(train) and row.query_rows == len(table)
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
    replay = pd.DataFrame(records)
    matched = replay.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(matched) == len(replay) == len(saved)
    np.testing.assert_allclose(matched.target_replay, matched.target_saved, rtol=0, atol=1e-10)
    np.testing.assert_allclose(matched.prediction_replay, matched.prediction_saved, rtol=0, atol=1e-10)
    assert np.isfinite(replay.prediction).all() and replay.prediction.between(1, 9).all()
    replay['error'] = abs(replay.target - replay.prediction)
    checks = replay.groupby(KEYS[:-1]).error.agg(['mean', 'count']).reset_index().merge(scores, on=KEYS[:-1], validate='one_to_one')
    assert len(checks) == len(scores)
    np.testing.assert_allclose(checks['mean'], checks.mae, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(checks['count'], checks.query_rows)
    replay.to_csv(study.OUT / 'replayed_predictions.csv', index=False)
    import cohort4_scr_study as scr
    import cohort4_prestimulus_study as prestimulus
    combined = matched_controls(scores, saved, extra_sources=[('previous_scr', scr), ('previous_prestimulus', prestimulus)])
    paired = comparisons(combined, 'setting', lambda name: not name.startswith('eegnet_'))
    paired.to_csv(study.OUT / 'paired_comparisons.csv', index=False)
    selected = paired.loc[paired.setting.eq('ten_ratings') & paired.model.str.startswith('eegnet_')].sort_values('model_mae').iloc[0]
    gate = config['fresh_gate']
    choice = {'candidate': selected.model, 'reference': selected.baseline,
        'candidate_mae': selected.model_mae, 'reference_mae': selected.baseline_mae,
        'gain': selected.gain, 'relative_gain': selected.relative_gain, 'ci_low': selected.ci_low, 'ci_high': selected.ci_high,
        'improved_ids': int(selected.improved_ids), 'ids': int(selected.ids),
        'fresh_gate_passed': bool(selected.gain >= gate['minimum_absolute_gain'] and
            selected.improved_ids / selected.ids >= gate['minimum_fraction_improved_ids'] and selected.ci_low > 0),
        'large_gain_target_reached_on_development': bool(selected.relative_gain >= config['large_gain_target_relative']),
        'fresh_test_opened': False}
    (study.OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    result = {'passed': True, 'development_ids': len(people), 'development_trials': len(frame),
        'scores_replayed': len(scores), 'predictions_replayed': len(replay), 'checkpoints_replayed': len(people) * len(study.MODES),
        'exact_real_fold_refit': people[0], 'query_target_blinding_ids': blind_ids,
        'checkpoint_checks': 'SHA256, usable training keys, ID/video exclusion, waveforms, targets, balancing weights, scales and shapes',
        'refit_check': 'All three 30-epoch modes: exact losses, checkpoint tensors and predictions',
        'matched_previous_scalar_controls': True, 'source_hashes_unchanged': config['source_hashes'] == study.hashes(),
        'fresh_test_opened': False, 'scope': 'Development-selected comparisons; intervals descriptive; cross-cohort human overlap unknown'}
    assert result['source_hashes_unchanged']
    (study.OUT / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    if args.wait:
        print('Waiting for complete EEGNet development output; no concurrent GPU training', flush=True)
        while not (study.OUT / 'development_config.json').exists():
            time.sleep(10)
    with threadpool_limits(limits=1):
        audit()
