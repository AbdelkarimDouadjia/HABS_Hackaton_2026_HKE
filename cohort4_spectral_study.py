"""Develop and replay spectral residual readouts beyond the stronger context prior."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import spectral_readouts as model
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/spectral/study'


def hashes():
    return {**model.hashes(), 'cohort4_spectral_study.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES = hashes()


def environment():
    return {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'mne', 'pyedflib', 'fooof']}


def evaluate(blind=False):
    model.data.wait_for_caches()
    frame, powers, verified = model.data.load_data()
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32
    rows, records, alphas, nuisance = [], [], [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people:
        assert hashes() == LOADED_HASHES
        valid = model.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = model.context.context.strict_training(frame, valid)
        assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
        query = valid.iloc[10:].loc[model.context.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        predictions, payload = model.predict(train, valid, powers)
        alpha = payload['alpha'].copy()
        training_alpha = alpha.loc[alpha.role.eq('training')]
        assert set(training_alpha.participant_id) == set(train.participant_id)
        counts = train.participant_id.value_counts()
        np.testing.assert_array_equal(training_alpha.retained_trials, training_alpha.participant_id.map(counts))
        assert alpha.loc[alpha.role.eq('validation'), 'participant_id'].eq(pid).all()
        alphas.append(alpha.assign(outer_id=pid))
        keys = train[['participant_id', 'day', 'start_marker', 'video']].to_dict('records')
        nuisance[pid] = {'target_sha256': payload['nuisance_target_sha256'], 'inner_training': payload['inner_training'],
            'training_keys_sha256': hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()}
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            hidden = valid.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            alternate, alternate_payload = model.predict(train, hidden, powers)
            assert payload['nuisance_target_sha256'] == alternate_payload['nuisance_target_sha256']
            pd.testing.assert_frame_equal(payload['alpha'], alternate_payload['alpha'])
            for setting in predictions:
                for name in predictions[setting]:
                    np.testing.assert_array_equal(predictions[setting][name], alternate[setting][name])
            hidden.rating_arousal = 10 - valid.rating_arousal.to_numpy()
            alternate, _ = model.predict(train, hidden, powers)
            for name in predictions['zero']:
                np.testing.assert_array_equal(predictions['zero'][name], alternate['zero'][name])
        for setting, models in predictions.items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                assert len(pred) == len(table) and np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Conditional spectral study', 'replay' if blind else 'development', pid, flush=True)
    return {'scores': pd.DataFrame(rows), 'predictions': pd.DataFrame(records),
        'alpha': pd.concat(alphas, ignore_index=True), 'nuisance': nuisance, 'verification': verified}


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': environment(), 'development_ids': 32, 'development_trials': 1427,
        'scope': 'Cohort4 development only; fixed complete primary1427 rows/1106calibrated queries; closed C2confirmation and reserved C4IDs forbidden',
        'groups': model.GROUPS, 'spectra': 'Organizer-preprocessed EEG, same measured6..10s windows/50ms offset guard; 2s Welch windows/1s hop, three original regions, 0.5Hz bins2..40Hz',
        'parameterization': 'PinnedFOOOF1.1.1, fixed aperiodic background, max4peaks, peakwidth1..8Hz, minheight.1, threshold2. Finite fits are descriptors, not validated physiological markers; quality controls retained.',
        'alpha_alignment': '7..13Hz peak from median regional PSD using only current participant rows after outer ID/video training exclusion; validation alignment uses its unlabeled batch. No global participant-alpha cache. Fallback10Hz if absent.',
        'matched_bands': 'Five inclusive contiguous bands2..4/4..8/8..13/13..30/30..40 from the exact same PSD. Fixed versus individual alpha powers use the same4Hz width.',
        'nuisance': 'Uncalibrated combined pre-stimulus Ridge20. Training residuals are inner-held-ID/every-video-disjoint within each outer training fold, then person-median-centered. No other-ID OOF readout containing the outer ID is reused.',
        'readouts': 'Participant-balanced Ridge100 and zero-at-tie L1HGB150/7leaves/min40/l2=10/bins32; quarter/full residuals and half-offset/hierarchical calibration; all55 old context/additive heads retained',
        'normalization': 'Offline label-free median/IQR for physical groups, after exclusion; training-only imputation/scaling. Quality/timing-only group stays raw.',
        'fallback': 'All primary query targets retained. Completely unavailable physical input returns the exact corresponding pre-stimulus half-offset/hierarchical reference.',
        'primary': 'Participant macroMAE on ten-rating calibrated queries; best physiological candidate versus strongest matched prior/quality control. Development-selected bootstrap intervals are descriptive.',
        'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2, 'fresh_test_opened': False,
        'references': ['https://doi.org/10.1038/s41593-020-00744-x', 'https://doi.org/10.7554/eLife.55092'],
        'transfer_limit': 'Spectral-slope arousal research includes sleep/anesthesia; utility for awake emotional ratings is an unproven hypothesis. No causal/online or globally new-person claim.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    result = evaluate()
    for name in ['predictions', 'alpha']:
        result[name].to_csv(OUT / f'development_{name}.csv', index=False)
    result['scores'].to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_nuisance.json').write_text(json.dumps(result['nuisance'], indent=2))
    config['feature_verification'] = result['verification']
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = result['scores'].groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(9).to_string(index=False), flush=True)


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == environment()
    result = evaluate(blind=True)
    assert result['verification'] == config['feature_verification']
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    scores = pd.read_csv(OUT / 'development_cv.csv')
    keys = ['participant_id', 'setting', 'model', 'start_marker']
    m = result['predictions'].merge(saved, on=keys, validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(saved) == len(result['predictions'])
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-10)
    m = result['scores'].merge(scores, on=keys[:-1], validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(scores) == len(result['scores'])
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-10)
    pd.testing.assert_frame_equal(result['alpha'], pd.read_csv(OUT / 'development_alpha.csv'), check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    assert result['nuisance'] == json.loads((OUT / 'development_nuisance.json').read_text())
    parent = model.context
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == parent.hashes()
    assert json.loads((parent.OUT / 'verification.json').read_text())['passed']
    previous = pd.read_csv(parent.OUT / 'development_predictions.csv')
    m = result['predictions'].merge(previous, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(m) == len(previous)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(m[field + '_new'], m[field + '_old'], rtol=0, atol=1e-10)
    controls = lambda name: not name.startswith('spectral_') or name.startswith('spectral_quality_')
    paired = comparisons(scores, 'setting', controls)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selected = paired.loc[paired.setting.eq('ten_ratings') & ~paired.model.map(controls)].sort_values('model_mae').iloc[0]
    choice = {name: selected[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(selected.improved_ids), ids=int(selected.ids),
        fresh_gate_passed=bool(selected.gain >= .01 and selected.improved_ids / selected.ids >= .6 and selected.ci_low > 0),
        large_gain_target_reached_on_development=bool(selected.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    contrasts = []
    for setting, group in scores.groupby('setting'):
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        boot = np.random.default_rng(20261112).integers(0, len(wide), size=(10000, len(wide)))
        for name in wide:
            if not name.startswith(('spectral_individual_', 'spectral_aperiodic_', 'spectral_fusion_')):
                continue
            reference = name.replace('spectral_individual_', 'spectral_fixed_').replace('spectral_aperiodic_', 'spectral_bands_').replace('spectral_fusion_', 'spectral_individual_')
            delta = (wide[reference] - wide[name]).to_numpy()
            lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
            contrasts.append({'setting': setting, 'model': name, 'reference': reference, 'gain': delta.mean(),
                'ci_low': lo, 'ci_high': hi, 'improved_ids': int((delta > 1e-12).sum())})
    pd.DataFrame(contrasts).to_csv(OUT / 'representation_contrasts.csv', index=False)
    verified = {'passed': True, 'development_ids': 32, 'development_trials': 1427,
        'scores_replayed': len(scores), 'predictions_replayed': len(saved), 'previous_control_predictions_unchanged': len(previous),
        'alpha_profiles_replayed': len(result['alpha']), 'nuisance_folds_replayed': len(result['nuisance']),
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False,
        'scope': 'Development-selected spectral residual comparison beyond strong pre-stimulus priors; no independent large-gain claim'}
    assert verified['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(verified, indent=2))
    print(json.dumps(verified, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'development': development, 'audit': audit}[args.stage]()
