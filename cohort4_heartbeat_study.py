"""Develop/replay cardiac-locked EEG readouts; never open reserved participants."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import heartbeat_readouts as model
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/heartbeat/study'


def hashes():
    return {**model.hashes(), 'cohort4_heartbeat_study.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES = hashes()


def environment():
    return {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'mne', 'pyedflib']}


def evaluate(blind=False):
    frame, verified = model.data.load_data()
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32
    rows, records, nuisance = [], [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people:
        assert hashes() == LOADED_HASHES
        valid = model.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = model.context.context.strict_training(frame, valid)
        query = valid.iloc[10:].loc[model.context.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        predictions, payload = model.predict(train, valid)
        keys = train[['participant_id', 'day', 'start_marker', 'video']].to_dict('records')
        nuisance[pid] = {**payload, 'training_keys_sha256': hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()}
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            hidden = valid.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
                hidden[name] = 'masked post-task report'
            alternate, diagnostics = model.predict(train, hidden)
            assert payload == diagnostics
            for setting in predictions:
                for name in predictions[setting]:
                    np.testing.assert_array_equal(predictions[setting][name], alternate[setting][name])
            hidden.rating_arousal = 10 - valid.rating_arousal.to_numpy()
            alternate, _ = model.predict(train, hidden)
            for name in predictions['zero']:
                np.testing.assert_array_equal(predictions['zero'][name], alternate['zero'][name])
        for setting, models in predictions.items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                assert len(pred) == len(table) and np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))),
                    'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('QRS-locked EEG study', 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records), nuisance, verified


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': environment(),
        'development_ids': 32, 'development_trials': 1427, 'calibrated_queries': 1106,
        'scope': 'Development only; closed C2 test and reserved C4 IDs forbidden; no cross-cohort people-identity claim',
        'features': 'Same measured6..10s video windows/50ms end guard; shared-clock EEG/ECG resampled250Hz after clipping. EEG1..30Hz, ECG1..35Hz, detected5..20Hz dominant-QRS extrema.',
        'epochs': 'Baseline-200..-50ms; four100ms means100..500ms; three original regions. Both true/shifted anchors >=1s from clip boundaries; previous/next RR.55..1.8s, >=80% plausible detected RR; >=3 common beats/2channels. Paired150uV peak-to-peak rejection.',
        'artifact_controls': 'Raw versus label-free five-lag(+/-20ms) local ECG projection; half-median-RR shifted anchors with identical retained beats/channels; ECG waveform+oldECG scalars and quality/timing-only controls. Regression cannot guarantee CFA removal; no neural mechanism claim.',
        'groups': model.GROUPS, 'matched_reference': 'Strongest prior, shifted EEG, ECG-only or quality-only control on identical queries',
        'nuisance': 'Inner held-ID/all-video-disjoint semantic Ridge20 residuals inside every outer fold, participant-median-centered; no globally cached cross-fitted targets',
        'readouts': 'BalancedRidge100 and zero-at-tieL1HGB150/7/min40/l2=10/bins32; .25/full blends; same first10 half-offset/hierarchical calibration. All55 previous context heads retained.',
        'alignment': 'Offline label-free per-ID median/IQR after exclusions; train-only imputation/scaling. Missing signals retain exact context fallback; shared ECG cannot make missing EEG available.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved': .6, 'descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2, 'fresh_test_opened': False,
        'references': ['https://doi.org/10.1111/psyp.70206', 'https://doi.org/10.1016/j.autneu.2015.06.006'],
        'limits': 'Few beats/video, organizer ICA, imperfect automatic QRS anchors, export-clock agreement without hardware pulse validation; descriptors not validated HEP. Development-selected bootstrap intervals are descriptive.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    scores, predictions, nuisance, verified = evaluate()
    config['feature_verification'] = verified
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    (OUT / 'development_nuisance.json').write_text(json.dumps(nuisance, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(7).to_string(index=False), flush=True)


def control(name):
    return not name.startswith('heartbeat_') or name.startswith(('heartbeat_ecg_', 'heartbeat_quality_', 'heartbeat_shift_'))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == environment()
    scores, predictions, nuisance, verified = evaluate(blind=True)
    assert verified == config['feature_verification']
    assert nuisance == json.loads((OUT / 'development_nuisance.json').read_text())
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    keys = ['participant_id', 'setting', 'model', 'start_marker']
    joined = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(joined) == len(saved) == len(predictions)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_saved'], rtol=0, atol=1e-10)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    joined = scores.merge(saved_scores, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(joined) == len(scores) == len(saved_scores)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_saved'], rtol=0, atol=1e-10)
    parent = model.context
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == parent.hashes()
    assert json.loads((parent.OUT / 'verification.json').read_text())['passed']
    previous = pd.read_csv(parent.OUT / 'development_predictions.csv')
    joined = predictions.merge(previous, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(joined) == len(previous)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_old'], rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', control)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selected = paired.loc[paired.setting.eq('ten_ratings') & ~paired.model.map(control)].sort_values('model_mae').iloc[0]
    choice = {name: selected[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(selected.improved_ids), ids=int(selected.ids),
        fresh_gate_passed=bool(selected.gain >= .01 and selected.improved_ids / selected.ids >= .6 and selected.ci_low > 0),
        large_gain_target_reached_on_development=bool(selected.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    contrasts = []
    for setting, group in scores.groupby('setting'):
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        boot = np.random.default_rng(716).integers(0, len(wide), size=(10000, len(wide)))
        for name in wide:
            if not name.startswith(('heartbeat_clean_', 'heartbeat_raw_', 'heartbeat_difference_')):
                continue
            reference = name.replace('heartbeat_clean_', 'heartbeat_shift_').replace('heartbeat_raw_', 'heartbeat_clean_').replace('heartbeat_difference_', 'heartbeat_shift_')
            delta = (wide[reference] - wide[name]).to_numpy()
            lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
            contrasts.append({'setting': setting, 'model': name, 'reference': reference, 'gain': delta.mean(),
                'ci_low': lo, 'ci_high': hi, 'improved_ids': int((delta > 1e-12).sum())})
    pd.DataFrame(contrasts).to_csv(OUT / 'cardiac_control_contrasts.csv', index=False)
    verification = {'passed': True, 'development_ids': 32, 'development_trials': 1427,
        'scores_replayed': len(scores), 'predictions_replayed': len(saved),
        'previous_control_predictions_unchanged': len(previous), 'nuisance_folds_replayed': len(nuisance),
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'query_blinded_ids': ['P323', 'P353', 'P477'],
        'closed_or_reserved_ids_used': False, 'scope': 'Exploratory development descriptors; no independent/large-gain/neural-mechanism claim'}
    assert verification['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'development': development, 'audit': audit}[args.stage]()
