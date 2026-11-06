"""Check physiological residuals after category-coverage calibration, on fixed queries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import calibration_policy_study as allocation
import heartbeat_readouts as cardiac
import spectral_readouts as spectral
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/calibration_policy/balanced_physiology'
ALLOCATION = allocation.BASE / 'cohort4'


def hashes():
    return {**allocation.hashes('cohort4'), **cardiac.hashes(), **spectral.hashes(),
            'balanced_physiology_study.py': allocation.sha(Path(__file__)),
            'out/calibration_policy/cohort4/allocations.json': allocation.sha(ALLOCATION / 'allocations.json')}


LOADED_HASHES = hashes()


def load():
    assert json.loads((ALLOCATION / 'verification.json').read_text())['passed']
    assert json.loads((ALLOCATION / 'development_config.json').read_text())['source_hashes'] == allocation.hashes('cohort4')
    frame, powers, spectral_verification = spectral.data.load_data()
    other, cardiac_verification = cardiac.data.load_data()
    keys = ['participant_id', 'day', 'start_marker']
    check = frame[keys + ['video', 'rating_arousal']].merge(other[keys + ['video', 'rating_arousal']],
        on=keys, validate='one_to_one', suffixes=('_a', '_b'))
    assert len(check) == len(frame) == len(other) == 1427
    for field in ['video', 'rating_arousal']:
        np.testing.assert_array_equal(check[field + '_a'], check[field + '_b'])
    frame = frame.merge(other[keys + cardiac.features.FEATURES], on=keys, validate='one_to_one')
    base = allocation.load('cohort4')
    extra = [name for name in frame if name not in base]
    # Keep the allocation manifest's exact training row order and target values.
    frame = base.merge(frame[keys + extra], on=keys, validate='one_to_one', how='left')
    assert frame.participant_id.nunique() == 32
    manifest = json.loads((ALLOCATION / 'allocations.json').read_text())
    return frame, powers, manifest, {'spectral': spectral_verification, 'cardiac': cardiac_verification}


def predict(train, valid, powers):
    s, _ = spectral.predict(train, valid, powers)
    c, _ = cardiac.predict(train, valid)
    result = s['ten_ratings'].copy()
    for name, values in c['ten_ratings'].items():
        if name in result:
            np.testing.assert_array_equal(values, result[name])
        else:
            result[name] = values
    assert len(result) == 153
    return result


def evaluate(blind=False, preflight=False):
    frame, powers, manifest, verified = load()
    people = sorted(frame.participant_id.unique())
    rows, records = [], []
    for pid in people[:1] if preflight else people:
        assert hashes() == LOADED_HASHES
        train, valid = allocation.fold(frame, pid)
        chosen, query, record = allocation.allocate(train, valid)
        assert record == manifest['folds'][pid]
        ordered, positions = allocation.policy.ordered(valid, chosen['coverage'])
        result = predict(train, ordered, powers)
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
                hidden[name] = 'hidden unallocated report'
            alternate = predict(train, hidden, powers)
            for name in result:
                np.testing.assert_array_equal(result[name], alternate[name])
        predicted = positions[10:][allocation.hierarchy.style.query_mask(ordered, 10)]
        lookup = {int(position): i for i, position in enumerate(predicted)}
        assert set(query).issubset(lookup)
        take = [lookup[int(position)] for position in query]
        table = valid.iloc[query]
        for name, values in result.items():
            pred = values[take]
            assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
            if preflight:
                continue
            rows.append({'participant_id': pid, 'setting': 'offline10_coverage_common', 'model': name,
                'mae': float(abs(table.rating_arousal.to_numpy() - pred).mean()), 'train_rows': len(train), 'query_rows': len(query)})
            for (_, trial), value in zip(table.iterrows(), pred):
                records.append({'participant_id': pid, 'model': name, 'start_marker': trial.start_marker,
                    'target': trial.rating_arousal, 'prediction': value})
        print('Coverage-calibrated physiology', 'preflight' if preflight else 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records), verified


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': allocation.environment(),
        'scope': 'Cohort4 development32 only, same841 common queries and frozen coverage10 allocations. No original first10 or globally-new-human claim.',
        'models': 'Unchanged97calibrated spectral heads plus97cardiac heads, deduplicating41 identical context controls:153total. Same original strictID/video folds and nested residuals. No new feature extraction or target changes.',
        'reference': 'Strongest context/quality/ECG-only/shifted-anchor head with SAMEcoverage10 ratings; separate chronological reference only assesses calibration-policy effects.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'fresh_test_opened': False, 'large_gain_relative': .2,
        'limits': 'Development-selected intervals descriptive. Few-beat EEG not validated HEP; spectral fits descriptors, not mechanism. Offline participant alignment.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    scores, predictions, verified = evaluate()
    config['feature_verification'] = verified
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = scores.groupby('model').mae.mean().sort_values()
    summary.to_csv(OUT / 'development_summary.csv')
    print(summary.head(12).to_string(), flush=True)


def control(name):
    return not name.startswith(('spectral_', 'heartbeat_')) or name.startswith(
        ('spectral_quality_', 'heartbeat_quality_', 'heartbeat_ecg_', 'heartbeat_shift_'))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == allocation.environment()
    scores, predictions, verified = evaluate(blind=True)
    assert config['feature_verification'] == verified
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    merged = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(saved) == len(predictions)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    previous = pd.read_csv(ALLOCATION / 'development_predictions.csv')
    previous = previous.loc[previous.policy.eq('coverage')].copy()
    previous['model'] = previous['head']
    merged = predictions.merge(previous, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(previous) == 41 * 841
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', control)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    best = paired.loc[~paired.model.map(control)].sort_values('model_mae').iloc[0]
    selected = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    selected.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(selected, indent=2))
    verification = {'passed': True, 'development_ids': 32, 'common_queries': 841,
        'scores_replayed': len(scores), 'predictions_replayed': len(saved), 'unchanged_coverage_control_predictions': len(previous),
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False,
        'scope': 'Same-policy physiological increment, development only; not a changed first10 benchmark'}
    assert verification['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(selected, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == 'preflight':
            evaluate(preflight=True)
        else:
            {'development': development, 'audit': audit}[args.stage]()
