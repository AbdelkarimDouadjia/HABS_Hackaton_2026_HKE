"""Freeze, run once, and replay the selected context procedure on 32 reserved IDs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort2_prestimulus_study as development

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/prestimulus_confirmation'
PLAN = OUT / 'frozen_protocol.json'
SECONDARY = ['zero_intended', 'offset_0.5', 'hierarchical_style', 'population_median', 'personal_median']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    return {**development.hashes(), 'prestimulus_confirmation.py': sha(Path(__file__))}


def freeze():
    if PLAN.exists():
        plan = json.loads(PLAN.read_text())
        assert plan['source_hashes'] == hashes()
        return plan
    selection = json.loads((development.OUT / 'development_selection.json').read_text())
    verified = json.loads((development.OUT / 'verification.json').read_text())
    config = json.loads((development.OUT / 'development_config.json').read_text())
    assert selection['fresh_gate_passed'] and verified['passed'] and config['source_hashes'] == development.hashes()
    pool = json.loads((ROOT / 'expanded_pool_protocol.json').read_text())
    train_ids = pool['development_ids']
    test_ids = pool['reserved_test_ids']
    assert len(train_ids) == len(set(train_ids)) == 68 and len(test_ids) == len(set(test_ids)) == 32
    assert set(train_ids).isdisjoint(test_ids)
    assert not (OUT / 'test_predictions.csv').exists()
    metadata = {pid: sha(ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json')
        for pid in train_ids + test_ids}
    plan = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes(),
        'dataset_repository': pool['repository'], 'dataset_revision': pool['revision'],
        'train_ids': train_ids, 'test_ids': test_ids, 'metadata_sha256': metadata,
        'labels_sha256': sha(ROOT / 'sample/labels_train.csv'), 'markers_sha256': sha(ROOT / 'sample/markers.csv'),
        'development_selection_sha256': sha(development.OUT / 'development_selection.json'),
        'candidate': selection['candidate'], 'reference': selection['reference'], 'secondary_controls': SECONDARY,
        'development_evidence': selection, 'calibration_labels': 10,
        'eligibility': 'Unchanged complete metadata-timed official day1 benchmark from context_personalization.load_trials; no outcome-based test filtering',
        'fit_scope': 'Only68 development IDs train every test fold; remove all held-ID video identities; no other reserved test participant trains any model',
        'test_scope': 'All32 previously reserved cohort2 IDs, evaluated once with the selected candidate/reference fixed before numeric test outcomes are loaded',
        'inputs': 'Pre-stimulus default/expected emotion, assignment source and theme; only first10 chronological arousal ratings calibrate; no post-video query reports or query V/A/D',
        'query_policy': 'Score later officially rated complete trials, removing videos repeated in the ten calibration trials; identical rows for every reported model',
        'analysis': 'Participant macroMAE and paired10000 bootstrap resamples, seed20261112; primary selected_candidate vs selected_reference. No test-time model selection.',
        'confirmation_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_ci_above_zero': True},
        'large_gain_target_relative': .2,
        'identity_limit': 'Cohort2 ID/video-disjoint confirmation; returning humans across cohorts cannot be resolved. Do not claim verified globally new people.',
        'future_use': 'These32 IDs remain held out of fitting and subsequent procedure selection; this is one frozen confirmation, not another development pool'}
    OUT.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=2))
    print('Frozen confirmation before test-label loading:', len(test_ids), 'reserved IDs;', plan['candidate'], 'vs', plan['reference'], flush=True)
    return plan


def load_data(plan):
    assert plan['source_hashes'] == hashes()
    assert sha(ROOT / 'sample/labels_train.csv') == plan['labels_sha256']
    assert sha(ROOT / 'sample/markers.csv') == plan['markers_sha256']
    for pid, fingerprint in plan['metadata_sha256'].items():
        assert sha(ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json') == fingerprint
    train, _ = development.load_data()
    assert set(train.participant_id) == set(plan['train_ids'])
    test = development.expanded.models.previous.load_trials(plan['test_ids'])
    assert set(test.participant_id) == set(plan['test_ids']) and test.cohort.eq(2).all()
    keys = ['participant_id', 'day', 'start_marker']
    table = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=keys + ['video'] + list(development.source.FIELDS), na_values=['TESTSUBJECT'])
    table = table.loc[table.participant_id.isin(plan['test_ids']) & table.day.eq(1)]
    table = table.rename(columns={**development.source.FIELDS, 'video': 'pre_video_check'})
    test = test.merge(table, on=keys, validate='one_to_one')
    np.testing.assert_array_equal(development.multiday.video_key(test.video), development.multiday.video_key(test.pre_video_check))
    for field in development.source.FIELDS.values():
        test[field] = test[field].astype('string').str.strip().str.lower().replace('', pd.NA)
    for pid in plan['test_ids']:
        metadata = json.loads((ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json').read_text())
        videos = pd.DataFrame([{'start_marker': e['marker_id'], 'metadata_video': e['media_file']}
            for e in metadata['events'] if e['trial_type'] == 'emotion_video'])
        matched = test.loc[test.participant_id.eq(pid)].merge(videos, on='start_marker', validate='one_to_one')
        assert len(matched) == int(test.participant_id.eq(pid).sum())
        np.testing.assert_array_equal(development.multiday.video_key(matched.video), development.multiday.video_key(matched.metadata_video))
    assert set(train.participant_id).isdisjoint(test.participant_id)
    return train, test


def training_for(development_frame, valid, plan):
    assert set(development_frame.participant_id).issubset(plan['train_ids'])
    assert set(development_frame.participant_id).isdisjoint(plan['test_ids'])
    assert set(valid.participant_id).issubset(plan['test_ids'])
    train = development.expanded.strict_training(development_frame, valid)
    assert set(train.participant_id).isdisjoint(plan['test_ids']) and set(train.video).isdisjoint(valid.video)
    return train


def selected_predictions(train, valid, plan):
    all_predictions = development.predict(train, valid)['ten_ratings']
    return {'selected_candidate': all_predictions[plan['candidate']], 'selected_reference': all_predictions[plan['reference']],
        **{name: all_predictions[name] for name in plan['secondary_controls']}}


def evaluate(plan, blind=False):
    dev, test = load_data(plan)
    rows, records = [], []
    people = sorted(plan['test_ids'])
    blind_ids = [people[0], people[len(people) // 2], people[-1]]
    for pid in people:
        assert hashes() == plan['source_hashes']
        valid = development.expanded.chronological(test.loc[test.participant_id.eq(pid)])
        train = training_for(dev, valid, plan)
        mask = development.source.context.distribution.previous.hierarchy.style.query_mask(valid, 10)
        query = valid.iloc[10:].loc[mask]
        assert len(query) > 0 and set(query.video).isdisjoint(valid.video.iloc[:10])
        predictions = selected_predictions(train, valid, plan)
        if blind and pid in blind_ids:
            hidden = valid.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            alternate = selected_predictions(train, hidden, plan)
            for name in predictions:
                np.testing.assert_array_equal(predictions[name], alternate[name])
        for name, prediction in predictions.items():
            assert len(prediction) == len(query) and np.isfinite(prediction).all()
            rows.append({'participant_id': pid, 'model': name, 'mae': float(np.mean(abs(query.rating_arousal.to_numpy() - prediction))),
                'train_rows': len(train), 'train_ids': train.participant_id.nunique(), 'query_rows': len(query)})
            for (_, trial), value in zip(query.iterrows(), prediction):
                records.append({'participant_id': pid, 'model': name, 'start_marker': trial.start_marker,
                    'target': trial.rating_arousal, 'prediction': value})
        print('Frozen confirmation', 'replay' if blind else 'evaluation', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records)


def run():
    assert PLAN.exists(), 'Freeze the protocol before loading test outcomes'
    assert not (OUT / 'test_predictions.csv').exists(), 'This test already ran; use --stage audit'
    plan = json.loads(PLAN.read_text())
    scores, predictions = evaluate(plan)
    scores.to_csv(OUT / 'test_scores.csv', index=False)
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    manifest = {'protocol_sha256': sha(PLAN), 'source_hashes': hashes(),
        'scores_sha256': sha(OUT / 'test_scores.csv'), 'predictions_sha256': sha(OUT / 'test_predictions.csv')}
    (OUT / 'test_manifest.json').write_text(json.dumps(manifest, indent=2))


def audit():
    plan = json.loads(PLAN.read_text())
    manifest = json.loads((OUT / 'test_manifest.json').read_text())
    assert manifest['protocol_sha256'] == sha(PLAN) and manifest['source_hashes'] == hashes() == plan['source_hashes']
    assert manifest['scores_sha256'] == sha(OUT / 'test_scores.csv') and manifest['predictions_sha256'] == sha(OUT / 'test_predictions.csv')
    scores, replay = evaluate(plan, blind=True)
    saved_scores = pd.read_csv(OUT / 'test_scores.csv')
    saved = pd.read_csv(OUT / 'test_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    matched = replay.merge(saved, on=keys, validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(matched) == len(replay) == len(saved)
    np.testing.assert_allclose(matched.target_replay, matched.target_saved, rtol=0, atol=1e-10)
    np.testing.assert_allclose(matched.prediction_replay, matched.prediction_saved, rtol=0, atol=1e-10)
    checked = scores.merge(saved_scores, on=['participant_id', 'model'], validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(checked) == len(scores) == len(saved_scores)
    for name in ['mae', 'train_rows', 'train_ids', 'query_rows']:
        np.testing.assert_allclose(checked[name + '_replay'], checked[name + '_saved'], rtol=0, atol=1e-10)
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    delta = (wide.selected_reference - wide.selected_candidate).to_numpy()
    boot = np.random.default_rng(20261112).integers(0, len(delta), size=(10000, len(delta)))
    lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
    base, candidate = float(wide.selected_reference.mean()), float(wide.selected_candidate.mean())
    gate = plan['confirmation_gate']
    result = {'passed_replay': True, 'protocol_sha256': sha(PLAN), 'test_ids': len(wide), 'query_trials': int(scores.loc[scores.model.eq('selected_candidate'), 'query_rows'].sum()),
        'candidate': plan['candidate'], 'reference': plan['reference'], 'candidate_mae': candidate, 'reference_mae': base,
        'gain': float(delta.mean()), 'relative_gain': float(delta.mean() / base), 'ci_low': float(lo), 'ci_high': float(hi),
        'improved_ids': int((delta > 1e-12).sum()),
        'confirmation_gate_passed': bool(delta.mean() >= gate['minimum_absolute_gain'] and (delta > 1e-12).mean() >= gate['minimum_fraction_improved_ids'] and lo > 0),
        'large_gain_target_reached': bool(delta.mean() / base >= plan['large_gain_target_relative']),
        'scores_replayed': len(scores), 'predictions_replayed': len(replay), 'test_selection_performed': False,
        'query_blinding_real_ids': [sorted(plan['test_ids'])[i] for i in [0, 16, 31]],
        'scope': plan['identity_limit'], 'future_use': plan['future_use']}
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2))
    scores.groupby('model').mae.mean().sort_values().to_csv(OUT / 'test_summary.csv')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['freeze', 'run', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'freeze': freeze, 'run': run, 'audit': audit}[args.stage]()
