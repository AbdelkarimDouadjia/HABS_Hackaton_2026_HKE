"""Independent output, query, training-key and frozen-exposure verification."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cohort3_data as data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/allocation_confirmation'
EXPECTED_PROTOCOL = '0c2d92f0f4b97f99809d269c4a6fa2460f8f8f5ea7d154f035fe5d92ba7260d5'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def video_key(value):
    return Path(str(value).replace('\\', '/')).name.casefold()


def run():
    assert sha(OUT / 'frozen_protocol.json') == EXPECTED_PROTOCOL
    plan = json.loads((OUT / 'frozen_protocol.json').read_text())
    exposure = json.loads((OUT / 'test_exposure.json').read_text())
    manifest = json.loads((OUT / 'test_manifest.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts_v4.json').read_text())
    split = json.loads((ROOT / 'cohort3_protocol.json').read_text())
    assert json.loads((OUT / 'verification.json').read_text())['passed']
    assert datetime.fromisoformat(plan['frozen_utc']) < datetime.fromisoformat(exposure['started_utc'])
    assert exposure['protocol_sha256'] == manifest['protocol_sha256'] == EXPECTED_PROTOCOL
    assert registry['previous_registry_sha256'] == sha(ROOT / 'out/research_holdouts_v3.json')
    assert exposure['successor_registry_sha256'] == manifest['successor_registry_sha256'] == sha(ROOT / 'out/research_holdouts_v4.json')
    assert set(registry['cohort3_closed_confirmation_ids']) == set(plan['test_ids']) == set(split['reserved_test_ids'])
    assert registry['cohort3_reserved_ids'] == [] and set(plan['training_ids']).isdisjoint(plan['test_ids'])
    for mapping in [plan['source_hashes'], plan['evidence_sha256']]:
        for name, digest in mapping.items():
            assert sha(ROOT / name) == digest, name
    predictions = pd.read_csv(OUT / 'test_predictions.csv')
    scores = pd.read_csv(OUT / 'test_scores.csv')
    summary = json.loads((OUT / 'summary.json').read_text())
    allocations = json.loads((OUT / 'test_allocations.json').read_text())
    assert allocations == json.loads((OUT / 'metadata_only_test_allocations.json').read_text())
    raw = pd.read_csv(ROOT / 'sample/labels_train.csv',
        usecols=['participant_id', 'day', 'start_marker', 'video', 'rating_arousal'], dtype='string')
    raw = raw.loc[raw.participant_id.isin(plan['test_ids']) & pd.to_numeric(raw.day).eq(1)].copy()
    raw = raw.loc[raw.rating_arousal.notna()]
    raw.start_marker = pd.to_numeric(raw.start_marker).astype(int)
    raw.rating_arousal = pd.to_numeric(raw.rating_arousal, errors='raise')
    official = predictions.merge(raw[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(official) == len(predictions) == 495
    np.testing.assert_array_equal(official.target, official.rating_arousal)
    assert predictions.prediction.between(1, 9).all()
    development, _ = data.load_data()
    diagnostics = json.loads((OUT / 'test_diagnostics.json').read_text())
    total_queries = 0
    for pid in plan['test_ids']:
        metadata_path = ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json'
        assert sha(metadata_path) == split['metadata_sha256'][pid]
        metadata = json.loads(metadata_path.read_text())
        segment = metadata['dataset_export']['segments']['emotion-video']
        events = []
        for event in metadata['events']:
            if event['trial_type'] != 'emotion_video':
                continue
            start = event['onset_s'] - segment['metadata_time_origin_s']
            if start >= -1e-6 and event['duration_s'] >= 9.9 and start + event['duration_s'] <= segment['duration_s'] + .001:
                events.append({'start_marker': event['marker_id'], 'metadata_video': event['media_file'], 'start_s': max(start, 0.)})
        trials = raw.loc[raw.participant_id.eq(pid)].merge(pd.DataFrame(events), on='start_marker', validate='one_to_one')
        assert trials.video.eq(trials.metadata_video).all()
        trials = trials.sort_values(['start_s', 'start_marker'])
        allocation = allocations[pid]
        union = set()
        for policy, markers in allocation['selected_markers'].items():
            own = trials.loc[trials.start_marker.isin(markers)]
            assert len(own) == 10 and len(markers) == 10
            if policy == 'chronological':
                assert markers == trials.start_marker.iloc[:10].tolist()
            union.update(own.video.map(video_key))
        expected = set(trials.loc[~trials.video.map(video_key).isin(union), 'start_marker'])
        assert expected == set(allocation['query_markers']) and len(expected) > 0
        total_queries += len(expected)
        subset = predictions.loc[predictions.participant_id.eq(pid)]
        assert set(subset.model) == set(plan['models'])
        for _, head in subset.groupby('model'):
            assert not head.start_marker.duplicated().any() and set(head.start_marker) == expected
        train = development.loc[~development.video.map(video_key).isin(trials.video.map(video_key))]
        assert len(train) == allocation['train_rows'] and set(train.participant_id).issubset(plan['training_ids'])
        assert sha_text(train[['participant_id', 'day', 'start_marker', 'video']]) == allocation['training_keys_sha256']
        for inner in diagnostics[pid]['inner_folds']:
            valid = train.loc[train.participant_id.eq(inner['participant_id'])]
            inside = train.loc[~train.participant_id.eq(inner['participant_id']) & ~train.video.map(video_key).isin(valid.video.map(video_key))]
            assert len(inside) == inner['inner_train_rows'] and inside.participant_id.nunique() == inner['inner_train_ids']
            assert sha_text(inside[['participant_id', 'video']]) == inner['inner_training_keys_sha256']
    assert total_queries == 99
    recomputed = abs(predictions.target - predictions.prediction).groupby(
        [predictions.participant_id, predictions.model]).mean().rename('independent').reset_index()
    merged = scores.merge(recomputed, on=['participant_id', 'model'], validate='one_to_one')
    assert len(merged) == len(scores) == 40
    np.testing.assert_allclose(merged.mae, merged.independent, rtol=0, atol=1e-12)
    wide = recomputed.pivot(index='participant_id', columns='model', values='independent')
    for name, value in summary['all_five_model_macro_mae'].items():
        np.testing.assert_allclose(value, wide[name].mean(), rtol=0, atol=1e-12)
    delta = (wide[summary['reference']] - wide[summary['candidate']]).to_numpy()
    rng = np.random.default_rng(plan['primary']['bootstrap_seed'])
    draws = rng.integers(0, len(wide), size=(plan['primary']['bootstrap_draws'], len(wide)))
    ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    reference = wide[summary['reference']].mean()
    np.testing.assert_allclose([summary['candidate_mae'], summary['reference_mae'], summary['gain'], summary['relative_gain'], summary['ci_low'], summary['ci_high']],
        [wide[summary['candidate']].mean(), reference, delta.mean(), delta.mean() / reference, *ci], rtol=0, atol=1e-12)
    assert int((delta > 1e-12).sum()) == summary['improved_ids'] == 6
    result = {'passed': True, 'all495_official_targets_verified': True, 'all40_scores_and_five_macro_means_recomputed': True,
        'all99_query_identities_and_own_ten_budgets_verified': True, 'all_outer_and_inner_training_key_hashes_verified': True,
        'primary_means_gain_and_bootstrap_interval_recomputed': True, 'protocol_matches_pre_exposure_record': True,
        'all_source_hashes_and_registry_lineage_verified': True, 'all8_ids_now_closed': True,
        'verifier_source_sha256': sha(Path(__file__)), 'limits': 'Independent calculation of saved results; no extra model selection or new test cohort.'}
    (OUT / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def sha_text(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


if __name__ == '__main__':
    run()
