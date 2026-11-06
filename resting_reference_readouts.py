"""Rest-anchored physiological levels versus task/batch/rest-only controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import conditional_physiology as shared
import extract_resting_reference as extraction
import resting_reference_features as features

ROOT = Path(__file__).resolve().parent
GROUPS = {'eeg': features.EEG, 'fusion': features.LEVELS}
REST = ['rest_' + name for name in features.LEVELS]
QUALITY = list(dict.fromkeys(shared.QUALITY + features.QUALITY))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    plan = json.loads((ROOT / 'resting_reference_protocol.json').read_text())
    paths = ['resting_reference_readouts.py']
    paths += [str((extraction.OUT / (pid + suffix)).relative_to(ROOT))
        for pid in plan['development_ids'] for suffix in ['.csv', '.json', '_windows.csv']]
    return {**shared.hashes(), **extraction.hashes(), **{name: sha(ROOT / name) for name in paths}}


def add_reference(frame):
    plan = json.loads((ROOT / 'resting_reference_protocol.json').read_text())
    assert set(frame.participant_id) == set(plan['development_ids'])
    assert set(frame.participant_id).isdisjoint(plan['forbidden_ids'])
    rows = []
    for pid in plan['development_ids']:
        cache = extraction.OUT / f'{pid}.csv'
        stamp = json.loads(cache.with_suffix('.json').read_text())
        assert stamp['source_hashes'] == extraction.hashes()
        assert sha(cache) == stamp['reference_sha256']
        assert sha(extraction.OUT / f'{pid}_windows.csv') == stamp['windows_sha256']
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-resting-state_multimodal.bdf'
        assert sha(raw) == stamp['raw_sha256'] and sha(raw.with_suffix('.record_map')) == stamp['record_map_sha256']
        row = pd.read_csv(cache)
        assert len(row) == 1 and row.participant_id.iloc[0] == pid
        rows.append(row)
    reference = pd.concat(rows, ignore_index=True).rename(columns=dict(zip(features.LEVELS, REST)))
    result = frame.merge(reference, on='participant_id', how='left', validate='many_to_one')
    assert len(result) == len(frame)
    return result


def matrices(frame):
    task = frame[features.LEVELS].to_numpy(dtype=float)
    rest = frame[REST].to_numpy(dtype=float)
    quality = frame[QUALITY].to_numpy(dtype=float)
    q = np.c_[np.where(np.isfinite(quality), quality, np.nan), ~np.isfinite(quality),
        ~np.isfinite(task), ~np.isfinite(rest)]
    aligned = shared.normalize(task, frame.participant_id.to_numpy())
    return {'task': task, 'within': aligned, 'rest': rest, 'difference': task - rest, 'quality': q}


def raw_predictions(train, valid):
    assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
    target, inner = shared.nuisance.crossfit_residuals(train)
    x, z = matrices(train), matrices(valid)
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    effects, fallback, available = {'base_semantic': np.zeros(len(valid))}, {}, {}
    for alpha in [100, 1000]:
        sq = f'semantic_quality_ridge{alpha}'
        effects[sq] = shared.fit_ridge(x['quality'], z['quality'], target, weights, alpha)
        for group, columns in GROUPS.items():
            indices = [features.LEVELS.index(name) for name in columns]
            task_available = np.isfinite(z['task'][:, indices]).any(axis=1)
            rest_available = np.isfinite(z['rest'][:, indices]).any(axis=1)
            pair_available = np.isfinite(z['difference'][:, indices]).any(axis=1)
            for kind in ['task', 'within', 'rest', 'difference', 'joint']:
                if kind == 'joint':
                    a, b = np.c_[x['task'][:, indices], x['rest'][:, indices]], np.c_[z['task'][:, indices], z['rest'][:, indices]]
                else:
                    a, b = x[kind][:, indices], z[kind][:, indices]
                name = f'reference_{kind}_{group}_ridge{alpha}'
                effects[name] = shared.fit_ridge(np.c_[x['quality'], a], np.c_[z['quality'], b], target, weights, alpha)
                fallback[name] = f'reference_task_{group}_ridge{alpha}' if kind in ['difference', 'joint'] else sq
                available[name] = pair_available if kind in ['difference', 'joint'] else rest_available if kind == 'rest' else task_available
    assert len(effects) == 23
    for name, control in fallback.items():
        effects[name][~available[name]] = effects[control][~available[name]]
    diagnostic = {'inner_folds': inner, 'nuisance_target_sha256': hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest(),
        'physical_reference_features': len(features.LEVELS), 'quality_and_missingness_features': x['quality'].shape[1],
        'validation_pair_available': {group: int(np.isfinite(z['difference'][:, [features.LEVELS.index(c) for c in columns]]).any(axis=1).sum())
            for group, columns in GROUPS.items()}}
    return effects, fallback, available, diagnostic


calibrate = shared.calibrate


def is_candidate(name):
    return name.startswith(('reference_difference_', 'reference_joint_'))
