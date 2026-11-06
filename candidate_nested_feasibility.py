"""Input-only check of nested fitting availability for the protected session pool."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import candidate_pool_metadata as inputs

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    registry_path = ROOT / 'out/research_holdouts_v5.json'
    protocol_path = ROOT / 'out/additional_participant_pool/input_protocol.json'
    registry = json.loads(registry_path.read_text())
    assert registry['additional_candidate_pool_protocol_sha256'] == sha(protocol_path)
    data_path = inputs.OUT / 'eligible_metadata_only_inputs.csv'
    candidates = pd.read_csv(data_path)
    assert candidates.rating_arousal.isna().all()
    specs = registry['additional_reserved_sessions']
    assert len(specs) == candidates.participant_id.nunique() == 14
    protected = set(registry['additional_unscored_candidate_ids'])
    for key, values in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            protected.update(values)
    pools = {cohort: inputs.development(cohort, registry) for cohort in [2, 3]}
    assert all(set(frame.participant_id).isdisjoint(protected) for frame in pools.values())
    rows = []
    for spec in specs:
        pid, cohort, day = spec['participant_id'], spec['cohort'], spec['day']
        held = candidates.loc[candidates.participant_id.eq(pid) & candidates.day.eq(day)]
        assert len(held) == spec['complete_official_video_matches']
        pool = pools[cohort]
        train = pool.loc[~np.isin(inputs.policy.video_keys(pool.video), inputs.policy.video_keys(held.video))]
        inner_records = []
        for inner_pid, inner_held in train.groupby('participant_id'):
            inner = train.loc[~train.participant_id.eq(inner_pid)]
            inner = inner.loc[~np.isin(inputs.policy.video_keys(inner.video), inputs.policy.video_keys(inner_held.video))]
            assert set(inner.participant_id).isdisjoint(protected | {pid, inner_pid})
            assert set(inputs.policy.video_keys(inner.video)).isdisjoint(inputs.policy.video_keys(held.video))
            assert set(inputs.policy.video_keys(inner.video)).isdisjoint(inputs.policy.video_keys(inner_held.video))
            inner_records.append({'participant_id': inner_pid, 'rows': len(inner), 'ids': inner.participant_id.nunique(),
                'training_keys_sha256': hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest()})
        possible = len(train) >= 30 and train.participant_id.nunique() >= 3 and bool(inner_records)
        possible = possible and all(item['rows'] >= 30 and item['ids'] >= 3 for item in inner_records)
        rows.append({'participant_id': pid, 'cohort': cohort, 'day': day, 'candidate_input_rows': len(held),
            'outer_training_rows': len(train), 'outer_training_ids': train.participant_id.nunique(),
            'minimum_inner_rows': min(item['rows'] for item in inner_records),
            'minimum_inner_ids': min(item['ids'] for item in inner_records),
            'nested_nuisance_structurally_available': possible,
            'outer_training_keys_sha256': hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest(),
            'inner_folds': inner_records})
    paths = ['candidate_nested_feasibility.py', 'out/research_holdouts_v5.json',
        'out/additional_participant_pool/input_protocol.json',
        'out/unused_participant_presence_screen/eligible_metadata_only_inputs.csv',
        'out/prestimulus_cohort2/development_trials.csv']
    proof = {'passed': True, 'sessions_checked': len(rows),
        'structurally_available_sessions': sum(row['nested_nuisance_structurally_available'] for row in rows),
        'numeric_candidate_outcomes_interpreted': False, 'models_fitted': 0,
        'candidate_arousal_all_missing': True, 'source_hashes': {**inputs.c3.hashes(),
            'candidate_pool_metadata.py': sha(Path(inputs.__file__)), **{name: sha(ROOT / name) for name in paths}},
        'limits': 'Input-only row/ID/video feasibility, not a method-specific protocol or successful model fitting. No reserved outcome exposure or new-human claim.',
        'sessions': rows}
    (ROOT / 'out/additional_participant_pool/nested_input_feasibility.json').write_text(json.dumps(proof, indent=2))
    for row in rows:
        print({key: value for key, value in row.items() if key not in ['inner_folds', 'outer_training_keys_sha256']})
    print('Nested feasible:', proof['structurally_available_sessions'], '/', len(rows))


if __name__ == '__main__':
    check()
