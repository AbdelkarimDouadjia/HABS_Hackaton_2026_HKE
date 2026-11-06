"""Official, recorded cohort-3 development trials; reserved outcomes stay unused."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import cohort4_prestimulus_study as context

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    return {**context.hashes(), **{name: sha(ROOT / name) for name in
        ['cohort3_data.py', 'cohort3_protocol.json', 'out/research_holdouts_v3.json']}}


def load_data():
    plan = json.loads((ROOT / 'cohort3_protocol.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    assert registry['cohort3_split_protocol_sha256'] == sha(ROOT / 'cohort3_protocol.json')
    assert set(plan['development_ids']) == set(registry['cohort3_allowed_development_ids'])
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_closed_confirmation_ids'] + registry['cohort3_reserved_ids']
    assert set(plan['development_ids']).isdisjoint(forbidden)
    assert plan['labels_sha256'] == sha(ROOT / 'sample/labels_train.csv')
    for name, value in plan['eligibility_artifact_sha256'].items():
        assert sha(ROOT / name) == value
    keys = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'rating_arousal']
    raw = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=keys + list(context.FIELDS), dtype='string', na_values=['TESTSUBJECT'])
    # Filter public IDs/day before any numerical interpretation of rating values.
    raw = raw.loc[raw.participant_id.isin(plan['development_ids']) & pd.to_numeric(raw.day).eq(1)].copy()
    raw = raw.loc[raw.rating_arousal.notna()].rename(columns=context.FIELDS)
    raw['rating_arousal'] = pd.to_numeric(raw.rating_arousal, errors='raise')
    assert raw.rating_arousal.between(1, 9).all()
    for name in ['day', 'cohort', 'start_marker']:
        numeric = pd.to_numeric(raw[name], errors='raise')
        assert np.equal(numeric, np.rint(numeric)).all()
        raw[name] = numeric.astype(int)
    assert raw.cohort.eq(3).all() and not raw.duplicated(['participant_id', 'day', 'start_marker']).any()
    tables, counts = [], []
    for pid in plan['development_ids']:
        path = ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json'
        assert sha(path) == plan['metadata_sha256'][pid]
        metadata = json.loads(path.read_text())
        timing = context.context.timing_rows(metadata)
        videos = pd.DataFrame([{'start_marker': event['marker_id'], 'metadata_video': event['media_file']}
            for event in metadata['events'] if event['trial_type'] == 'emotion_video'])
        labels = raw.loc[raw.participant_id.eq(pid)]
        table = labels.merge(timing.merge(videos, on='start_marker', validate='one_to_one'), on='start_marker', validate='one_to_one')
        assert len(table) > 10 and table.video.eq(table.metadata_video).all()
        counts.append({'participant_id': pid, 'present_csv_rows': len(labels), 'recorded_matched_rows': len(table)})
        tables.append(table.drop(columns='metadata_video'))
    frame = pd.concat(tables, ignore_index=True)
    frame['intended_emotion'] = context.context.intended_context(frame)
    assert frame.intended_emotion.ne('missing_context').all()
    for name in context.FIELDS.values():
        frame[name] = frame[name].astype('string').str.strip().str.lower().replace('', pd.NA)
    assert frame.pre_source.isin(['emotinder', 'default']).all()
    assert frame.pre_expected.eq(frame.intended_emotion).all()
    assert frame.participant_id.nunique() == 18 and set(frame.participant_id).isdisjoint(forbidden)
    info = {'passed': True, 'development_ids': 18, 'development_trials': len(frame), 'per_id_counts': counts,
        'source_hashes': hashes(), 'no_reserved_or_closed_ids_loaded_for_fitting': True,
        'target': 'Original official numeric arousal1..9, no imputation or metadata target substitution',
        'expected_equals_marker_target': True, 'default_differs_from_target_rows': int(frame.pre_default.ne(frame.intended_emotion).sum()),
        'timing': 'Original metadata segment-relative recorded complete-video rule; no participant dropped for errors',
        'scope': 'C3development18 only; allC3reserve8 and closedC2/C4 outcomes unused'}
    return frame, info


if __name__ == '__main__':
    argparse.ArgumentParser().parse_args()
    frame, verified = load_data()
    OUT.mkdir(exist_ok=True)
    (OUT / 'data_verification.json').write_text(json.dumps(verified, indent=2))
    print(json.dumps({k: v for k, v in verified.items() if k not in ['source_hashes', 'per_id_counts']}, indent=2))
