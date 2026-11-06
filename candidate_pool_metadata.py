"""Input-only feasibility of protected candidate sessions; arousal stays missing."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import calibration_policy as policy
import normative_calibration as allocation
import cohort3_data as c3

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/unused_participant_presence_screen'
FIELDS = allocation.context.FIELDS
HIERARCHY = allocation.context.context.distribution.previous.hierarchy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_labels(raw):
    """Use presence only; discard every candidate outcome before other parsing."""
    frame = raw.loc[raw.rating_arousal.notna()].copy().rename(columns=FIELDS)
    frame['rating_arousal'] = np.nan
    for name in ['day', 'cohort', 'start_marker']:
        numeric = pd.to_numeric(frame[name], errors='raise')
        assert np.equal(numeric, np.rint(numeric)).all()
        frame[name] = numeric.astype(int)
    for name in FIELDS.values():
        frame[name] = frame[name].astype('string').str.strip().str.lower().replace('', pd.NA)
    return frame


def matched_inputs(rows, metadata):
    segment = metadata['dataset_export']['segments']['emotion-video']
    events = []
    for event in metadata['events']:
        if event['trial_type'] != 'emotion_video':
            continue
        start = event['onset_s'] - segment['metadata_time_origin_s']
        duration = event['duration_s']
        if start >= -1e-6 and duration >= 9.9 and start + duration <= segment['duration_s'] + .001:
            events.append({'start_marker': event['marker_id'], 'start_s': max(start, 0.), 'metadata_video': event['media_file']})
    timing = pd.DataFrame(events, columns=['start_marker', 'start_s', 'metadata_video'])
    if rows.start_marker.duplicated().any() or timing.start_marker.duplicated().any():
        raise ValueError('Ambiguous repeated start-marker keys')
    frame = rows.merge(timing, on='start_marker', validate='one_to_one')
    matches = frame.video.notna() & frame.metadata_video.notna() & frame.video.eq(frame.metadata_video).fillna(False)
    report = {'present_label_rows': len(rows), 'complete_metadata_events': len(timing), 'joined_rows': len(frame),
        'exact_video_matches': int(matches.sum()), 'video_mismatches': int((~matches).sum())}
    report['mismatch_examples'] = frame.loc[~matches,
        ['start_marker', 'video', 'metadata_video']].head(3).to_dict('records')
    return frame.sort_values(['start_s', 'start_marker']).reset_index(drop=True), report


def development(cohort, registry):
    if cohort == 3:
        frame, _ = c3.load_data()
        expected = registry['cohort3_allowed_development_ids']
    else:
        directory = 'out/prestimulus_cohort2' if cohort == 2 else 'out/cohort4/prestimulus'
        frame = pd.read_csv(ROOT / directory / 'development_trials.csv')
        expected = registry['cohort2_allowed_development_ids'] if cohort == 2 else json.loads((ROOT / 'cohort4_protocol.json').read_text())['development_ids']
    assert set(frame.participant_id) == set(expected) and frame.cohort.eq(cohort).all()
    assert frame.rating_arousal.between(1, 9).all()
    return frame


def run():
    manifest = json.loads((OUT / 'candidate_sessions.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts_v4.json').read_text())
    assert sha(ROOT / 'out/research_holdouts_v4.json') == manifest['registry_v4_sha256']
    proof = json.loads((OUT / 'metadata_download_verification.json').read_text())
    assert proof['passed'] and proof['files'] == 16
    specs = manifest['candidate_sessions']
    protected = {spec['participant_id'] for spec in specs}
    pools = {cohort: development(cohort, registry) for cohort in [2, 3, 4]}
    assert all(set(frame.participant_id).isdisjoint(protected) for frame in pools.values())
    columns = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'rating_arousal'] + list(FIELDS)
    raw = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=columns, dtype='string', na_values=['TESTSUBJECT'])
    records, inputs, allocations = [], [], {}
    for spec in specs:
        pid, day, cohort = spec['participant_id'], spec['day'], spec['cohort']
        path = ROOT / 'data/unused_candidate_metadata' / spec['metadata_path']
        assert sha(path) == proof['metadata_sha256'][spec['metadata_path']]
        row = {'participant_id': pid, 'day': day, 'cohort': cohort, 'metadata_path': spec['metadata_path'],
            'eligible_under_original_rules': False, 'reason': ''}
        labels = raw.loc[raw.participant_id.eq(pid) & pd.to_numeric(raw.day).eq(day)].copy()
        labels = input_labels(labels)
        assert labels.rating_arousal.isna().all()
        metadata = json.loads(path.read_text())
        try:
            frame, report = matched_inputs(labels, metadata)
            row.update({key: value for key, value in report.items() if key != 'mismatch_examples'})
            row['mismatch_examples'] = json.dumps(report['mismatch_examples'])
            if report['video_mismatches']:
                raise ValueError('Official video identity disagrees with metadata')
            if len(frame) <= 10 or frame.video.nunique() < 10:
                raise ValueError('Insufficient distinct complete trials for ten labels and queries')
            frame['intended_emotion'] = allocation.context.context.intended_context(frame)
            if frame.intended_emotion.eq('missing_context').any():
                raise ValueError('Public marker lookup unavailable for one or more trial categories')
            pool = pools[cohort]
            train = pool.loc[~np.isin(policy.video_keys(pool.video), policy.video_keys(frame.video))].copy()
            assert set(train.participant_id).isdisjoint(protected)
            if len(train) < 30 or train.participant_id.nunique() < 3:
                raise ValueError('Insufficient development data after all held-video exclusions')
            prior = HIERARCHY.fit_prior(train, 'latent_0.5')
            chosen = policy.select(frame[['intended_emotion', 'video', 'start_s']], prior)
            chosen['time_spread'] = allocation.time_spread(frame)
            query = policy.common_query(frame, chosen)
            row.update(eligible_under_original_rules=True, common_queries=len(query),
                training_rows=len(train), training_ids=train.participant_id.nunique(),
                first_ten_categories=frame.intended_emotion.iloc[:10].nunique(), total_categories=frame.intended_emotion.nunique())
            allocations[pid] = {'selected_markers': {name: frame.start_marker.iloc[indices].tolist() for name, indices in chosen.items()},
                'query_markers': frame.start_marker.iloc[query].tolist(), 'metadata_only': True,
                'training_keys_sha256': hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest()}
            inputs.append(frame.drop(columns='metadata_video'))
        except (ValueError, KeyError) as error:
            row['reason'] = str(error)
        records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(OUT / 'input_feasibility.csv', index=False)
    if inputs:
        joined = pd.concat(inputs, ignore_index=True)
        assert joined.rating_arousal.isna().all()
        joined.to_csv(OUT / 'eligible_metadata_only_inputs.csv', index=False)
    (OUT / 'input_only_allocations.json').write_text(json.dumps(allocations, indent=2))
    source_paths = ['candidate_pool_metadata.py', 'test_candidate_pool_metadata.py',
        'out/research_holdouts_v4.json', 'sample/labels_train.csv',
        'out/prestimulus_cohort2/development_trials.csv', 'out/cohort4/prestimulus/development_trials.csv',
        'out/unused_participant_presence_screen/candidate_sessions.json',
        'out/unused_participant_presence_screen/metadata_download_verification.json']
    summary = {'passed': True, 'candidate_ids': len(specs), 'eligible_ids': int(table.eligible_under_original_rules.sum()),
        'eligible_cohort_counts': table.loc[table.eligible_under_original_rules].groupby('cohort').size().to_dict(),
        'numeric_candidate_outcomes_interpreted': False,
        'source_hashes': {**allocation.hashes(), **c3.hashes(), **{name: sha(ROOT / name) for name in source_paths}},
        'rule': 'Original complete-video>=9.9s/inputkey/exactvideo/fourpolicycommon-query rules, no outcome-dependent exclusions.',
        'limits': 'Input feasibility only. One session per ID, cohorts separate; no globally new-human claim or new test score.'}
    (OUT / 'input_feasibility.json').write_text(json.dumps(summary, indent=2))
    print(table.drop(columns=['mismatch_examples'], errors='ignore').to_string(index=False), flush=True)
    print(json.dumps({key: value for key, value in summary.items() if key != 'source_hashes'}, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
