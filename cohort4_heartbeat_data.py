"""Verify shared-clock cardiac caches and retain all primary development targets."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyedflib
import cohort4_loss_study as source
import extract_cohort4_heartbeat as extractor
import heartbeat_features as features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/heartbeat'


def hashes():
    names = ['heartbeat_features.py', 'extract_cohort4_heartbeat.py', 'cohort4_heartbeat_data.py']
    return {**source.hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}}


def load_data(ids=None):
    frame, original, plan = source.load_data()
    requested = plan['development_ids'] if ids is None else ids
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids']
    assert requested and set(requested).issubset(plan['development_ids']) and set(requested).isdisjoint(forbidden)
    tables = []
    total_events = 0
    for pid in requested:
        cache = extractor.OUT / f'{pid}.npz'
        stamp = json.loads(cache.with_suffix('.json').read_text())
        assert all(stamp.get(k) == v for k, v in extractor.stamp(pid).items())
        assert stamp['cache_sha256'] == extractor.sha(cache)
        assert stamp['metadata_sha256'] == plan['metadata_sha256'][pid]
        timing = extractor.timing_source.recorded_timing(pid)
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        with pyedflib.EdfReader(str(raw)) as reader:
            _, _, fs, total = extractor.shared_clock(reader, json.loads(raw.with_suffix('.record_map').read_text()))
        with np.load(cache, allow_pickle=False) as z:
            n = len(z['marker'])
            total_events += n
            assert n == len(timing) == stamp['events']
            np.testing.assert_array_equal(z['marker'], timing.start_marker)
            np.testing.assert_array_equal(z['feature_names'], features.FEATURES)
            np.testing.assert_array_equal(z['times'], features.TIMES)
            for name, expected in [('start_s', timing.raw_start_s), ('end_s', timing.raw_end_s)]:
                np.testing.assert_allclose(z[name], expected, rtol=0, atol=1e-10, equal_nan=True)
            present = timing.raw_start_s.notna() & timing.raw_end_s.notna()
            first = np.rint(timing.loc[present, 'raw_start_s'].to_numpy() * fs)
            stop = np.minimum(np.minimum(first + round(10 * fs), np.floor((timing.loc[present, 'raw_end_s'] - .05).to_numpy() * fs)), total)
            durations = np.zeros(n)
            durations[present] = (stop - first) / fs
            np.testing.assert_allclose(z['duration_s'], durations, rtol=0, atol=1e-10)
            assert z['values'].shape == (n, len(features.FEATURES))
            assert z['waveform'].shape == (n, 3, 3, len(features.TIMES))
            assert z['ecg_waveform'].shape == (n, len(features.TIMES))
            assert not np.isinf(z['values']).any() and not np.isinf(z['waveform']).any()
            values = pd.DataFrame(z['values'], columns=features.FEATURES)
            assert values[features.QUALITY].ge(0).all().all()
            assert values.hb_rr_valid_fraction.le(1).all()
            assert values.hb_matched_beats.le(values.hb_detected_beats).all()
            available = values[features.EEG_COLUMNS['raw']].notna().to_numpy()
            for name in ['clean', 'shift', 'difference']:
                np.testing.assert_array_equal(available, values[features.EEG_COLUMNS[name]].notna())
            assert values.loc[durations < 6, sum(features.EEG_COLUMNS.values(), [])].isna().all().all()
            assert int(available.any(axis=1).sum()) == stamp['finite_eeg_rows']
            tables.append(values.assign(participant_id=pid, day=1, start_marker=z['marker'], heartbeat_duration_s=durations))
    frame = frame.loc[frame.participant_id.isin(requested)].merge(pd.concat(tables, ignore_index=True),
        on=['participant_id', 'day', 'start_marker'], how='left', validate='one_to_one')
    assert frame.heartbeat_duration_s.notna().all()
    np.testing.assert_allclose(frame.heartbeat_duration_s, frame.used_duration_s, rtol=0, atol=1e-10)
    assert all(not (extractor.OUT / f'{pid}.npz').exists() for pid in forbidden)
    info = {'passed': True, 'development_ids': len(requested), 'development_trials': len(frame),
            'metadata_events': total_events, 'primary_eeg_available_rows': int(frame[features.EEG_COLUMNS['clean']].notna().any(axis=1).sum()),
            'source_hashes': hashes(), 'original_feature_verification': original,
            'closed_or_reserved_ids_processed': False, 'shared_clock_export_checked': True,
            'actual_offset_guard_s': .05, 'window_cap_s': 10, 'minimum_window_s': 6,
            'limits': 'Export clock agreement is not independent hardware pulse validation; few-beat descriptors, not validated HEP amplitudes; offline batch alignment.'}
    return frame, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persons', nargs='*')
    args = parser.parse_args()
    frame, verified = load_data(args.persons)
    name = 'pilot_feature_verification.json' if args.persons else 'feature_verification.json'
    (OUT / name).write_text(json.dumps(verified, indent=2))
    print(json.dumps({k: v for k, v in verified.items() if k not in ['source_hashes', 'original_feature_verification']}, indent=2))
