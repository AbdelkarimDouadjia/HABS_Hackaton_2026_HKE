"""Target-blind full provenance audit plus first/last-window encoder replays."""
import hashlib
import json
from pathlib import Path
import subprocess

import mne
import numpy as np
import pandas as pd
import torch

import extract_cbramod_v2 as protocol

ROOT = protocol.ROOT
OUT = protocol.extractor.OUT
BASE = protocol.extractor.base
FEATURES = protocol.extractor.features


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = json.loads(protocol.PROTOCOL.read_text())
    assert plan['source_hashes'] == protocol.hashes()
    protocol_sha = BASE.sha(protocol.PROTOCOL)
    previous = json.loads(protocol.PREVIOUS.read_text())
    for name, expected in previous['source_hashes'].items():
        actual = protocol.SNAPSHOT if name == 'test_cbramod_regional_features.py' else ROOT / name
        assert BASE.sha(actual) == expected
    supersession = json.loads((OUT / 'protocol_v2_supersession.json').read_text())
    assert supersession['current_protocol_sha256'] == protocol_sha
    assert supersession['previous_protocol_sha256'] == BASE.sha(protocol.PREVIOUS)
    assert supersession['raw_files_trial_manifest_and_model_identical']
    manifest = OUT / 'trial_manifest.csv'
    assert BASE.sha(manifest) == plan['trial_manifest_sha256']
    frame = pd.read_csv(manifest)
    assert set(frame.participant_id) == set(plan['development_ids']) and len(frame) == 1427
    assert not frame.duplicated(['participant_id', 'day', 'start_marker']).any()
    model, info = BASE.load_model()
    assert info == plan['model']
    requests = []
    for pid in plan['development_ids']:
        table = frame.loc[frame.participant_id.eq(pid)].sort_values(['start_s', 'start_marker'])
        requests.append({'pid': pid, 'path': str(ROOT / plan['raw_files'][pid]['path']),
            'first_start': float(table.start_s.iloc[0]), 'markers': table.start_marker.astype(int).tolist()})
    reader_code = """
import json,sys,pyedflib
result={}
for item in json.loads(sys.argv[1]):
    with pyedflib.EdfReader(item['path']) as reader:
        channel=reader.getSignalLabels().index('Fp1');fs=reader.getSampleFrequency(channel)
        unit=reader.getPhysicalDimension(channel);scale={'uV':1.,'\u00b5V':1.,'\u03bcV':1.,'mV':1000.,'V':1e6}[unit]
        first=round(item['first_start']*fs);signal=(reader.readSignal(channel,start=first,n=32)*scale).tolist()
        onsets,_,codes=reader.readAnnotations();wanted={str(n) for n in item['markers']};events={}
        for onset,code in zip(onsets,codes):
            if code in wanted:
                assert code not in events,'Duplicate wanted BDF marker'
                events[code]=float(onset)
        result[item['pid']]={'fs':fs,'first':first,'signal':signal,'events':events}
print(json.dumps(result))
"""
    native = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-c', reader_code,
        json.dumps(requests)], check=True, capture_output=True, text=True)
    native = json.loads(native.stdout)
    rows = []
    for pid in plan['development_ids']:
        table = frame.loc[frame.participant_id.eq(pid)].sort_values(['start_s', 'start_marker'])
        raw_info = plan['raw_files'][pid]
        path = ROOT / raw_info['path']
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == raw_info['sha256']
        assert path.stat().st_size == raw_info['size'] and path.stat().st_mtime_ns == raw_info['mtime_ns']
        assert BASE.sha(path.with_suffix('.record_map')) == raw_info['record_map_sha256']
        cache = OUT / 'features' / f'{pid}.npz'
        stamp = json.loads(cache.with_suffix('.json').read_text())
        assert stamp == {'protocol_sha256': protocol_sha, 'raw_sha256': raw_info['sha256'],
            'trial_manifest_sha256': plan['trial_manifest_sha256'], 'model': info, 'cache_sha256': BASE.sha(cache)}
        with np.load(cache, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['marker'], table.start_marker)
            np.testing.assert_array_equal(stored['video'], table.video)
            np.testing.assert_array_equal(stored['start_s'], table.start_s)
            np.testing.assert_array_equal(stored['channels'], BASE.CHANNELS)
            values, quality, reason = stored['features'], stored['quality'], stored['reason']
            assert values.shape == (len(table), 2400) and quality.shape == reason.shape == (len(table),)
            assert np.isfinite(quality).all() and np.all((quality == 0) | ((quality >= .75) & (quality <= 1)))
            assert np.isfinite(values[quality > 0]).all() and np.isnan(values[quality == 0]).all()
            np.testing.assert_array_equal(quality > 0, reason == 0)
            assert np.isin(reason, [0, 1, 2]).all()
            observed = native[pid]
            errors = [abs(observed['events'][str(int(row.start_marker))] - row.start_s)
                for row in table.itertuples(index=False)]
            assert max(errors) <= .05
            raw = mne.io.read_raw_bdf(path, preload=False, include=BASE.CHANNELS, verbose='ERROR')
            assert raw.info['sfreq'] == observed['fs']
            mne_signal = raw.get_data(picks=['Fp1'], start=observed['first'], stop=observed['first'] + 32, units='uV')[0]
            np.testing.assert_allclose(mne_signal, observed['signal'], rtol=1e-10, atol=1e-6)
            for index in [0, len(table) - 1]:
                start = float(table.start_s.iloc[index])
                if round(start * raw.info['sfreq']) + round(10 * raw.info['sfreq']) > raw.n_times:
                    assert reason[index] == 1
                    continue
                signal, q = BASE.read_window(raw, start)
                assert q == quality[index]
                if q:
                    replayed = FEATURES.encode(model, signal[None])[0]
                    np.testing.assert_allclose(replayed, values[index], rtol=1e-5, atol=1e-5)
            raw.close()
            rows.append({'participant_id': pid, 'rows': len(table), 'usable_eeg': int((quality > 0).sum()),
                'maximum_marker_timing_error_s': max(errors)})
        print('CBraMod cache verified and endpoint windows replayed', pid, flush=True)
    assert sum(row['rows'] for row in rows) == 1427
    assert plan['source_hashes'] == protocol.hashes() and BASE.sha(protocol.PROTOCOL) == protocol_sha
    result = {'passed': True, 'rows_verified': 1427, 'development_ids': 32,
        'usable_eeg_rows': sum(row['usable_eeg'] for row in rows), 'all_raw_and_cache_hashes_verified': True,
        'all1427_BDF_marker_timings_within_50ms': True, 'all32_physical_scaling_matches_independent_reader': True,
        'all_first_and_last_window_quality_and_features_replayed': True, 'all_model_and_source_hashes_unchanged': True,
        'v1_snapshot_preserved_and_v2_only_numeric_test_correction': True,
        'outcome_columns_read': [], 'performance_scored': False, 'protocol_sha256': protocol_sha,
        'verifier_sha256': BASE.sha(Path(__file__)), 'participants': rows}
    (OUT / 'feature_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != 'participants'}, indent=2))


if __name__ == '__main__':
    main()
