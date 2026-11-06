"""Two quiet-rest reference windows per allowed C4 development participant."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits

import extract_cohort4_duration as shared
import resting_reference_features as features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/resting_reference/features'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    names = ['extract_resting_reference.py', 'resting_reference_features.py', 'resting_reference_protocol.json',
        'out/cohort4/resting_reference/file_inventory.json', 'out/research_holdouts_v3.json',
        'extract_cohort4_duration.py', 'duration_physiology.py', 'clean_signals.py', 'cardio_pupil.py', 'breathing_gaze.py']
    return {name: sha(ROOT / name) for name in names}


LOADED_HASHES = hashes()


def extract(ids):
    plan = json.loads((ROOT / 'resting_reference_protocol.json').read_text())
    assert set(ids).issubset(plan['development_ids']) and set(ids).isdisjoint(plan['forbidden_ids'])
    assert sha(ROOT / 'cohort4_protocol.json') == plan['parent_protocol_sha256']
    assert sha(ROOT / 'out/research_holdouts_v3.json') == plan['registry_sha256']
    inventory = json.loads((ROOT / 'out/cohort4/resting_reference/file_inventory.json').read_text())
    assert sha(ROOT / 'out/cohort4/resting_reference/file_inventory.json') == plan['inventory_sha256']
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        assert hashes() == LOADED_HASHES
        paths = [name for name in inventory['file_sizes'] if Path(name).parent.name == pid]
        assert len(paths) == 2
        for name in paths:
            assert (ROOT / 'sample' / name).stat().st_size == inventory['file_sizes'][name]
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-resting-state_multimodal.bdf'
        map_path = raw.with_suffix('.record_map')
        metadata = ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json'
        assert sha(metadata) == plan['metadata'][pid]['metadata_sha256']
        stamp = {'source_hashes': hashes(), 'raw_sha256': sha(raw), 'record_map_sha256': sha(map_path),
            'metadata_sha256': sha(metadata), 'libraries': {name: version(name) for name in ['numpy', 'scipy', 'mne', 'pyedflib']}}
        cache, windows = OUT / f'{pid}.csv', OUT / f'{pid}_windows.csv'
        meta = cache.with_suffix('.json')
        if cache.exists() or windows.exists() or meta.exists():
            assert cache.exists() and windows.exists() and meta.exists(), 'Partial cache requires inspection'
            saved = json.loads(meta.read_text())
            assert all(saved.get(k) == v for k, v in stamp.items()), 'Frozen resting extraction inputs changed'
            assert sha(cache) == saved['reference_sha256'] and sha(windows) == saved['windows_sha256']
            print('Verified cached quiet-rest reference', pid, flush=True)
            continue
        mapping = json.loads(map_path.read_text())
        spec = mapping['stream_map']['0']['eeg']
        indices = spec.get('channel_indices')
        if indices is None:
            indices = list(range(spec['channel_ranges'][0], spec['channel_ranges'][1] + 1))
        rows = []
        with pyedflib.EdfReader(str(raw)) as reader:
            labels = reader.getSignalLabels()
            names = [labels[i] for i in indices]
            fs = reader.getSampleFrequency(indices[0])
            assert all(reader.getSampleFrequency(i) == fs for i in indices)
            n_master = min(int(reader.getNSamples()[indices[0]]), int(mapping.get('TotalSamples', reader.getNSamples()[indices[0]])))
            gaze = shared.gaze_data(reader, mapping, n_master, fs)
            streams = {}
            for label in ['GSR', 'ECG']:
                if label in labels:
                    channel = labels.index(label)
                    if label == 'GSR':
                        assert reader.getPhysicalDimension(channel) in ['uV', 'µV']
                    streams[label] = (reader.readSignal(channel), reader.getSampleFrequency(channel))
                else:
                    streams[label] = (np.array([]), fs)
            brain = mne.io.read_raw_bdf(raw, preload=False, include=names, verbose='ERROR')
            assert brain.info['sfreq'] == fs
            factor = {'uV': 1, 'µV': 1, 'mV': 1000, 'V': 1e6}[reader.getPhysicalDimension(indices[0])]
            np.testing.assert_allclose(brain.get_data(picks=[names[0]], start=0, stop=100, units='uV')[0],
                reader.readSignal(indices[0], 0, 100) * factor, rtol=0, atol=1e-7)
            for start, stop in plan['windows_relative_to_quiet_onset_s']:
                start += plan['metadata'][pid]['quiet_start_s']
                stop += plan['metadata'][pid]['quiet_start_s']
                first, end = round(start * fs), round(stop * fs)
                assert first >= 0 and end <= n_master and stop <= 30 - .05
                duration = (end - first) / fs
                assert duration == 10.
                eeg, eq = features.old.eeg(brain.get_data(picks=names, start=first, stop=end, units='uV'), names, fs, duration)
                values = dict(zip(features.old.old_eeg.E_COLS, eeg))
                gsr, gf = streams['GSR']
                level, gq = features.eda_level(features.old.samples(gsr, gf, start, duration), gf)
                ecg, cf = streams['ECG']
                cardiac, cq = features.old.ecg(features.old.samples(ecg, cf, start, duration), cf, duration)
                values.update(dict(zip(features.old.old_cardio.ECG_COLS, cardiac)))
                pupil_times, eyes = gaze['pupil']
                pupil, pq = features.pupil_level(pupil_times, eyes, start, duration)
                values.update(eda_level=level, pupil_level=pupil)
                row = {'participant_id': pid, 'window_start_s': start, 'window_end_s': stop,
                    **{name: values[name] for name in features.LEVELS},
                    **dict(zip(features.QUALITY, [eq, gq, cq, pq]))}
                rows.append(row)
            brain.close()
        assert len(rows) == 2 and hashes() == LOADED_HASHES
        reference = features.aggregate(rows)
        pd.DataFrame(rows).to_csv(windows, index=False)
        pd.DataFrame([{'participant_id': pid, **reference}]).to_csv(cache, index=False)
        stamp.update(reference_sha256=sha(cache), windows_sha256=sha(windows), windows=2,
            finite_reference_features=int(sum(np.isfinite(reference[name]) for name in features.LEVELS)),
            measured_windows_within_quiet_rest=True, no_ratings_read=True)
        meta.write_text(json.dumps(stamp, indent=2))
        print('Quiet-rest reference', pid, 'finite', stamp['finite_reference_features'], '/69', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persons', nargs='*')
    args = parser.parse_args()
    ids = args.persons or json.loads((ROOT / 'resting_reference_protocol.json').read_text())['development_ids']
    with threadpool_limits(limits=1):
        extract(ids)
