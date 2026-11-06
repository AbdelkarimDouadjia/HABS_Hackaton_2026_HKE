"""Extract QRS-locked descriptors from shared-clock development EEG/ECG only."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import mne
import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits
import cohort4_signal_data as timing_source
import heartbeat_features as features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/heartbeat/features'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    names = ['extract_cohort4_heartbeat.py', 'heartbeat_features.py', 'process.py',
             'cohort4_signal_data.py', 'marker_context.py', 'cohort4_protocol.json']
    return hashlib.sha256(b''.join((ROOT / name).read_bytes() for name in names)).hexdigest()


LOADED_SIGNATURE = signature()


def stamp(pid):
    raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
    return {'source': signature(), 'participant_id': pid, 'raw_size': raw.stat().st_size,
            'raw_mtime': raw.stat().st_mtime_ns,
            'metadata_sha256': sha(raw.with_name(f'{pid}_day-1_metadata.json')),
            'record_map_sha256': sha(raw.with_suffix('.record_map')),
            'libraries': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'mne', 'pyedflib']}}


def indices(stream):
    return stream.get('channel_indices') or list(range(stream['channel_ranges'][0], stream['channel_ranges'][1] + 1))


def shared_clock(reader, record_map):
    streams = record_map['stream_map']['0']
    eeg = streams['eeg']
    ecg = next(value for key, value in streams.items() if key.lower() == 'ecg')
    a, b = eeg['correction'], ecg['correction']
    assert a['Manufacturer'] == b['Manufacturer'] == 'ANTNeuro'
    assert a['SamplingFrequency'] == b['SamplingFrequency']
    assert a['EffectiveSamplingFrequency'] == b['EffectiveSamplingFrequency']
    assert a.get('OnsetSeconds', 0) == b.get('OnsetSeconds', 0) == 0
    ix, cx = indices(eeg), indices(ecg)
    assert len(cx) == 1
    fs = reader.getSampleFrequency(ix[0])
    assert all(reader.getSampleFrequency(i) == fs for i in ix + cx)
    assert all(reader.getNSamples()[i] == reader.getNSamples()[ix[0]] for i in ix + cx)
    n = min(int(reader.getNSamples()[ix[0]]), int(record_map.get('TotalSamples', reader.getNSamples()[ix[0]])))
    return ix, cx[0], fs, n


def extract(ids):
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids']
    assert ids and set(ids).issubset(plan['development_ids']) and set(ids).isdisjoint(forbidden)
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        assert signature() == LOADED_SIGNATURE
        cache = OUT / f'{pid}.npz'
        current = stamp(pid)
        assert current['metadata_sha256'] == plan['metadata_sha256'][pid]
        if cache.exists() and cache.with_suffix('.json').exists():
            old = json.loads(cache.with_suffix('.json').read_text())
            if all(old.get(k) == v for k, v in current.items()) and old['cache_sha256'] == sha(cache):
                continue
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        mapping = json.loads(raw.with_suffix('.record_map').read_text())
        timing = timing_source.recorded_timing(pid)
        rows, waveforms, ecg_waveforms, durations = [], [], [], []
        with pyedflib.EdfReader(str(raw)) as reader:
            ix, cx, fs, total = shared_clock(reader, mapping)
            names = [reader.getLabel(i) for i in ix]
            assert all(reader.getPhysicalDimension(i) in ['uV', 'µV'] for i in ix)
            assert reader.getPhysicalDimension(cx) == 'mV'
            eeg = mne.io.read_raw_bdf(raw, preload=False, include=names, verbose='ERROR')
            assert eeg.info['sfreq'] == fs
            np.testing.assert_allclose(eeg.get_data(picks=[names[0]], start=0, stop=100, units='uV')[0],
                                       reader.readSignal(ix[0], 0, 100), rtol=0, atol=1e-7)
            for event in timing.itertuples():
                duration = 0.
                x, c = np.empty((len(names), 0)), np.array([])
                if pd.notna(event.raw_start_s) and pd.notna(event.raw_end_s):
                    first = round(event.raw_start_s * fs)
                    stop = min(first + round(10 * fs), int(np.floor((event.raw_end_s - .05) * fs)), total)
                    duration = (stop - first) / fs
                    assert stop / fs <= event.raw_end_s - .05 + 1e-9
                    if duration >= 6:
                        x = eeg.get_data(picks=names, start=first, stop=stop, units='uV')
                        c = reader.readSignal(cx, first, stop - first)
                row, waveform, ecg_waveform = features.extract(x, c, names, fs, duration)
                rows.append([row[name] for name in features.FEATURES])
                waveforms.append(waveform)
                ecg_waveforms.append(ecg_waveform)
                durations.append(duration)
            eeg.close()
        assert signature() == LOADED_SIGNATURE
        temporary = OUT / f'{pid}.tmp.npz'
        np.savez_compressed(temporary, marker=timing.start_marker.to_numpy(dtype=int),
                            start_s=timing.raw_start_s.to_numpy(), end_s=timing.raw_end_s.to_numpy(),
                            duration_s=np.asarray(durations), feature_names=np.asarray(features.FEATURES),
                            values=np.asarray(rows), waveform=np.asarray(waveforms), ecg_waveform=np.asarray(ecg_waveforms),
                            times=features.TIMES)
        temporary.replace(cache)
        current.update(cache_sha256=sha(cache), events=len(timing),
                       finite_eeg_rows=int(np.isfinite(np.asarray(rows)[:, :48]).any(axis=1).sum()),
                       scope='Development only; matched true/half-cycle-shift beat/channel masks; shared-clock export; no labels read')
        cache.with_suffix('.json').write_text(json.dumps(current, indent=2))
        print('QRS-locked EEG', pid, 'finite EEG rows', current['finite_eeg_rows'], '/', len(timing), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persons', nargs='*')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        extract(args.persons or json.loads((ROOT / 'cohort4_protocol.json').read_text())['development_ids'])
