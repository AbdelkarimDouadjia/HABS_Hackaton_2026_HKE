"""Extract label-free, measured-window EEG spectra and spectral-model parameters."""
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
import spectral_features as spectral

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/spectral/features'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature():
    names = ['extract_cohort4_spectra.py', 'spectral_features.py', 'process.py', 'cohort4_signal_data.py',
        'marker_context.py', 'cohort4_protocol.json', 'requirements-spectral.txt']
    return hashlib.sha256(b''.join((ROOT / name).read_bytes() for name in names)).hexdigest()


LOADED_SIGNATURE = signature()


def stamp(pid):
    raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
    return {'source': signature(), 'participant_id': pid, 'raw_size': raw.stat().st_size, 'raw_mtime': raw.stat().st_mtime_ns,
        'metadata_sha256': sha(raw.with_name(f'{pid}_day-1_metadata.json')), 'record_map_sha256': sha(raw.with_suffix('.record_map')),
        'libraries': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'mne', 'pyedflib', 'fooof']}}


def extract(ids):
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    assert ids and set(ids).issubset(plan['development_ids'])
    assert set(ids).isdisjoint(plan['reserved_test_ids'])
    assert set(ids).isdisjoint(registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids'])
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        assert signature() == LOADED_SIGNATURE
        cache = OUT / f'{pid}.npz'
        meta = cache.with_suffix('.json')
        current = stamp(pid)
        assert current['metadata_sha256'] == plan['metadata_sha256'][pid]
        if cache.exists() and meta.exists():
            old = json.loads(meta.read_text())
            if all(old.get(k) == v for k, v in current.items()) and old.get('cache_sha256') == sha(cache):
                continue
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        mapping = json.loads(raw.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        indices = mapping.get('channel_indices')
        if indices is None:
            indices = list(range(mapping['channel_ranges'][0], mapping['channel_ranges'][1] + 1))
        timing = timing_source.recorded_timing(pid)
        powers, parameters, fit_quality, eeg_quality, durations = [], [], [], [], []
        with pyedflib.EdfReader(str(raw)) as reader:
            labels = reader.getSignalLabels()
            names = [labels[i] for i in indices]
            fs = reader.getSampleFrequency(indices[0])
            assert fs > 0 and all(reader.getSampleFrequency(i) == fs for i in indices)
            n_master = min(int(reader.getNSamples()[indices[0]]), mapping.get('TotalSamples', int(reader.getNSamples()[indices[0]])))
            dimension = reader.getPhysicalDimension(indices[0])
            assert all(reader.getPhysicalDimension(i) == dimension for i in indices)
            factor = {'uV': 1, 'µV': 1, 'mV': 1000, 'V': 1e6}[dimension]
            eeg = mne.io.read_raw_bdf(raw, preload=False, include=names, verbose='ERROR')
            assert eeg.info['sfreq'] == fs
            np.testing.assert_allclose(eeg.get_data(picks=[names[0]], start=0, stop=100, units='uV')[0], reader.readSignal(indices[0], 0, 100) * factor, atol=1e-7)
            for trial in timing.itertuples():
                power = np.full((len(spectral.REGIONS), len(spectral.FREQUENCIES)), np.nan)
                quality = np.zeros(len(spectral.REGIONS))
                duration = 0.
                if pd.notna(trial.raw_start_s) and pd.notna(trial.raw_end_s):
                    first = round(trial.raw_start_s * fs)
                    stop = min(first + round(10 * fs), int(np.floor((trial.raw_end_s - .05) * fs)), int(n_master))
                    duration = (stop - first) / fs
                    assert stop / fs <= trial.raw_end_s - .05 + 1e-9 and stop <= n_master
                    if duration >= 6:
                        signal = eeg.get_data(picks=names, start=first, stop=stop, units='uV')
                        power, quality = spectral.regional_spectra(signal, names, fs, duration)
                fitted = [spectral.parameterize(region) for region in power]
                powers.append(power)
                parameters.append([p for p, _ in fitted])
                fit_quality.append([q for _, q in fitted])
                eeg_quality.append(quality)
                durations.append(duration)
            eeg.close()
        assert signature() == LOADED_SIGNATURE
        temporary = OUT / f'{pid}.tmp.npz'
        np.savez_compressed(temporary, marker=timing.start_marker.to_numpy(dtype=int),
            start_s=timing.raw_start_s.to_numpy(), end_s=timing.raw_end_s.to_numpy(), duration_s=np.asarray(durations),
            frequencies=spectral.FREQUENCIES, power=np.asarray(powers), parameters=np.asarray(parameters),
            fit_quality=np.asarray(fit_quality), eeg_quality=np.asarray(eeg_quality))
        temporary.replace(cache)
        current['cache_sha256'] = sha(cache)
        current['events'] = len(timing)
        current['finite_regional_fits'] = int(np.isfinite(np.asarray(parameters)[:, :, 1]).sum())
        current['scope'] = 'Preprocessed EEG only, first6..10 measured video seconds capped50ms before offset; no labels read; no globally estimated participant alpha frequency'
        meta.write_text(json.dumps(current, indent=2))
        print('Spectral decomposition', pid, 'events', len(timing), 'regional fits', current['finite_regional_fits'], '/', len(timing) * len(spectral.REGIONS), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persons', nargs='*')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        extract(args.persons or json.loads((ROOT / 'cohort4_protocol.json').read_text())['development_ids'])
