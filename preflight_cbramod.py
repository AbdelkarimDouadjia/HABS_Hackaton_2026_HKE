"""Outcome-free official CBraMod probe on the first five P323 development windows."""
import hashlib
import json
from pathlib import Path
import subprocess

import mne
import numpy as np
import pandas as pd
import torch

import cbramod_features as features

ROOT = features.ROOT
OUT = ROOT / 'out/cbramod_feasibility'


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registry_path = ROOT / 'out/research_holdouts_v5.json'
    registry = json.loads(registry_path.read_text())
    assert 'P323' in registry['cohort4_allowed_development_ids']
    protected = set(registry['additional_unscored_candidate_ids'])
    for key, values in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            protected.update(values)
    assert 'P323' not in protected
    trial_path = ROOT / 'out/cohort4/prestimulus/development_trials.csv'
    columns = ['participant_id', 'start_marker', 'start_s']
    trials = pd.read_csv(trial_path, usecols=columns)
    assert set(trials.participant_id) == set(registry['cohort4_allowed_development_ids'])
    trials = trials.loc[trials.participant_id.eq('P323')].sort_values(['start_s', 'start_marker']).head(5)
    assert len(trials) == 5
    path = ROOT / 'sample/PREPROCESSED/P323/P323_day-1_task-emotion-video_multimodal.bdf'
    mapping_path = path.with_suffix('.record_map')
    mapping = json.loads(mapping_path.read_text())['stream_map']['0']['eeg']
    names = [item['name'] for item in mapping['correction']['Channels']]
    assert names == features.CHANNELS
    source = {**features.hashes(), 'preflight_cbramod.py': features.sha(Path(__file__)),
        'test_cbramod_features.py': features.sha(ROOT / 'test_cbramod_features.py'),
        str(trial_path.relative_to(ROOT)): features.sha(trial_path),
        str(registry_path.relative_to(ROOT)): features.sha(registry_path),
        str(mapping_path.relative_to(ROOT)): features.sha(mapping_path)}
    frozen = dict(source)
    model, info = features.load_model()
    raw = mne.io.read_raw_bdf(path, preload=False, include=features.CHANNELS, verbose='ERROR')
    assert raw.ch_names == features.CHANNELS
    # The core environment supplies the independent reader; encoder dependencies stay isolated.
    reader_code = """
import importlib.metadata,json,sys,pyedflib
with pyedflib.EdfReader(sys.argv[1]) as reader:
    channel=reader.getSignalLabels().index('Fp1')
    fs=reader.getSampleFrequency(channel)
    unit=reader.getPhysicalDimension(channel)
    scale={'uV':1.,'\u00b5V':1.,'\u03bcV':1.,'mV':1000.,'V':1e6}[unit]
    starts=[round(t*fs) for t in json.loads(sys.argv[2])]
    data=[(reader.readSignal(channel,start=first,n=32)*scale).tolist() for first in starts]
print(json.dumps({'fs':fs,'starts':starts,'data':data,'pyedflib_version':importlib.metadata.version('pyedflib')}))
"""
    native = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), '-c', reader_code,
        str(path), json.dumps(trials.start_s.tolist())], check=True, capture_output=True, text=True)
    native = json.loads(native.stdout)
    assert native['fs'] == raw.info['sfreq'] and len(native['data']) == 5
    for row, offset, expected in zip(trials.itertuples(index=False), native['starts'], native['data']):
        first, _ = features.bounds(row.start_s, native['fs'], raw.n_times)
        assert first == offset
        observed = raw.get_data(picks=[features.CHANNELS[0]], start=first, stop=first + 32, units='uV')[0]
        np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-6)
    windows, quality, markers = [], [], []
    for row in trials.itertuples(index=False):
        signal, fraction = features.read_window(raw, row.start_s)
        windows.append(signal)
        quality.append(float(fraction))
        markers.append(int(row.start_marker))
    raw.close()
    windows = np.stack(windows)
    quality = np.asarray(quality)
    present = quality > 0
    assert present.any(), 'No usable EEG among the predeclared first five windows; inspect input quality before extraction'
    result = np.full((5, 600), np.nan, dtype=np.float32)
    result[present] = features.encode(model, windows[present])
    singles = np.concatenate([features.encode(model, row[None]) for row in windows[present]])
    np.testing.assert_allclose(result[present], singles, rtol=1e-5, atol=1e-5)
    repeated = features.encode(model, windows[present])
    np.testing.assert_array_equal(result[present], repeated)
    checkpoint = torch.load(OUT / 'weights/pretrained_weights.pth', map_location='cpu', weights_only=True)
    for name, value in model.state_dict().items():
        assert torch.equal(value, checkpoint[name]), name
    assert features.hashes() == {key: value for key, value in frozen.items() if key in features.hashes()}
    assert features.sha(Path(__file__)) == frozen['preflight_cbramod.py']
    assert features.sha(path.with_suffix('.record_map')) == frozen[str(mapping_path.relative_to(ROOT))]
    np.savez_compressed(OUT / 'real_P323_probe.npz', features=result, quality=quality,
        marker=np.asarray(markers), start_s=trials.start_s.to_numpy())
    proof = {'passed': True, 'scope': 'First five chronological P323 development windows; EEG-only input feasibility, no arousal or other outcome column read or scored.',
        'source_hashes': source, 'model': info, 'raw_sha256': features.sha(path),
        'raw_size': path.stat().st_size, 'raw_mtime_ns': path.stat().st_mtime_ns,
        'windows': 5, 'usable_windows': int(present.sum()), 'quality': quality.tolist(),
        'markers': markers, 'features_shape': list(result.shape),
        'first_channel_physical_scaling_matches_pyedflib': True,
        'independent_reader': {'environment': '.venv', 'pyedflib_version': native['pyedflib_version']},
        'single_batch_parity_within_1e_minus5': True, 'deterministic_repeated_features': True,
        'all_remaining_encoder_tensors_unchanged': True,
        'probe_sha256': features.sha(OUT / 'real_P323_probe.npz'),
        'target_columns_read': [], 'performance_evaluated': False,
        'limits': 'A valid forward pass does not establish predictive gain or emotion-specific physiological decoding.'}
    (OUT / 'real_preflight.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps({key: value for key, value in proof.items() if key not in ['source_hashes', 'model']}, indent=2))


if __name__ == '__main__':
    main()
