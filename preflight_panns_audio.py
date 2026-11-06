"""Three preselected input-only waveform replays; no participant outcomes."""
import importlib.metadata
import json
import platform
import time

import numpy as np
import torch

import panns_audio_features as m


def main():
    torch.set_num_threads(1)
    started = time.monotonic()
    encoder = m.load_model()
    asset_sha = m.sha(m.OUT / 'weights/Cnn14_mAP=0.431.pth')
    source = m.ROOT / 'out/stimulus_audio_feasibility/probe_waveforms48k.npz'
    assert m.sha(source) == '9b22f8c55094830f79602e9a1043b6d3eef20251b0499b0a867c8cc4dd8c8f2e'
    with np.load(source, allow_pickle=False) as saved:
        names, waves = saved['video'].astype(str), saved['waveform'].copy()
    assert len(names) == 3
    vectors, records = [], []
    for name, wave in zip(names, waves):
        tick = time.monotonic()
        first = m.encode(encoder, wave)
        repeated = m.encode(encoder, wave)
        for key in first:
            np.testing.assert_array_equal(first[key], repeated[key])
        down = m.resample(wave)
        with torch.inference_mode():
            actual = encoder.logmel_extractor(encoder.spectrogram_extractor(torch.from_numpy(down[None]))).numpy()[0, 0]
        # Separate FFT implementation; the learned/public filter bank remains unchanged.
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(down.astype(float), 512, mode='reflect'), 1024)[::320]
        window = .5 - .5 * np.cos(2 * np.pi * np.arange(1024) / 1024)
        power = abs(np.fft.rfft(frames * window, axis=1)) ** 2
        expected = 10 * np.log10(np.maximum(power @ encoder.logmel_extractor.melW.detach().numpy(), 1e-10))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=.01)
        records.append({'video': str(name), 'seconds': time.monotonic() - tick,
            'global_embedding_norm': float(np.linalg.norm(first['mean'])),
            'maximum_independent_fft_db_error': float(np.max(abs(actual - expected))),
            'all_four_vectors_exactly_repeatable': True})
        vectors.append(first)
        print('PANNs input preflight', name, round(time.monotonic() - tick, 1), 'seconds', flush=True)
    assert m.sha(m.OUT / 'weights/Cnn14_mAP=0.431.pth') == asset_sha
    cache = m.OUT / 'probe_features.npz'
    if cache.exists():
        raise FileExistsError('Preserve the original engineering probe')
    np.savez_compressed(cache, video=names, **{key: np.stack([v[key] for v in vectors]) for key in vectors[0]})
    sources = ['panns_frontend.py', 'panns_audio_features.py', 'test_panns_audio_features.py', 'preflight_panns_audio.py',
        'out/stimulus_panns_feasibility/asset_manifest.json', 'out/stimulus_panns_feasibility/vendor/panns_cnn14_vendor.py',
        'out/stimulus_panns_feasibility/vendor/selection_verification.json']
    report = {'passed': True, 'environment': {'python': platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'torch']}},
        'source_hashes': {name: m.sha(m.ROOT / name) for name in sources},
        'checkpoint_sha256': asset_sha, 'all_checkpoint_tensors_strictly_copied_and_equal': True,
        'checkpoint_tensors': len(encoder.state_dict()), 'parameters': sum(p.numel() for p in encoder.parameters()),
        'frozen_eval_CPU': True, 'input_waveform_cache_sha256': m.sha(source), 'records': records,
        'dimensions': {'mean': 2048, 'sequence': 10240, 'tags': 527, 'phase_tags': 2635},
        'global_pooling_exactly_replayed': True, 'probe_cache_sha256': m.sha(cache),
        'seconds': time.monotonic() - started, 'participant_outcome_columns_read': [],
        'predictive_performance_computed': False,
        'scope': 'Engineering probe on the same preselected three assigned-stimulus clips only; no arousal claim.'}
    with (m.OUT / 'real_preflight.json').open('x') as file:
        json.dump(report, file, indent=2)
    print(json.dumps({key: report[key] for key in ['passed', 'checkpoint_tensors', 'parameters', 'dimensions', 'seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
