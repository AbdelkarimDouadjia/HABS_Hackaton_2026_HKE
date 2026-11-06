"""Assigned-stimulus acoustics; no participant outcomes or filename covariates."""
import json
import re
import subprocess

import numpy as np
from scipy import signal

import stimulus_visual_features as visual

SAMPLE_RATE = 48000
MELS = 64
SCALARS = ['rms_dbfs', 'zero_crossing_rate', 'centroid_hz', 'bandwidth_hz',
    'rolloff85_hz', 'spectral_flatness', 'spectral_entropy', 'positive_logmel_flux']
NAMES = [f'logmel{i:02d}_mean' for i in range(MELS)] + [f'logmel{i:02d}_std' for i in range(MELS)] + SCALARS


def decoder():
    assets = json.loads((visual.OUT / 'asset_verification.json').read_text())
    path = visual.OUT / 'decoder/ffmpeg.exe'
    assert visual.sha(path) == assets['decoder_binary_sha256']
    return path.resolve()


def inspect(path):
    result = subprocess.run([str(decoder()), '-hide_banner', '-nostdin', '-i', str(path)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    return {'duration_s': visual.duration_from_header(result.stderr),
        'has_audio': bool(re.search(r'^\s*Stream[^\n]*Audio:', result.stderr, re.MULTILINE))}


def decode(path, duration_s):
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError('Positive finite asset duration required')
    count = int(round(min(float(duration_s), 10.) * SAMPLE_RATE))
    # Respect stream timestamps, including leading/trailing silence in the video timeline.
    filters = f'aresample={SAMPLE_RATE}:async=1:first_pts=0,apad=whole_len={count}'
    command = [str(decoder()), '-hide_banner', '-loglevel', 'error', '-nostdin', '-threads', '1',
        '-i', str(path), '-map', '0:a:0', '-vn', '-sn', '-dn', '-af', filters, '-t', f'{count / SAMPLE_RATE:.9f}',
        '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1']
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
    values = np.frombuffer(result.stdout, dtype='<f4').copy()
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError('Decoder did not provide the complete finite video-aligned mono window')
    return values


def mel_filters(frequencies):
    frequencies = np.asarray(frequencies, dtype=float)
    low, high = 2595 * np.log10(1 + np.array([20., 20000.]) / 700)
    edges = 700 * (10 ** (np.linspace(low, high, MELS + 2) / 2595) - 1)
    rise = (frequencies[None, :] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    fall = (edges[2:, None] - frequencies[None, :]) / (edges[2:] - edges[1:-1])[:, None]
    filters = np.maximum(0., np.minimum(rise, fall))
    assert np.all(filters.sum(axis=1) > 0)
    return filters / filters.sum(axis=1, keepdims=True)


def features(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not SAMPLE_RATE <= len(values) <= 10 * SAMPLE_RATE or not np.isfinite(values).all():
        raise ValueError('One to ten finite seconds of48kHzmono audio required')
    frequencies, times, transform = signal.stft(values, fs=SAMPLE_RATE, window='hann', nperseg=1200,
        noverlap=720, nfft=2048, boundary=None, padded=False, scaling='spectrum')
    power = abs(transform) ** 2
    logmel = 10 * np.log10(np.maximum(mel_filters(frequencies) @ power, 1e-12))
    windows = np.lib.stride_tricks.sliding_window_view(values, 1200)[::480]
    assert len(windows) == len(times)
    total = power.sum(axis=0)
    normalized = power / np.maximum(total, 1e-20)
    centroid = frequencies @ normalized
    bandwidth = np.sqrt(np.sum(normalized * (frequencies[:, None] - centroid) ** 2, axis=0))
    rolloff = frequencies[np.minimum((np.cumsum(power, axis=0) < .85 * total).sum(axis=0), len(frequencies) - 1)]
    rolloff[total <= 1e-20] = 0.
    flatness = np.exp(np.log(np.maximum(power, 1e-20)).mean(axis=0)) / np.maximum(power.mean(axis=0), 1e-20)
    entropy = -np.sum(normalized * np.log(np.maximum(normalized, 1e-20)), axis=0) / np.log(len(frequencies))
    flux = np.r_[0., np.maximum(np.diff(logmel, axis=1), 0.).mean(axis=0)]
    scalars = np.column_stack([10 * np.log10(np.maximum(np.mean(windows * windows, axis=1), 1e-12)),
        np.mean(windows[:, 1:] * windows[:, :-1] < 0, axis=1), centroid, bandwidth, rolloff, flatness, entropy, flux])
    def summarize(ix):
        return np.r_[logmel[:, ix].mean(axis=1), logmel[:, ix].std(axis=1), scalars[ix].mean(axis=0)]
    mean = summarize(np.ones(len(times), dtype=bool))
    phases = np.minimum((times / (len(values) / SAMPLE_RATE) * 5).astype(int), 4)
    sequence = np.concatenate([summarize(phases == phase) for phase in range(5)])
    assert mean.shape == (136,) and sequence.shape == (680,)
    assert np.isfinite(mean).all() and np.isfinite(sequence).all()
    return {'mean': mean, 'sequence': sequence}
