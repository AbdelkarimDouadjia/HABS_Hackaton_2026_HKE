"""Frozen official CBraMod EEG features with the existing HABS preprocessing."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

from eegfm_features import preprocess

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'out/cbramod_feasibility'
CHANNELS = ['Fp1', 'Fp2', 'F9', 'F7', 'F3', 'Fz', 'F4', 'F8', 'F10', 'FC5', 'FC1', 'FC2', 'FC6',
    'T7', 'C3', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'P9', 'P7', 'P3', 'Pz', 'P4', 'P8', 'P10',
    'O1', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F5', 'F1', 'F2', 'F6', 'FC3', 'FCz', 'FC4', 'C5',
    'C1', 'C2', 'C6', 'CP3', 'CP4', 'P5', 'P1', 'P2', 'P6', 'PO5', 'PO3', 'PO4', 'PO6', 'FT7',
    'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'POz']
WEIGHTS_SHA256 = '0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    names = ['cbramod_features.py', 'eegfm_features.py', 'benchmark_cbramod.py',
        'out/cbramod_feasibility/synthetic_feasibility.json', 'out/cbramod_feasibility/vendor/models/cbramod.py',
        'out/cbramod_feasibility/vendor/models/criss_cross_transformer.py',
        'out/cbramod_feasibility/vendor/models/__init__.py', 'out/cbramod_feasibility/vendor/LICENSE',
        'out/cbramod_feasibility/weights/README.md']
    return {name: sha(ROOT / name) for name in names}


def bounds(start_s, fs, n_samples):
    if not np.isfinite(start_s) or start_s < 0 or not np.isfinite(fs) or fs <= 0:
        raise ValueError('Nonnegative onset and positive sample rate required')
    first = round(start_s * fs)
    stop = first + round(10 * fs)
    if stop > n_samples:
        raise ValueError('Complete ten-second measured EEG window unavailable')
    return first, stop


def read_window(raw, start_s):
    fs = raw.info['sfreq']
    first, stop = bounds(start_s, fs, raw.n_times)
    present = [name for name in CHANNELS if name in raw.ch_names]
    signal = np.full((len(CHANNELS), stop - first), np.nan)
    if present:
        measured = raw.get_data(picks=present, start=first, stop=stop, units='uV')
        assert measured.shape == (len(present), stop - first)
        signal[[CHANNELS.index(name) for name in present]] = measured
    return preprocess(signal, fs)


def pool_features(tokens):
    tokens = np.asarray(tokens)
    if tokens.ndim != 4 or tokens.shape[1:] != (62, 10, 200) or not np.isfinite(tokens).all():
        raise ValueError('Finite batch x62channels x10patches x200features required')
    temporal = tokens.mean(axis=1, dtype=np.float64)
    mean = temporal.mean(axis=1)
    spread = temporal.std(axis=1, ddof=0)
    delta = temporal[:, -3:].mean(axis=1) - temporal[:, :3].mean(axis=1)
    result = np.concatenate([mean, spread, delta], axis=1).astype(np.float32)
    assert result.shape == (len(tokens), 600) and np.isfinite(result).all()
    return result


def load_model():
    import torch
    proof = json.loads((MODEL / 'synthetic_feasibility.json').read_text())
    assert proof['passed'] and proof['checkpoint_sha256'] == WEIGHTS_SHA256
    assert sha(MODEL / 'weights/pretrained_weights.pth') == WEIGHTS_SHA256
    vendor = MODEL / 'vendor'
    for name, expected in proof['source_files'].items():
        assert sha(vendor / name) == expected['sha256']
    if 'models' in sys.modules:
        assert Path(sys.modules['models'].__file__).resolve() == (vendor / 'models/__init__.py').resolve()
    else:
        sys.path.insert(0, str(vendor))
    from models.cbramod import CBraMod
    model = CBraMod()
    tensors = torch.load(MODEL / 'weights/pretrained_weights.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(tensors, strict=True)
    state = model.state_dict()
    assert len(state) == len(tensors) == 211
    for name, tensor in tensors.items():
        assert torch.equal(state[name], tensor), name
    model.proj_out = torch.nn.Identity()
    model.eval().requires_grad_(False)
    return model, {'repository': proof['model_repository'], 'revision': proof['model_revision'],
        'code_revision': proof['code_revision'], 'weights_sha256': WEIGHTS_SHA256,
        'tensors_verified': len(tensors), 'sample_rate': 200, 'channels': CHANNELS,
        'preprocessing': 'Exact frozen eegfm_features.preprocess: videoonly10s, nativeuV, .1..75Hz and50Hznotch,200Hz,uV/100,existingqualitygate.',
        'readout': '600 features: global tokenmean, temporalstd after channelmean, last3-first3 patchdifference. No reconstruction head.',
        'environment': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'scipy', 'mne']}}


def encode(model, windows):
    import torch
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1:] != (62, 2000) or not np.isfinite(windows).all():
        raise ValueError('Finite batch x62 x2000 normalized EEG windows required')
    assert not model.training and all(not parameter.requires_grad for parameter in model.parameters())
    with torch.inference_mode():
        tokens = model(torch.from_numpy(windows.reshape(-1, 62, 10, 200)))
    return pool_features(tokens.cpu().numpy())
