"""Fixed global and regional CBraMod summaries; no target-dependent pooling."""
import hashlib
from pathlib import Path

import numpy as np

import cbramod_features as global_features

# Same regional definitions as the frozen original EEG baseline.
REGIONS = [set('Fp1 Fp2 AF3 AF4 F3 Fz F4 F7 F8'.split()),
    set('FC1 FC2 C3 Cz C4 CP1 CP2'.split()),
    set('P3 Pz P4 PO3 POz PO4 O1 Oz O2'.split())]


def hashes():
    root = global_features.ROOT
    return {**global_features.hashes(), **{name: global_features.sha(root / name)
        for name in ['cbramod_regional_features.py', 'process.py']}}


def pool_features(tokens):
    tokens = np.asarray(tokens)
    result = [global_features.pool_features(tokens)]
    for region in REGIONS:
        selected = [i for i, name in enumerate(global_features.CHANNELS) if name in region]
        assert selected
        temporal = tokens[:, selected].mean(axis=1, dtype=np.float64)
        result.append(np.concatenate([temporal.mean(axis=1), temporal.std(axis=1, ddof=0),
            temporal[:, -3:].mean(axis=1) - temporal[:, :3].mean(axis=1)], axis=1).astype(np.float32))
    result = np.concatenate(result, axis=1)
    assert result.shape == (len(tokens), 2400) and np.isfinite(result).all()
    return result


def encode(model, windows):
    import torch
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1:] != (62, 2000) or not np.isfinite(windows).all():
        raise ValueError('Finite batch x62 x2000 normalized EEG windows required')
    assert not model.training and all(not parameter.requires_grad for parameter in model.parameters())
    with torch.inference_mode():
        tokens = model(torch.from_numpy(windows.reshape(-1, 62, 10, 200)))
    return pool_features(tokens.cpu().numpy())
