"""Pinned official CBraMod checkpoint feasibility; synthetic inputs only, no labels."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cbramod_feasibility'
CODE_REVISION = 'b9e961003214326972c567eff390e75b0287e32a'
MODEL_REVISION = '500543c7e30bda1b22bfd51a49301b238dee21fd'
BLOBS = {'models/cbramod.py': '8a52c243651c5e7df31e6e9017a57811f74db496',
    'models/criss_cross_transformer.py': '8f76374c54d0e60bebd75ba42c0de389bd56d91d',
    'LICENSE': '9beec2dc0a2e6a248ef65c65089006ddcb2c573b',
    'README.md': 'de815f724772ff4c8fb4c7f8b0b93cefbd5c8258',
    'preprocessing/preprocessing_faced.py': '358ef4a9307f593e8e7e8fdb03de83a141e629db'}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261110)
    vendor, files = OUT / 'vendor', {}
    for name, expected in BLOBS.items():
        raw = (vendor / name).read_bytes()
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == expected
        files[name] = {'git_blob_sha1': expected, 'sha256': hashlib.sha256(raw).hexdigest()}
    assert (vendor / 'models/__init__.py').read_bytes() == b''
    assert 'models' not in sys.modules
    sys.path.insert(0, str(vendor))
    from models.cbramod import CBraMod
    checkpoint = OUT / 'weights/pretrained_weights.pth'
    tensors = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert isinstance(tensors, dict) and all(isinstance(value, torch.Tensor) for value in tensors.values())
    model = CBraMod()
    model.load_state_dict(tensors, strict=True)
    state = model.state_dict()
    assert set(state) == set(tensors)
    for name, tensor in tensors.items():
        assert torch.equal(state[name].cpu(), tensor), name
    parameters = sum(parameter.numel() for parameter in model.parameters())
    # The verified reconstruction head is removed only after strict loading/parity.
    model.proj_out = torch.nn.Identity()
    model.eval().requires_grad_(False)
    x = torch.randn(2, 62, 10, 200) * .1
    durations = []
    with torch.inference_mode():
        expected = model(x)
        assert expected.shape == (2, 62, 10, 200) and torch.isfinite(expected).all()
        repeated = model(x)
        assert torch.equal(expected, repeated)
        singles = torch.cat([model(row[None]) for row in x])
        np.testing.assert_allclose(expected.numpy(), singles.numpy(), rtol=1e-5, atol=1e-5)
        changed = x.clone()
        changed[:, 0, 0, :] += .2
        changed_features = model(changed)
        assert not torch.equal(expected, changed_features)
        for _ in range(3):
            start = time.perf_counter()
            model(x)
            durations.append(time.perf_counter() - start)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    result = {'passed': True, 'scope': 'Synthetic CPU forward feasibility only; no HABS signal or outcome read, no feature extraction or trained readout.',
        'source_repository': 'https://github.com/wjq-learning/CBraMod', 'code_revision': CODE_REVISION,
        'model_repository': 'weighting666/CBraMod', 'model_revision': MODEL_REVISION,
        'code_license': 'MIT; original LICENSE retained', 'weight_license': 'Apache-2.0 per pinned model-card metadata',
        'source_files': files, 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'checkpoint_size_bytes': checkpoint.stat().st_size, 'checkpoint_tensors_verified': len(tensors),
        'parameters_including_verified_reconstruction_head': parameters,
        'batch_shape': list(x.shape), 'feature_tensor_shape': list(expected.shape),
        'deterministic_repeats': True, 'single_batch_parity_within_1e5_absolute_and_relative': True,
        'input_perturbation_changes_features': True, 'all_parameters_frozen': True,
        'median_seconds_per_two_windows': float(np.median(durations)),
        'environment': {name: importlib.metadata.version(name) for name in ['torch', 'numpy']},
        'benchmark_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limits': 'No predictive-performance claim. Emotion classification results from the paper do not establish arousal-regression transfer.'}
    (OUT / 'synthetic_feasibility.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != 'source_files'}, indent=2))


if __name__ == '__main__':
    main()
