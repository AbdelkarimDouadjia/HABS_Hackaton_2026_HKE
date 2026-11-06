"""Frozen published CNN14 on private, verified assigned-stimulus waveforms."""
import importlib.util
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_panns_feasibility'
WEIGHTS_SHA = '0dc499e40e9761ef5ea061ffc77697697f277f6a960894903df3ada000e34b31'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2 ** 20), b''):
            value.update(block)
    return value.hexdigest()


def load_model():
    path = OUT / 'weights/Cnn14_mAP=0.431.pth'
    assets = json.loads((OUT / 'asset_manifest.json').read_text())
    assert assets['sha256'] == WEIGHTS_SHA == sha(path)
    spec = importlib.util.spec_from_file_location('panns_cnn14_vendor', OUT / 'vendor/panns_cnn14_vendor.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    torch.manual_seed(20261111)
    encoder = module.Cnn14(sample_rate=32000, window_size=1024, hop_size=320,
        mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert set(checkpoint) == {'iteration', 'model'} and isinstance(checkpoint['iteration'], int)
    encoder.load_state_dict(checkpoint['model'], strict=True)
    copied = encoder.state_dict()
    assert set(copied) == set(checkpoint['model'])
    assert all(torch.equal(copied[name], value) for name, value in checkpoint['model'].items())
    encoder.eval().requires_grad_(False)
    assert not any(module.training for module in encoder.modules())
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    return encoder


def resample(values):
    values = np.asarray(values)
    if values.ndim != 1 or not 48000 <= len(values) <= 480000 or not np.isfinite(values).all():
        raise ValueError('One to ten finite seconds of the verified48k mono waveform required')
    # Keep original amplitude and time origin; never peak-normalize or remove silence.
    result = resample_poly(values.astype(np.float64), 2, 3, window=('kaiser', 5.), padtype='constant').astype('float32')
    assert len(result) == (len(values) * 2 + 2) // 3 and np.isfinite(result).all()
    return result


def encode(encoder, values):
    if encoder.training or any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError('An eval-mode, fully frozen encoder is required')
    values = resample(values)
    saved = []
    hook = encoder.conv_block6.register_forward_hook(lambda module, args, output: saved.append(output.detach()))
    try:
        with torch.inference_mode():
            result = encoder(torch.from_numpy(values[None]))
            assert len(saved) == 1
            latent = saved[0].mean(dim=3)
            global_replay = F.relu(encoder.fc1(latent.max(dim=2).values + latent.mean(dim=2)))
            torch.testing.assert_close(global_replay, result['embedding'], rtol=0, atol=1e-5)
            phase = np.minimum(np.arange(latent.shape[2]) * 5 // latent.shape[2], 4)
            sequence = []
            for k in range(5):
                selected = latent[:, :, phase == k]
                assert selected.shape[2] > 0
                sequence.append(F.relu(encoder.fc1(selected.max(dim=2).values + selected.mean(dim=2))))
            sequence = torch.stack(sequence, dim=1)
            phase_tags = torch.sigmoid(encoder.fc_audioset(sequence))
            output = {'mean': result['embedding'][0].numpy().copy(),
                'sequence': sequence[0].reshape(-1).numpy().copy(),
                'tags': result['clipwise_output'][0].numpy().copy(),
                'phase_tags': phase_tags[0].reshape(-1).numpy().copy()}
    finally:
        hook.remove()
    for name, shape in [('mean', (2048,)), ('sequence', (10240,)), ('tags', (527,)), ('phase_tags', (2635,))]:
        assert output[name].shape == shape and np.isfinite(output[name]).all()
    assert np.all((output['tags'] >= 0) & (output['tags'] <= 1))
    return output
