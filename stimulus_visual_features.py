"""Frozen pixel-only stimulus features; aggregate ratings and identifiers are not inputs."""
import csv
from functools import lru_cache
import gc
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_clip_feasibility'
REVISION = '3fea05994e17494a4da6b1d50ad7b7e8d4cdb096'
METADATA_COLUMNS = {'video', 'path', 'duration_s', 'width', 'height', 'fps', 'size_bytes', 'sha256'}
MEAN = np.array([.48145466, .4578275, .40821073], dtype=np.float32)
STD = np.array([.26862954, .26130258, .27577711], dtype=np.float32)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(path):
    # Inspect the header before loading rows; the original release index contains target averages.
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if set(next(reader)) != METADATA_COLUMNS:
            raise ValueError('Use only the explicitly sanitized metadata-only stimulus manifest')
    with Path(path).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len({row['video'].casefold() for row in rows}) == len(rows)
    for row in rows:
        target = PurePosixPath(row['path'])
        assert not target.is_absolute() and '..' not in target.parts and target.parts[0] == 'videos'
        assert target.name.casefold() == row['video'].casefold() and target.suffix.lower() == '.mp4'
        assert re.fullmatch('[a-f0-9]{64}', row['sha256'])
        assert math.isfinite(float(row['duration_s'])) and float(row['duration_s']) > 0
    return rows


def sample_times(duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Positive finite asset duration required')
    return (np.arange(5, dtype=float) + .5) * min(duration, 10.) / 5


def preprocess(image):
    image = image.convert('RGB')
    width, height = image.size
    if width <= height:
        size = (224, int(224 * height / width))
    else:
        size = (int(224 * width / height), 224)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = int(round((size[0] - 224) / 2)), int(round((size[1] - 224) / 2))
    image = image.crop((left, top, left + 224, top + 224))
    pixels = np.asarray(image, dtype=np.float32) / 255.
    return np.ascontiguousarray(((pixels - MEAN) / STD).transpose(2, 0, 1))


def load_model():
    import torch
    manifest = json.loads((OUT / 'source_manifest.json').read_text())
    assets = json.loads((OUT / 'asset_verification.json').read_text())
    weights, source = OUT / 'weights/ViT-B-32.pt', OUT / 'vendor/clip/model.py'
    assert assets['passed'] and sha(weights) == manifest['selected_model']['sha256'] == assets['vision_weights_sha256']
    assert sha(source) == manifest['files']['clip/model.py']['sha256']
    specification = importlib.util.spec_from_file_location('habs_clip_visual_vendor', source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    # This TorchScript archive is the official checksum-verified public OpenAI artifact.
    archive = torch.jit.load(str(weights), map_location='cpu').eval()
    state = {name[len('visual.'):]: value.detach().clone() for name, value in archive.state_dict().items() if name.startswith('visual.')}
    del archive
    gc.collect()
    width, patch = state['conv1.weight'].shape[0], state['conv1.weight'].shape[-1]
    grid = round(math.sqrt(state['positional_embedding'].shape[0] - 1))
    layers = len({name.split('.')[2] for name in state if name.startswith('transformer.resblocks.')})
    output = state['proj'].shape[1]
    assert (width, patch, grid, layers, output) == (768, 32, 7, 12, 512)
    model = module.VisionTransformer(grid * patch, patch, width, layers, width // 64, output).float()
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name].to(value.dtype))
    tensors, parameters = len(state), sum(p.numel() for p in model.parameters())
    del state
    gc.collect()
    model.eval().requires_grad_(False)
    return model, {'code_revision': manifest['revision'], 'weights_sha256': assets['vision_weights_sha256'],
        'visual_tensors_verified': tensors, 'visual_parameters': parameters, 'resolution': 224, 'embedding_dimension': 512,
        'dtype': 'CPUfloat32', 'text_encoder_used': False,
        'libraries': {name: importlib.metadata.version(name) for name in ['torch', 'numpy', 'Pillow']}}


def decode_frames(path, times):
    assets = json.loads((OUT / 'asset_verification.json').read_text())
    binary = OUT / 'decoder/ffmpeg.exe'
    assert sha(binary) == assets['decoder_binary_sha256']
    images = []
    for time in times:
        command = [str(binary.resolve()), '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-ss', f'{float(time):.9f}', '-i', str(Path(path).resolve()), '-an', '-sn', '-dn',
            '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', 'pipe:1']
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
        with Image.open(io.BytesIO(result.stdout)) as image:
            images.append(image.convert('RGB'))
    return images


def encode(model, images):
    import torch
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    values = np.stack([preprocess(image) for image in images])
    assert values.shape[1:] == (3, 224, 224) and np.isfinite(values).all()
    with torch.inference_mode():
        result = model(torch.from_numpy(values))
        norm = result.norm(dim=1, keepdim=True)
        assert torch.isfinite(result).all() and torch.all(norm > 1e-8)
        result = result / norm
    return result.cpu().numpy()


def duration_from_header(text):
    match = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', text)
    if match is None:
        raise ValueError('The decoder did not report a finite media duration')
    hours, minutes, seconds = int(match[1]), int(match[2]), float(match[3])
    value = 3600 * hours + 60 * minutes + seconds
    if minutes >= 60 or seconds >= 60 or value <= 0:
        raise ValueError('Invalid media duration')
    return value


def inspect_duration(path):
    assets = json.loads((OUT / 'asset_verification.json').read_text())
    binary = OUT / 'decoder/ffmpeg.exe'
    assert sha(binary) == assets['decoder_binary_sha256']
    result = subprocess.run([str(binary.resolve()), '-hide_banner', '-nostdin', '-i', str(Path(path).resolve())],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    return duration_from_header(result.stderr)
