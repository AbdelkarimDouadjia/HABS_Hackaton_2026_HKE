"""Pixel-only frozen CLIP inputs for existing cohort-4 development videos."""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import shutil
import tempfile
import time

from huggingface_hub import hf_hub_download
import numpy as np

import stimulus_visual_features as feature

ROOT = feature.ROOT
OUT = ROOT / 'out/cohort4/stimulus_visual'
PROTOCOL = ROOT / 'stimulus_visual_protocol.json'
MANIFEST = ROOT / 'out/dataset_release_20261110/cohort4_development_stimuli.csv'


def hashes():
    names = ['stimulus_visual_features.py', 'extract_stimulus_visual.py', 'verify_stimulus_visual.py',
        'preflight_stimulus_visual.py', 'test_stimulus_visual_features.py',
        'out/stimulus_clip_feasibility/source_manifest.json', 'out/stimulus_clip_feasibility/asset_verification.json',
        'out/stimulus_clip_feasibility/real_preflight.json', 'out/stimulus_clip_feasibility/real_preflight.npz',
        'out/stimulus_clip_feasibility/unit_tests_duration_guard.log',
        'out/dataset_release_20261110/cohort4_development_stimuli.csv',
        'out/dataset_release_20261110/clip_file_metadata_sha256.json',
        'out/dataset_release_20261110/stimulus_index_sanitization.json',
        'out/dataset_release_20261110/recording_revision_comparison.json',
        'out/cohort4/cbramod/trial_manifest.csv', 'out/research_holdouts_v5.json']
    return {name: feature.sha(ROOT / name) for name in names}


def prepare():
    if PROTOCOL.exists():
        raise FileExistsError('Preserve the original input protocol')
    probe = json.loads((feature.OUT / 'real_preflight.json').read_text())
    assert probe['passed'] and not probe['predictive_performance_computed']
    for name, value in probe['source_hashes'].items():
        assert feature.sha(ROOT / name) == value
    assert feature.sha(feature.OUT / 'real_preflight.npz') == probe['probe_sha256']
    assert 'Ran 3 tests' in (feature.OUT / 'unit_tests_duration_guard.log').read_text()
    rows = feature.metadata(MANIFEST)
    assert len(rows) == 244 and len({r['sha256'] for r in rows}) == 244
    registry = json.loads((ROOT / 'out/research_holdouts_v5.json').read_text())
    with (ROOT / 'out/cohort4/cbramod/trial_manifest.csv').open(newline='', encoding='utf-8') as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) == 1427
    assert {r['participant_id'] for r in trials} == set(registry['cohort4_allowed_development_ids'])
    assert {r['video'].casefold() for r in trials} == {r['video'].casefold() for r in rows}
    published = json.loads((ROOT / 'out/dataset_release_20261110/clip_file_metadata_sha256.json').read_text())
    for row in rows:
        assert published[row['path']]['sha256'] == row['sha256']
        assert published[row['path']]['size'] == int(row['size_bytes'])
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {'source_hashes': hashes(), 'dataset_revision': feature.REVISION, 'development_ids': sorted(registry['cohort4_allowed_development_ids']),
        'trial_rows': 1427, 'unique_clips': 244, 'encoder': probe['model'],
        'features': 'Five L2-normalized512-dimensional frozen CLIP ViT-B/32 frame embeddings. Retain all5x512 values; no fitted pooling or HABS training at input extraction.',
        'sampling': 'Five fixed interval centers over min(actual decoder duration,10seconds). Index and decoded duration must agree within.05s. This is assigned-stimulus first10s, not established frame-perfect playback alignment.',
        'allowed_metadata': sorted(feature.METADATA_COLUMNS),
        'excluded': 'All aggregate ratings/valence/modal emotion/shares/trial counts/participant counts and personal outcome tables. Filenames and paths are join/download keys only, never model covariates.',
        'input_scope': 'Only244clips assigned to the existing32C4development IDs. All1427trials retained. All55closed and16protected participant outcome files remain untouched.',
        'storage': 'One checksum-verified source clip at a time in an explicitly owned temporary directory; delete only that verified directory. Retain embeddings and checksums only. No footage or frames published.',
        'independent_audit': 'All244 cache identities, published hashes, shapes, norms, times and pooled reconstruction. Replay first,last,and every12th sorted clip, plus engineering yoga probe; independently decode each replay and compare all5single-frame embeddings. All model parameters unchanged.',
        'target_columns_read': [], 'predictive_performance_computed': False,
        'limits': 'New input regime. Content-only performance must be established before physiological-fusion claims. External CLIP pretraining content overlap unknown. A separate predictive plan is required before CV.'}
    PROTOCOL.write_text(json.dumps(plan, indent=2))
    print('Frozen stimulus input protocol', feature.sha(PROTOCOL), flush=True)


def load():
    plan = json.loads(PROTOCOL.read_text())
    assert plan['source_hashes'] == hashes()
    rows = sorted(feature.metadata(MANIFEST), key=lambda r: r['video'].casefold())
    assert len(rows) == plan['unique_clips'] == 244
    return plan, rows


@contextmanager
def transient_clip(row, prefix):
    base = (OUT / 'temporary').resolve()
    base.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(base).free > int(row['size_bytes']) + 100_000_000
    temporary = tempfile.TemporaryDirectory(prefix=prefix, dir=base)
    folder = Path(temporary.name).resolve()
    assert folder.parent == base
    try:
        path = Path(hf_hub_download('HABSteam/multimodal-eeg-emotion', filename=row['path'],
            repo_type='dataset', revision=feature.REVISION, local_dir=str(folder), token=True)).resolve()
        assert path.is_relative_to(folder)
        assert path.stat().st_size == int(row['size_bytes']) and feature.sha(path) == row['sha256']
        yield path
    finally:
        assert Path(temporary.name).resolve().parent == base
        temporary.cleanup()


def cache_path(i):
    return OUT / 'clips' / f'{i:03d}.npz'


def stamp(row):
    return {'video': row['video'], 'path': row['path'], 'published_sha256': row['sha256'],
        'protocol_sha256': feature.sha(PROTOCOL)}


def extract():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, rows = load()
    model, info = feature.load_model()
    assert info == plan['encoder']
    (OUT / 'clips').mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        tick = time.monotonic()
        assert plan['source_hashes'] == hashes()
        path = cache_path(i)
        if path.exists():
            saved = json.loads(path.with_suffix('.json').read_text())
            assert all(saved[k] == v for k, v in stamp(row).items())
            assert feature.sha(path) == saved['cache_sha256']
            print('Verified existing clip', i + 1, '/', len(rows), flush=True)
            continue
        with transient_clip(row, 'extract_') as video:
            duration = feature.inspect_duration(video)
            assert abs(duration - float(row['duration_s'])) <= .05
            times = feature.sample_times(duration)
            images = feature.decode_frames(video, times)
            vectors = feature.encode(model, images)
            assert vectors.shape == (5, 512) and np.isfinite(vectors).all()
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1., rtol=0, atol=1e-6)
            np.savez_compressed(path, video=np.array(row['video']), frame_embeddings=vectors,
                frame_times_s=times, decoded_duration_s=np.array(duration))
        path.with_suffix('.json').write_text(json.dumps({**stamp(row), 'cache_sha256': feature.sha(path)}, indent=2))
        print('Extracted clip', i + 1, '/', len(rows), row['video'], 'seconds', round(time.monotonic() - tick, 1), flush=True)
    destination = OUT / 'features.npz'
    if destination.exists():
        raise FileExistsError('Preserve the complete feature array')
    values, times = [], []
    for i, row in enumerate(rows):
        with np.load(cache_path(i), allow_pickle=False) as cache:
            assert cache['video'].item() == row['video']
            values.append(cache['frame_embeddings']); times.append(cache['frame_times_s'])
    np.savez_compressed(destination, video=np.array([r['video'] for r in rows]),
        frame_embeddings=np.stack(values), frame_times_s=np.stack(times))
    (OUT / 'feature_stamp.json').write_text(json.dumps({'protocol_sha256': feature.sha(PROTOCOL),
        'features_sha256': feature.sha(destination), 'shape': [244, 5, 512], 'target_columns_read': [],
        'predictive_performance_computed': False}, indent=2))
    print('All244pixel-only clip features complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract'], required=True)
    {'prepare': prepare, 'extract': extract}[parser.parse_args().stage]()
