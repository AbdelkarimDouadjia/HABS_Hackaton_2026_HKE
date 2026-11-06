"""Check published clip decoding and frozen visual embeddings without rating access."""
import os
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import hashlib
import json
from pathlib import Path
import tempfile

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch

import stimulus_visual_features as feature


def parameter_hashes(model):
    return {name: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
        for name, value in model.state_dict().items()}


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = feature.OUT
    if (out / 'real_preflight.json').exists() or (out / 'real_preflight.npz').exists():
        raise FileExistsError('Preserve the original stimulus probe')
    manifest = feature.ROOT / 'out/dataset_release_20261110/cohort4_development_stimuli.csv'
    rows = feature.metadata(manifest)
    options = [row for row in rows if Path(row['path']).parent.name.casefold() == 'yoga']
    assert options
    row = sorted(options, key=lambda r: r['video'])[0]
    model, info = feature.load_model()
    before = parameter_hashes(model)
    synthetic = [Image.new('RGB', (320, 240), (255, 0, 0)), Image.new('RGB', (240, 320), (0, 0, 255))]
    colors = feature.encode(model, synthetic)
    assert np.linalg.norm(colors[0] - colors[1]) > 1e-4
    base = (out / 'temporary').resolve()
    base.mkdir(exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix='stimulus_probe_', dir=base)
    folder = Path(temporary.name).resolve()
    assert folder.parent == base
    try:
        path = Path(hf_hub_download('HABSteam/multimodal-eeg-emotion', filename=row['path'],
            repo_type='dataset', revision=feature.REVISION, local_dir=str(folder), token=True)).resolve()
        assert path.is_relative_to(folder) and feature.sha(path) == row['sha256']
        duration = feature.inspect_duration(path)
        assert abs(duration - float(row['duration_s'])) <= .05
        times = feature.sample_times(duration)
        images = feature.decode_frames(path, times)
        values = feature.encode(model, images)
        single = feature.encode(model, images[:1])
        repeat = feature.encode(model, images)
        np.testing.assert_allclose(values[:1], single, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(values, repeat)
        np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1., rtol=0, atol=1e-6)
        assert parameter_hashes(model) == before
        np.savez_compressed(out / 'real_preflight.npz', frame_embeddings=values, frame_times_s=times,
            synthetic_embeddings=colors, video=np.array(row['video']), duration_s=np.array(duration))
    finally:
        assert Path(temporary.name).resolve().parent == base
        temporary.cleanup()
    names = ['stimulus_visual_features.py', 'preflight_stimulus_visual.py', 'test_stimulus_visual_features.py',
        'out/stimulus_clip_feasibility/source_manifest.json', 'out/stimulus_clip_feasibility/asset_verification.json',
        'out/dataset_release_20261110/cohort4_development_stimuli.csv',
        'out/dataset_release_20261110/stimulus_index_sanitization.json']
    result = {'passed': True, 'model': info, 'dataset_revision': feature.REVISION,
        'video': row['video'], 'published_clip_sha256': row['sha256'], 'decoded_duration_s': duration,
        'frame_times_s': times.tolist(), 'frame_embeddings_shape': list(values.shape),
        'all_visual_checkpoint_tensors_verified': True, 'image_changes_affect_embeddings': True,
        'single_batch_parity_1e_minus5': True, 'repeat_exact': True, 'weights_unchanged': True,
        'aggregate_rating_columns_parsed_or_used': False, 'participant_rating_files_read': False,
        'raw_footage_or_frames_retained': False, 'existing_environments_changed': False,
        'predictive_performance_computed': False, 'probe_sha256': feature.sha(out / 'real_preflight.npz'),
        'source_hashes': {name: feature.sha(feature.ROOT / name) for name in names},
        'limits': 'Input engineering only. Fixed first10s of assigned stimulus; exact playback offset not established. No claim of arousal decoding or performance gain.'}
    (out / 'real_preflight.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
