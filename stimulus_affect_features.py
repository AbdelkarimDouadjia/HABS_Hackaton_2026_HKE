"""Fixed CLIP text directions and target-free projection of verified image vectors."""
import gc
import importlib.util
import json
from pathlib import Path
import numpy as np
from stimulus_visual_features import sha

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_affect_feasibility'
INPUT = ROOT / 'out/cohort4/stimulus_visual'
DEST = ROOT / 'out/cohort4/stimulus_affect'
VISUAL_SHA = '0e4ef5b61d05e808043f036d646b3184490a66c3a4c51982ae276eddb166c1a7'
WEIGHTS_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'


def directions(text):
    text = np.asarray(text, dtype=float)
    if text.shape != (54, 512) or not np.isfinite(text).all():
        raise ValueError('54 finite public text embeddings required')
    norms = np.linalg.norm(text, axis=1, keepdims=True)
    if (norms <= 1e-10).any():
        raise ValueError('Nonzero text vectors required')
    pooled = (text / norms).reshape(9, 2, 3, 512).mean(axis=2)
    pooled /= np.linalg.norm(pooled, axis=-1, keepdims=True)
    return pooled[:, 0] - pooled[:, 1]


def project(frames, axes):
    frames, axes = np.asarray(frames, dtype=float), np.asarray(axes, dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != (5, 512) or axes.shape != (9, 512):
        raise ValueError('Five image vectors per clip and nine affect directions required')
    if not np.isfinite(frames).all() or not np.isfinite(axes).all():
        raise ValueError('Finite image vectors and directions required')
    np.testing.assert_allclose(np.linalg.norm(frames, axis=-1), 1., rtol=0, atol=2e-6)
    phases = frames @ axes.T
    assert (abs(phases) <= 2 + 1e-10).all()
    return np.c_[phases.mean(axis=1), phases.std(axis=1)], phases.reshape(len(frames), 45)


def load_text_model():
    import torch
    old = ROOT / 'out/stimulus_clip_feasibility'
    source = old / 'vendor/clip/model.py'
    manifest = json.loads((old / 'source_manifest.json').read_text())
    weights = old / 'weights/ViT-B-32.pt'
    assert sha(source) == manifest['files']['clip/model.py']['sha256']
    assert sha(weights) == WEIGHTS_SHA
    spec = importlib.util.spec_from_file_location('habs_affect_official_clip', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = torch.jit.load(str(weights), map_location='cpu').eval()
    state = {key: value.detach().clone() for key, value in archive.state_dict().items()}
    del archive
    gc.collect()
    # The unmodified official builder loads all weights strictly; encode_text is official code.
    model = module.build_model(dict(state)).float().eval().requires_grad_(False)
    actual = model.state_dict()
    for key, value in actual.items():
        assert torch.equal(value, state[key].to(value.dtype))
    info = {'strict_verified_tensors': len(actual), 'parameters': sum(v.numel() for v in model.parameters()),
        'weights_sha256': WEIGHTS_SHA, 'official_model_source_sha256': sha(source),
        'dtype': 'CPUfloat32', 'torch_version': torch.__version__}
    del state
    gc.collect()
    return model, info


def extract():
    import torch
    torch.set_num_threads(2)
    DEST.mkdir(parents=True, exist_ok=True)
    if (DEST / 'features.npz').exists():
        raise FileExistsError('Never overwrite extracted inputs')
    manifest = json.loads((OUT / 'source_manifest.json').read_text())
    for name, entry in manifest['files'].items():
        assert sha(OUT / name) == entry['sha256']
    assert sha(INPUT / 'features.npz') == VISUAL_SHA
    with np.load(OUT / 'tokens.npz', allow_pickle=False) as saved:
        tokens = saved['tokens'].copy()
        assert saved['prompts'].tolist() == manifest['prompts']
    model, info = load_text_model()
    with torch.inference_mode():
        text = np.concatenate([model.encode_text(torch.from_numpy(tokens[i:i+6])).numpy() for i in range(0, 54, 6)])
        replay = model.encode_text(torch.from_numpy(tokens[[0, 25, 53]])).numpy()
    np.testing.assert_allclose(text[[0, 25, 53]], replay, rtol=2e-5, atol=2e-5)
    axes = directions(text)
    with np.load(INPUT / 'features.npz', allow_pickle=False) as saved:
        names, frames, times = saved['video'].copy(), saved['frame_embeddings'].copy(), saved['frame_times_s'].copy()
    mean, sequence = project(frames, axes)
    assert mean.shape == (244, 18) and sequence.shape == (244, 45)
    with (DEST / 'features.npz').open('xb') as stream:
        np.savez_compressed(stream, video=names, mean=mean, sequence=sequence,
            available=np.ones(244, dtype=bool), text_embeddings=text, axes=axes, frame_times_s=times)
    info.update(passed=True, fixed_prompts=54, pairs=manifest['pairs'],
        source_visual_features_sha256=VISUAL_SHA, features_sha256=sha(DEST / 'features.npz'),
        tokenization_asset_sha256=sha(OUT / 'tokens.npz'), text_batch_replay_rtol=2e-5, text_batch_replay_atol=2e-5,
        target_columns_read=[], predictive_performance_computed=False)
    with (DEST / 'extraction.json').open('x') as stream:
        json.dump(info, stream, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    extract()
