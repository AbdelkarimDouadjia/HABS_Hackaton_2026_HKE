"""Target-free check of lossless CBraMod tokens on four measured-safe windows."""
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch

import cbramod_features as encoder
import cbramod_regional_features as pooled
import token_kernel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/cbramod/token_details_preflight'


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifest = pd.read_csv(ROOT / 'out/cohort4/cbramod/trial_manifest.csv')
    safe = pd.read_csv(ROOT / 'out/cohort4/signals_fixed10/development_features.csv',
        usecols=['participant_id', 'start_marker', 'fixed10_safe'])
    frame = manifest.merge(safe, on=['participant_id', 'start_marker'], validate='one_to_one')
    frame = frame.loc[frame.participant_id.eq('P323') & frame.fixed10_safe].sort_values(['start_s', 'start_marker'])
    frame = pd.concat([frame.head(2), frame.tail(2)], ignore_index=True)
    assert len(frame) == 4 and not frame.start_marker.duplicated().any()
    path = ROOT / 'sample/PREPROCESSED/P323/P323_day-1_task-emotion-video_multimodal.bdf'
    raw = mne.io.read_raw_bdf(path, preload=False, include=encoder.CHANNELS, verbose='ERROR')
    windows, qualities = [], []
    for trial in frame.itertuples(index=False):
        values, quality = encoder.read_window(raw, float(trial.start_s))
        assert quality > 0
        windows.append(values)
        qualities.append(quality)
    raw.close()
    model, info = encoder.load_model()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with torch.inference_mode():
        tokens = model(torch.from_numpy(np.stack(windows).reshape(-1, 62, 10, 200))).cpu().numpy()
        single = model(torch.from_numpy(windows[0].reshape(1, 62, 10, 200))).cpu().numpy()
        repeat = model(torch.from_numpy(np.stack(windows).reshape(-1, 62, 10, 200))).cpu().numpy()
    np.testing.assert_allclose(single, tokens[:1], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(repeat, tokens)
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())
    vectors = token_kernel.flatten(tokens)
    np.testing.assert_array_equal(vectors.reshape(tokens.shape), tokens)
    summaries = pooled.pool_features(tokens)
    with np.load(ROOT / 'out/cohort4/cbramod/features/P323.npz', allow_pickle=False) as old:
        lookup = {int(marker): i for i, marker in enumerate(old['marker'])}
        take = [lookup[int(marker)] for marker in frame.start_marker]
        np.testing.assert_allclose(summaries, old['features'][take], rtol=0, atol=1e-5)
        np.testing.assert_array_equal(qualities, old['quality'][take])
    matrix = token_kernel.gram(vectors)
    direct = vectors.astype(float) @ vectors.astype(float).T / 124000
    np.testing.assert_allclose(matrix, direct, rtol=0, atol=1e-10)
    assert np.linalg.eigvalsh(matrix).min() >= -1e-8
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'P323_lossless_tokens.npz'
    if destination.exists() or (OUT / 'verification.json').exists():
        raise FileExistsError('Preserve the original real probe')
    np.savez_compressed(destination, vectors=vectors, marker=frame.start_marker.to_numpy(),
        start_s=frame.start_s.to_numpy(), quality=np.asarray(qualities))
    sources = ['preflight_token_details.py', 'token_kernel.py', 'test_token_kernel.py',
        'cbramod_protocol_v2.json', 'out/cohort4/cbramod/feature_verification.json',
        'out/cohort4/signals_fixed10/development_features.csv']
    signature = {**encoder.hashes(), **pooled.hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}
    result = {'passed': True, 'windows': 4, 'participant_id': 'P323', 'features_per_window': 124000,
        'all_channel_time_feature_coordinates_preserved': True, 'existing2400pooled_features_reconstructed': True,
        'single_batch_parity_1e_minus5': True, 'repeat_exact': True, 'encoder_weights_unchanged': True,
        'gram_matches_direct_float64_and_is_PSD': True, 'model': info,
        'target_columns_read': [], 'predictive_performance_computed': False,
        'probe_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(), 'source_hashes': signature,
        'limits': 'Input engineering only, frozen external encoder. This does not implement the authors end-to-end fine-tuning or establish predictive transfer.'}
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ['source_hashes', 'model']}, indent=2))


if __name__ == '__main__':
    main()
