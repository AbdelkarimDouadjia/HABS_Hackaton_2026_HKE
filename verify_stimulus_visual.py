"""Check every visual cache and independently replay a fixed clip subset."""
import json
import subprocess

import numpy as np
from PIL import Image
import io
import torch

import extract_stimulus_visual as run
from preflight_stimulus_visual import parameter_hashes


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, rows = run.load()
    model, info = run.feature.load_model()
    assert info == plan['encoder']
    before = parameter_hashes(model)
    combined = run.OUT / 'features.npz'
    record = json.loads((run.OUT / 'feature_stamp.json').read_text())
    assert record['protocol_sha256'] == run.feature.sha(run.PROTOCOL)
    assert record['features_sha256'] == run.feature.sha(combined)
    assets = json.loads((run.feature.OUT / 'asset_verification.json').read_text())
    binary = run.feature.OUT / 'decoder/ffmpeg.exe'
    assert run.feature.sha(binary) == assets['decoder_binary_sha256']
    replayed = []
    with np.load(combined, allow_pickle=False) as all_values:
        assert all_values['frame_embeddings'].shape == (244, 5, 512)
        np.testing.assert_array_equal(all_values['video'], [r['video'] for r in rows])
        for i, row in enumerate(rows):
            path = run.cache_path(i)
            stamp = json.loads(path.with_suffix('.json').read_text())
            assert all(stamp[k] == v for k, v in run.stamp(row).items())
            assert stamp['cache_sha256'] == run.feature.sha(path)
            with np.load(path, allow_pickle=False) as cache:
                assert cache['video'].item() == row['video']
                values, times = cache['frame_embeddings'], cache['frame_times_s']
                duration = float(cache['decoded_duration_s'])
                assert abs(duration - float(row['duration_s'])) <= .05
                # Independently express the five midpoint times, without sample_times().
                expected_times = np.linspace(0, min(duration, 10), 11)[1::2]
                np.testing.assert_allclose(times, expected_times, rtol=0, atol=1e-12)
                assert values.shape == (5, 512) and np.isfinite(values).all()
                np.testing.assert_allclose(np.sqrt(np.square(values.astype(float)).sum(axis=1)), 1, rtol=0, atol=1e-6)
                np.testing.assert_array_equal(values, all_values['frame_embeddings'][i])
                np.testing.assert_array_equal(times, all_values['frame_times_s'][i])
                if i == len(rows)-1 or i % 12 == 0 or row['video'] == 'yoga_1.mp4':
                    with run.transient_clip(row, 'verify_') as video:
                        for t, saved in zip(times, values):
                            # Independent accurate seek (after -i) and single-frame inference.
                            command = [str(binary.resolve()), '-hide_banner', '-loglevel', 'error', '-nostdin',
                                '-i', str(video), '-ss', f'{t:.9f}', '-an', '-sn', '-dn', '-frames:v', '1',
                                '-f', 'image2pipe', '-vcodec', 'png', '-pix_fmt', 'rgb24', 'pipe:1']
                            decoded = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True)
                            with Image.open(io.BytesIO(decoded.stdout)) as image:
                                replay = run.feature.encode(model, [image.convert('RGB')])[0]
                            np.testing.assert_allclose(replay, saved, rtol=0, atol=1e-5)
                    replayed.append(row['video'])
                    print('Independently replayed clip', i + 1, flush=True)
    assert parameter_hashes(model) == before
    assert plan['source_hashes'] == run.hashes()
    result = {'passed': True, 'protocol_sha256': run.feature.sha(run.PROTOCOL),
        'features_sha256': run.feature.sha(combined), 'all244_cache_hashes_identities_shapes_norms_times_verified': True,
        'all244_combined_features_exact_cache_parity': True, 'replayed_clips': replayed,
        'replayed_frames': 5 * len(replayed), 'accurate_seek_single_frame_parity_1e_minus5': True,
        'all_encoder_parameters_unchanged': True, 'source_hashes_unchanged': True,
        'target_columns_read': [], 'predictive_performance_computed': False,
        'raw_footage_or_frames_retained': False}
    (run.OUT / 'feature_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
