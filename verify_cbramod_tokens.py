"""Independently verify all full-token keys, pooled reconstructions and Gram entries."""
import json

import mne
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import extract_cbramod_tokens as run


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, frame = run.load()
    model, info = run.encoder.load_model()
    assert info == plan['encoder']
    before = {name: value.clone() for name, value in model.state_dict().items()}
    for pid, person in frame.groupby('participant_id'):
        source = plan['raw_files'][pid]
        raw_path = run.ROOT / source['path']
        assert run.sha(raw_path) == source['sha256']
        assert run.sha(raw_path.with_suffix('.record_map')) == source['record_map_sha256']
        path = run.OUT / 'vectors' / (pid + '.npz')
        stamp = json.loads(path.with_suffix('.json').read_text())
        assert stamp['cache_sha256'] == run.sha(path) and stamp['protocol_sha256'] == run.sha(run.PROTOCOL)
        table = person.sort_values(['start_s', 'start_marker'])
        with np.load(path, allow_pickle=False) as cache, np.load(run.OLD / 'features' / (pid + '.npz'), allow_pickle=False) as old:
            np.testing.assert_array_equal(cache['marker'], table.start_marker)
            np.testing.assert_array_equal(cache['video'], table.video)
            np.testing.assert_allclose(cache['start_s'], table.start_s, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(cache['eligible'], table.eligible)
            good = table.eligible.to_numpy()
            vectors = cache['vectors']
            assert vectors.shape == (len(table), 124000) and np.isfinite(vectors[good]).all()
            assert np.isnan(vectors[~good]).all() and np.all(cache['quality'][~good] == 0)
            old_index = {int(marker): i for i, marker in enumerate(old['marker'])}
            take = [old_index[int(marker)] for marker in table.start_marker.iloc[np.flatnonzero(good)]]
            recovered = run.pooled.pool_features(vectors[good].reshape(-1, 62, 10, 200))
            np.testing.assert_allclose(recovered, old['features'][take], rtol=0, atol=1e-5)
            np.testing.assert_array_equal(cache['quality'][good], old['quality'][take])
            endpoint = np.flatnonzero(good)[[0, -1]]
            raw = mne.io.read_raw_bdf(raw_path, preload=False, include=run.encoder.CHANNELS, verbose='ERROR')
            for i in endpoint:
                value, quality = run.encoder.read_window(raw, float(table.start_s.iloc[i]))
                with torch.inference_mode():
                    direct = model(torch.from_numpy(value.reshape(1, 62, 10, 200))).cpu().numpy().reshape(124000)
                assert quality == cache['quality'][i]
                np.testing.assert_allclose(direct, vectors[i], rtol=0, atol=1e-5)
            raw.close()
        print('Verified full tokens', pid, flush=True)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    ix, values = run.eligible_vectors(frame)
    saved = np.load(run.OUT / 'raw_gram.npy', allow_pickle=False)
    stamp = json.loads((run.OUT / 'gram_manifest.json').read_text())
    assert run.sha(run.OUT / 'raw_gram.npy') == stamp['gram_sha256']
    assert stamp['protocol_sha256'] == run.sha(run.PROTOCOL)
    assert saved.shape == (1427, 1427) and np.isfinite(saved).all()
    missing = np.flatnonzero(~frame.eligible.to_numpy())
    assert np.all(saved[missing] == 0) and np.all(saved[:, missing] == 0)
    # Different feature partition from extraction, plus independent diagonal/pair oracles.
    recomputed = np.zeros((1265, 1265), dtype=float)
    for first in range(0, 124000, 997):
        part = values[:, first:first + 997].astype(float)
        recomputed += part @ part.T / 124000
    np.testing.assert_allclose(saved[np.ix_(ix, ix)], recomputed, rtol=0, atol=1e-10)
    diagonal = np.asarray([np.dot(row.astype(float), row.astype(float)) for row in values]) / 124000
    np.testing.assert_allclose(np.diag(saved)[ix], diagonal, rtol=0, atol=1e-10)
    for i, j in np.random.default_rng(20261111).integers(0, len(ix), size=(16, 2)):
        expected = np.dot(values[i].astype(float), values[j].astype(float)) / 124000
        np.testing.assert_allclose(saved[ix[i], ix[j]], expected, rtol=0, atol=1e-10)
    assert np.linalg.eigvalsh(recomputed).min() >= -1e-8
    assert plan['source_hashes'] == run.hashes()
    result = {'passed': True, 'development_ids': 32, 'all_rows_retained': 1427, 'eligible_vectors': 1265,
        'features_per_vector': 124000, 'all_raw_map_and_vector_hashes_verified': True,
        'all_keys_onsets_and_missing_rows_verified': True, 'all1265_old_pooled_features_reconstructed': True,
        'all32_first_last_full_vectors_replayed': True, 'all_encoder_weights_unchanged': True,
        'all1265_squared_raw_Gram_entries_recomputed': True, 'all_diagonals_and16_pair_oracles_passed': True,
        'raw_Gram_PSD': True, 'protocol_sha256': run.sha(run.PROTOCOL), 'gram_sha256': stamp['gram_sha256'],
        'verifier_sha256': run.sha(run.ROOT / 'verify_cbramod_tokens.py'),
        'target_columns_read': [], 'predictive_performance_computed': False, 'source_hashes_unchanged': True}
    (run.OUT / 'feature_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
