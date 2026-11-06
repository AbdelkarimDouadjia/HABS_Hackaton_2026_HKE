"""Target-blind full CBraMod tokens and raw dot products, C4 development only."""
import argparse
import hashlib
import json

import mne
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import extract_cbramod_v2 as parent
import cbramod_features as encoder
import cbramod_regional_features as pooled
import token_kernel

ROOT = parent.ROOT
OUT = ROOT / 'out/cohort4/cbramod/full_tokens'
PROTOCOL = ROOT / 'cbramod_tokens_protocol.json'
OLD = ROOT / 'out/cohort4/cbramod'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hashes():
    names = ['extract_cbramod_tokens.py', 'verify_cbramod_tokens.py', 'token_kernel.py', 'test_token_kernel.py',
        'preflight_token_details.py', 'out/cohort4/cbramod/token_details_preflight/verification.json',
        'out/cohort4/cbramod/token_details_preflight/P323_lossless_tokens.npz',
        'out/cohort4/cbramod/feature_verification.json', 'out/cohort4/cbramod/trial_manifest.csv',
        'out/cohort4/signals_fixed10/development_features.csv', 'cbramod_protocol_v2.json',
        'out/research_holdouts_v5.json', 'out/core_tests_20261111_token_details.log']
    names += [str((OLD / 'features' / (pid + suffix)).relative_to(ROOT)) for pid in
        json.loads(parent.PROTOCOL.read_text())['development_ids'] for suffix in ['.npz', '.json']]
    return {**parent.hashes(), **{name: sha(ROOT / name) for name in names}}


def prepare():
    if PROTOCOL.exists():
        raise FileExistsError('The input protocol is immutable')
    previous = json.loads(parent.PROTOCOL.read_text())
    assert previous['source_hashes'] == parent.hashes()
    report = json.loads((OLD / 'token_details_preflight/verification.json').read_text())
    assert report['passed'] and report['target_columns_read'] == [] and not report['predictive_performance_computed']
    for name, expected in report['source_hashes'].items():
        assert sha(ROOT / name) == expected
    assert sha(OLD / 'token_details_preflight/P323_lossless_tokens.npz') == report['probe_sha256']
    core = (ROOT / 'out/core_tests_20261111_token_details.log').read_text()
    assert 'Ran 186 tests' in core and 'OK (skipped=5)' in core
    frame = pd.read_csv(OLD / 'trial_manifest.csv')
    flags = pd.read_csv(ROOT / 'out/cohort4/signals_fixed10/development_features.csv',
        usecols=['participant_id', 'start_marker', 'fixed10_safe'])
    frame = frame.merge(flags, on=['participant_id', 'start_marker'], validate='one_to_one')
    frame['eligible'] = False
    for pid in previous['development_ids']:
        ix = frame.participant_id.eq(pid)
        with np.load(OLD / 'features' / (pid + '.npz'), allow_pickle=False) as cached:
            lookup = dict(zip(cached['marker'], np.isfinite(cached['features']).all(axis=1)))
            frame.loc[ix, 'eligible'] = frame.loc[ix, 'fixed10_safe'] & frame.loc[ix, 'start_marker'].map(lookup)
    registry = json.loads((ROOT / 'out/research_holdouts_v5.json').read_text())
    assert set(frame.participant_id) == set(registry['cohort4_allowed_development_ids'])
    assert len(frame) == 1427 and int(frame.eligible.sum()) == 1265
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'manifest.csv', index=False)
    plan = {'source_hashes': hashes(), 'development_ids': previous['development_ids'],
        'rows': 1427, 'eligible_rows': 1265, 'features_per_window': 124000,
        'manifest_sha256': sha(OUT / 'manifest.csv'), 'raw_files': previous['raw_files'], 'encoder': report['model'],
        'representation': 'Lossless C-order channel/time/embedding flattening of62x10x200 output tokens; original frozen checkpoint, preprocessing and channel order unchanged. All2400old pooled features must reconstruct within1e-5.',
        'input_boundary': 'Exactly same fixed10_safe measured-video mask and original encoder quality gate as the verified pooled-readout study. Ineligible rows retained as missing vectors; no post-video window used.',
        'gram': 'Raw dot product divided by124000, float64 accumulation over4096feature blocks. Missing rows/columns zero. No HABS fitting or centering at extraction; all model-specific statistics must be fitted after every training exclusion.',
        'scope': 'Only32allowedC4developmentIDs. No outcome columns read and no predictive performance computed. All1427trial identities retained; all55closed and16protectedIDs excluded by allowed pool.',
        'limits': 'Input protocol only, not a predictive test plan. This is a frozen representation experiment, not authors end-to-end fine-tuning.',
        'target_columns_read': [], 'predictive_performance_computed': False}
    PROTOCOL.write_text(json.dumps(plan, indent=2))
    print('Frozen full-token input protocol', sha(PROTOCOL), flush=True)


def load():
    plan = json.loads(PROTOCOL.read_text())
    assert plan['source_hashes'] == hashes()
    assert sha(OUT / 'manifest.csv') == plan['manifest_sha256']
    frame = pd.read_csv(OUT / 'manifest.csv')
    assert len(frame) == 1427 and frame.eligible.sum() == 1265
    assert set(frame.participant_id) == set(plan['development_ids'])
    return plan, frame


def extract():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, frame = load()
    model, info = encoder.load_model()
    assert info == plan['encoder']
    (OUT / 'vectors').mkdir(exist_ok=True)
    for pid in plan['development_ids']:
        assert hashes() == plan['source_hashes']
        table = frame.loc[frame.participant_id.eq(pid)].sort_values(['start_s', 'start_marker'])
        source = plan['raw_files'][pid]
        path = ROOT / source['path']
        assert path.stat().st_size == source['size'] and path.stat().st_mtime_ns == source['mtime_ns']
        destination = OUT / 'vectors' / (pid + '.npz')
        stamp = {'protocol_sha256': sha(PROTOCOL), 'manifest_sha256': plan['manifest_sha256'],
            'raw_sha256_expected': source['sha256'], 'rows': len(table)}
        if destination.exists():
            saved = json.loads(destination.with_suffix('.json').read_text())
            assert {k: v for k, v in saved.items() if k != 'cache_sha256'} == stamp
            assert saved['cache_sha256'] == sha(destination)
            print('Verified existing full-token cache', pid, flush=True)
            continue
        with np.load(OLD / 'features' / (pid + '.npz'), allow_pickle=False) as old:
            lookup = {int(marker): i for i, marker in enumerate(old['marker'])}
            old_features, old_quality = old['features'].copy(), old['quality'].copy()
        vectors, quality = np.full((len(table), 124000), np.nan, dtype=np.float32), np.zeros(len(table))
        raw = mne.io.read_raw_bdf(path, preload=False, include=encoder.CHANNELS, verbose='ERROR')
        windows, positions = [], []
        for i, row in enumerate(table.itertuples(index=False)):
            if row.eligible:
                value, q = encoder.read_window(raw, float(row.start_s))
                assert q > 0 and q == old_quality[lookup[int(row.start_marker)]]
                quality[i] = q
                windows.append(value)
                positions.append(i)
            if windows and (len(windows) == 2 or i == len(table) - 1):
                with torch.inference_mode():
                    tokens = model(torch.from_numpy(np.stack(windows).reshape(-1, 62, 10, 200))).cpu().numpy()
                expected = [lookup[int(table.start_marker.iloc[j])] for j in positions]
                np.testing.assert_allclose(pooled.pool_features(tokens), old_features[expected], rtol=0, atol=1e-5)
                vectors[positions] = token_kernel.flatten(tokens)
                windows, positions = [], []
        raw.close()
        assert np.isfinite(vectors).all(axis=1).sum() == int(table.eligible.sum())
        np.savez_compressed(destination, vectors=vectors, marker=table.start_marker.to_numpy(),
            video=table.video.to_numpy(dtype=str), start_s=table.start_s.to_numpy(), quality=quality,
            eligible=table.eligible.to_numpy())
        destination.with_suffix('.json').write_text(json.dumps({**stamp, 'cache_sha256': sha(destination)}, indent=2))
        print('Full tokens', pid, int(table.eligible.sum()), '/', len(table), flush=True)


def eligible_vectors(frame):
    ix = np.flatnonzero(frame.eligible.to_numpy())
    positions = {int(row): j for j, row in enumerate(ix)}
    matrix = np.empty((len(ix), 124000), dtype=np.float32)
    for pid, table in frame.groupby('participant_id'):
        path = OUT / 'vectors' / (pid + '.npz')
        stamp = json.loads(path.with_suffix('.json').read_text())
        assert stamp['protocol_sha256'] == sha(PROTOCOL) and stamp['cache_sha256'] == sha(path)
        with np.load(path, allow_pickle=False) as cache:
            lookup = {int(marker): j for j, marker in enumerate(cache['marker'])}
            selected = table.loc[table.eligible]
            take = [lookup[int(marker)] for marker in selected.start_marker]
            matrix[[positions[int(row)] for row in selected.index]] = cache['vectors'][take]
    assert np.isfinite(matrix).all()
    return ix, matrix


def gram():
    plan, frame = load()
    destination = OUT / 'raw_gram.npy'
    if destination.exists():
        raise FileExistsError('Preserve the original Gram matrix')
    ix, vectors = eligible_vectors(frame)
    value = np.zeros((len(frame), len(frame)), dtype=float)
    value[np.ix_(ix, ix)] = token_kernel.gram(vectors)
    np.save(destination, value, allow_pickle=False)
    (OUT / 'gram_manifest.json').write_text(json.dumps({'protocol_sha256': sha(PROTOCOL),
        'gram_sha256': sha(destination), 'eligible_rows': len(ix), 'shape': list(value.shape),
        'target_columns_read': [], 'predictive_performance_computed': False}, indent=2))
    print('Full-token raw Gram complete', list(value.shape), 'eligible', len(ix), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract', 'gram'], required=True)
    with threadpool_limits(limits=1):
        {'prepare': prepare, 'extract': extract, 'gram': gram}[parser.parse_args().stage]()
