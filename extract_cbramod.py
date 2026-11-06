"""Freeze and extract target-blind CBraMod features for C4 development only."""
import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd

import cbramod_features as base
import cbramod_regional_features as features

ROOT = base.ROOT
OUT = ROOT / 'out/cohort4/cbramod'
PROTOCOL = ROOT / 'cbramod_protocol.json'


def hashes():
    names = ['extract_cbramod.py', 'test_cbramod_features.py', 'test_cbramod_regional_features.py',
        'preflight_cbramod.py', 'out/cbramod_feasibility/real_preflight.json',
        'out/cohort4/prestimulus/development_trials.csv', 'out/cohort4/prestimulus/development_config.json',
        'out/cohort4/prestimulus/verification.json', 'out/research_holdouts_v5.json']
    return {**features.hashes(), **{name: base.sha(ROOT / name) for name in names}}


def prepare():
    if PROTOCOL.exists():
        plan = json.loads(PROTOCOL.read_text())
        assert plan['source_hashes'] == hashes()
        assert plan['trial_manifest_sha256'] == base.sha(OUT / 'trial_manifest.csv')
        print('Existing frozen CBraMod protocol verified', flush=True)
        return
    registry = json.loads((ROOT / 'out/research_holdouts_v5.json').read_text())
    people = registry['cohort4_allowed_development_ids']
    assert len(people) == len(set(people)) == 32
    forbidden = set(registry['additional_unscored_candidate_ids'])
    for key, values in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            forbidden.update(values)
    assert set(people).isdisjoint(forbidden)
    old = json.loads((ROOT / 'out/cohort4/prestimulus/development_config.json').read_text())
    assert json.loads((ROOT / 'out/cohort4/prestimulus/verification.json').read_text())['passed']
    for name, expected in old['source_hashes'].items():
        assert base.sha(ROOT / name) == expected
    probe = json.loads((ROOT / 'out/cbramod_feasibility/real_preflight.json').read_text())
    assert probe['passed'] and not probe['performance_evaluated'] and probe['target_columns_read'] == []
    for name, expected in probe['source_hashes'].items():
        assert base.sha(ROOT / name) == expected
    assert base.sha(ROOT / 'out/cbramod_feasibility/real_P323_probe.npz') == probe['probe_sha256']
    columns = ['participant_id', 'day', 'start_marker', 'video', 'start_s']
    frame = pd.read_csv(ROOT / 'out/cohort4/prestimulus/development_trials.csv', usecols=columns, dtype={'start_s': 'string'})
    assert set(frame.participant_id) == set(people) and len(frame) == 1427 and frame.day.eq(1).all()
    assert not frame.duplicated(['participant_id', 'day', 'start_marker']).any() and pd.to_numeric(frame.start_s).ge(0).all()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'trial_manifest.csv', index=False)
    files = {}
    for pid in sorted(people):
        path = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        mapping = path.with_suffix('.record_map')
        names = [item['name'] for item in json.loads(mapping.read_text())['stream_map']['0']['eeg']['correction']['Channels']]
        assert len(names) == len(set(names)) and set(names) == set(base.CHANNELS)
        with path.open('rb') as stream:
            raw_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        files[pid] = {'path': str(path.relative_to(ROOT)), 'sha256': raw_sha,
            'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns,
            'record_map_sha256': base.sha(mapping)}
        print('CBraMod raw provenance', pid, flush=True)
    plan = {'source_hashes': hashes(), 'development_ids': sorted(people), 'development_trials': 1427,
        'trial_manifest_sha256': base.sha(OUT / 'trial_manifest.csv'), 'raw_files': files,
        'model': probe['model'], 'weights_sha256': base.WEIGHTS_SHA256,
        'representations': {'global': 'First600: tokenmean, temporalstd, last3-first3; exact real-probe representation.',
            'regional': '2400: same600 globally and in frozen baseline frontal/central/posterior groups.'},
        'preprocessing': 'Exact frozen eegfm_features.preprocess. Metadata-timed measured10seconds only, uV/100,200Hz,.1..75Hz,50Hznotch; existingfinite/std/75%channelqualitygate. Same62channelorder, missing trial signals retained as missing features.',
        'scope': 'C4development32 only. Fixed external encoder, no HABS parameter training, no outcome column passed to extraction. v5closed55/protected16 excluded.',
        'extraction': 'Batch2, CPUfloat32, oneTorchthread, frozen211verifiedcheckpointtensors beforeheadremoval. Exact cachedmarkers/video/onsets preserved.',
        'target_columns_read': [], 'performance_evaluated': False,
        'limits': 'Feature-extraction protocol only. A separate fixed readout study must precede performance scoring. No physical/semantic/causal effect established; official model classification results do not prove regression transfer.'}
    PROTOCOL.write_text(json.dumps(plan, indent=2))
    print('Frozen CBraMod extraction protocol: 32 development IDs, 1427 target-blind windows', flush=True)


def extract():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = json.loads(PROTOCOL.read_text())
    assert plan['source_hashes'] == hashes()
    protocol_sha = base.sha(PROTOCOL)
    manifest = OUT / 'trial_manifest.csv'
    assert base.sha(manifest) == plan['trial_manifest_sha256']
    frame = pd.read_csv(manifest)
    assert set(frame.participant_id) == set(plan['development_ids']) and len(frame) == 1427
    model, model_info = base.load_model()
    assert model_info == plan['model']
    destination = OUT / 'features'
    destination.mkdir(parents=True, exist_ok=True)
    for pid in plan['development_ids']:
        assert plan['source_hashes'] == hashes() and base.sha(PROTOCOL) == protocol_sha
        raw_info = plan['raw_files'][pid]
        path = ROOT / raw_info['path']
        assert path.stat().st_size == raw_info['size'] and path.stat().st_mtime_ns == raw_info['mtime_ns']
        assert base.sha(path.with_suffix('.record_map')) == raw_info['record_map_sha256']
        stamp = {'protocol_sha256': protocol_sha, 'raw_sha256': raw_info['sha256'],
            'trial_manifest_sha256': plan['trial_manifest_sha256'], 'model': model_info}
        cache, meta = destination / f'{pid}.npz', destination / f'{pid}.json'
        if cache.exists() or meta.exists():
            assert cache.exists() and meta.exists()
            saved = json.loads(meta.read_text())
            assert {key: value for key, value in saved.items() if key != 'cache_sha256'} == stamp
            assert saved['cache_sha256'] == base.sha(cache)
            print('Verified existing CBraMod cache', pid, flush=True)
            continue
        table = frame.loc[frame.participant_id.eq(pid)].sort_values(['start_s', 'start_marker'])
        raw = mne.io.read_raw_bdf(path, preload=False, include=base.CHANNELS, verbose='ERROR')
        result = np.full((len(table), 2400), np.nan, dtype=np.float32)
        quality, reason = np.zeros(len(table)), np.zeros(len(table), dtype=np.uint8)
        windows, positions = [], []
        for i, row in enumerate(table.itertuples(index=False)):
            fs = raw.info['sfreq']
            if round(row.start_s * fs) + round(10 * fs) > raw.n_times:
                reason[i] = 1
            else:
                signal, q = base.read_window(raw, row.start_s)
                quality[i] = q
                if q:
                    windows.append(signal)
                    positions.append(i)
                else:
                    reason[i] = 2
            if len(windows) == 2 or (i == len(table) - 1 and windows):
                result[positions] = features.encode(model, windows)
                windows, positions = [], []
        raw.close()
        assert len(result) == len(table) and np.isfinite(result[quality > 0]).all()
        assert np.isnan(result[quality == 0]).all()
        if pid == 'P323':
            with np.load(ROOT / 'out/cbramod_feasibility/real_P323_probe.npz', allow_pickle=False) as probe:
                key = {int(marker): index for index, marker in enumerate(table.start_marker)}
                indices = [key[int(marker)] for marker in probe['marker']]
                np.testing.assert_allclose(result[indices, :600], probe['features'], rtol=1e-5, atol=1e-5, equal_nan=True)
                np.testing.assert_array_equal(quality[indices], probe['quality'])
        temporary = destination / f'{pid}.tmp.npz'
        np.savez_compressed(temporary, features=result, quality=quality, reason=reason,
            marker=table.start_marker.to_numpy(), video=table.video.to_numpy(dtype=str),
            start_s=table.start_s.to_numpy(), channels=np.asarray(base.CHANNELS))
        temporary.replace(cache)
        meta.write_text(json.dumps({**stamp, 'cache_sha256': base.sha(cache)}, indent=2))
        print('CBraMod extracted', pid, len(table), 'rows,', int((quality > 0).sum()), 'usable', flush=True)
    assert plan['source_hashes'] == hashes() and base.sha(PROTOCOL) == protocol_sha


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract'], required=True)
    {'prepare': prepare, 'extract': extract}[parser.parse_args().stage]()
