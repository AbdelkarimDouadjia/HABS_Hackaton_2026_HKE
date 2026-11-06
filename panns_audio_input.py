"""Outcome-blind CNN14 input extraction and verification; never fit on HABS ratings."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import time

import numpy as np
import torch

import panns_audio_features as feature

ROOT, FEASIBILITY = feature.ROOT, feature.OUT
OUT = ROOT / 'out/cohort4/stimulus_panns'
PROTOCOL = ROOT / 'stimulus_panns_protocol.json'
AUDIO = ROOT / 'out/cohort4/stimulus_audio'
DIMS = {'mean': 2048, 'sequence': 10240, 'tags': 527, 'phase_tags': 2635}
OWN_FILES = ['panns_frontend.py', 'panns_audio_features.py', 'panns_audio_input.py',
    'test_panns_audio_features.py', 'test_panns_audio_input.py', 'preflight_panns_audio.py', 'stimulus_audio_protocol.json',
    'out/cohort4/stimulus_audio/feature_stamp.json', 'out/cohort4/stimulus_audio/feature_verification.json']


def environment():
    return {'python': platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'torch']}}


def hashes():
    files = OWN_FILES + [str(path.relative_to(ROOT)) for path in FEASIBILITY.rglob('*') if path.is_file() and '__pycache__' not in path.parts]
    # Runtime logs/state are intentionally outside FEASIBILITY; this set stays immutable.
    old = json.loads((ROOT / 'stimulus_audio_protocol.json').read_text())['source_hashes']
    return {**{name: feature.sha(ROOT / name) for name in old},
        **{name: feature.sha(ROOT / name) for name in sorted(set(files))}}


def source_wave(row):
    path = ROOT / row['waveform_cache']
    assert feature.sha(path) == row['waveform_cache_sha256']
    with np.load(path, allow_pickle=False) as cached:
        assert cached['video'].item() == row['video'] and bool(cached['available']) == row['available']
        values = cached['waveform'].copy()
    assert values.dtype == np.float32 and np.isfinite(values).all()
    assert __import__('hashlib').sha256(values.astype('<f4').tobytes()).hexdigest() == row['waveform_sha256']
    assert (48000 <= len(values) <= 480000) if row['available'] else len(values) == 0
    return values


def prepare():
    if PROTOCOL.exists():
        raise FileExistsError('Preserve the input protocol')
    probe = json.loads((FEASIBILITY / 'real_preflight.json').read_text())
    assert probe['passed'] and not probe['predictive_performance_computed']
    for name, expected in probe['source_hashes'].items():
        assert feature.sha(ROOT / name) == expected
    assert feature.sha(FEASIBILITY / 'probe_features.npz') == probe['probe_cache_sha256']
    unit = (FEASIBILITY / 'unit_tests.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    cache_unit = (FEASIBILITY / 'cache_unit.log').read_text()
    assert 'Ran 1 test' in cache_unit and '\nOK\n' in cache_unit.replace('\r\n', '\n')
    old_path = ROOT / 'stimulus_audio_protocol.json'
    old = json.loads(old_path.read_text())
    proof = json.loads((AUDIO / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['source_hashes_unchanged'] and proof['protocol_sha256'] == feature.sha(old_path)
    assert proof['target_columns_read'] == [] and not proof['predictive_performance_computed']
    for name, expected in old['source_hashes'].items():
        assert feature.sha(ROOT / name) == expected
    rows = []
    for i, clip in enumerate(old['clips']):
        path = AUDIO / 'clips' / f'{i:03d}.npz'
        stamp = json.loads(path.with_suffix('.json').read_text())
        assert stamp['video'] == clip['video'] and stamp['published_source_sha256'] == clip['sha256']
        assert stamp['protocol_sha256'] == feature.sha(old_path)
        with np.load(path, allow_pickle=False) as cached:
            available = bool(cached['available'])
        row = {'video': clip['video'], 'published_source_sha256': clip['sha256'], 'available': available,
            'waveform_cache': str(path.relative_to(ROOT)), 'waveform_cache_sha256': stamp['cache_sha256'],
            'waveform_sha256': stamp['waveform_sha256']}
        source_wave(row)
        rows.append(row)
    assert len(rows) == len({row['video'] for row in rows}) == 244
    plan = {'source_hashes': hashes(), 'environment': environment(), 'clips': rows,
        'dataset_revision': old['dataset_revision'], 'input_48k_protocol_sha256': feature.sha(old_path),
        'encoder': json.loads((FEASIBILITY / 'asset_manifest.json').read_text()), 'dimensions': DIMS,
        'preprocessing': 'Verified existing mono48k firstmin(assetduration,10s), including silence. scipyresample_poly2/3, float64 filter Kaiser5 constantpadding, outputfloat32. No amplitude normalization/clipping/trim. CNN14 published1024Hann/320hop/64mel50..14000/reflectpadding/log10powerfloor1e-10/top_dbNone. All3publishedfrontendbanks loaded strictly, not regenerated for inference.',
        'features': 'Publishedglobal2048embedding and527AudioSetprobabilities. Also5relative-conv-latent-time phases, each max+mean pooling then exactfrozenfc1ReLU andfc_audiosetsigmoid:10240/2635. Full10scontextmayaffecteachphase; no causal/frameperfect claim. No HABS fitting. No filename/identity/duration/codec/targetaggregate covariates.',
        'availability': 'Streamsilence valid. Missingstream ->NaNfeatures with availabilityFalse; never drop clips/trials. Laterpredictors mustexactfallback to matching calibrated baseline. Decode/cache/shape/nonfinite errors halt.',
        'storage': 'Existing private processedwave caches read-only; no new source-container downloads, no sound playback/publication. Only embeddings/tags/stamps retained in ignoredout.',
        'audit': 'Every inputwave/cache SHA, newcache SHA/key/shape/dtype/finite/availability/tagbounds and combinedarrays. Replay first,last,every12th andall3preselectedprobes. Globalpooling replay assertion on every encode. ExactCPUrepeat, frozenweights/source/environmentbeforeafter. Prior48kaudit retains24freshpublished-source waveform replays.',
        'participant_outcome_columns_read': [], 'predictive_performance_computed': False,
        'scope': 'Exactly244assignedstimuli for existing32C4developmentIDs. No participant outcome files or rawaggregate videoindex read. All55closed/16protected/14reservedeligible sessionoutcomes untouched.',
        'limits': 'Stimulus prior, not physiologicaldecoding. Playbackoffset/listeningvolumeunknown. AudioSetpretraining mayincludeunderlyingpublicclipcontent; unseen-pretraining-content novelty is not established. New predictive protocol required before any evaluation.'}
    with PROTOCOL.open('x') as file:
        json.dump(plan, file, indent=2)
    print('Frozen PANNs input protocol', feature.sha(PROTOCOL), flush=True)


def load():
    plan = json.loads(PROTOCOL.read_text())
    assert plan['source_hashes'] == hashes() and plan['environment'] == environment()
    return plan


def cache_path(i):
    return OUT / 'clips' / f'{i:03d}.npz'


def checked_cache(i, row):
    path = cache_path(i)
    stamp = json.loads(path.with_suffix('.json').read_text())
    assert stamp['protocol_sha256'] == feature.sha(PROTOCOL)
    assert stamp['input_waveform_cache_sha256'] == row['waveform_cache_sha256']
    assert stamp['cache_sha256'] == feature.sha(path)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(DIMS) | {'video', 'available'}
        assert saved['video'].item() == row['video'] and bool(saved['available']) == row['available']
        values = {name: saved[name].copy() for name in DIMS}
    for name, size in DIMS.items():
        assert values[name].shape == (size,) and values[name].dtype == np.float32
        assert np.isfinite(values[name]).all() if row['available'] else np.isnan(values[name]).all()
    if row['available']:
        for name in ['tags', 'phase_tags']:
            assert np.all((values[name] >= 0) & (values[name] <= 1))
    return values


def extract():
    plan = load()
    (OUT / 'clips').mkdir(parents=True, exist_ok=True)
    encoder = feature.load_model()
    source_guard = {name: feature.sha(ROOT / name) for name in OWN_FILES}
    for i, row in enumerate(plan['clips']):
        assert source_guard == {name: feature.sha(ROOT / name) for name in OWN_FILES}
        tick = time.monotonic()
        if cache_path(i).exists():
            checked_cache(i, row)
            print('Verified existing PANNs cache', i + 1, flush=True)
            continue
        wave = source_wave(row)
        values = feature.encode(encoder, wave) if row['available'] else {name: np.full(size, np.nan, dtype=np.float32) for name, size in DIMS.items()}
        np.savez_compressed(cache_path(i), video=np.array(row['video']), available=np.array(row['available']), **values)
        cache_path(i).with_suffix('.json').write_text(json.dumps({'protocol_sha256': feature.sha(PROTOCOL),
            'input_waveform_cache_sha256': row['waveform_cache_sha256'], 'cache_sha256': feature.sha(cache_path(i))}, indent=2))
        checked_cache(i, row)
        print('PANNs clip', i + 1, '/', len(plan['clips']), round(time.monotonic() - tick, 2), 'seconds', flush=True)
    combined = OUT / 'features.npz'
    if combined.exists():
        raise FileExistsError('Preserve combined features')
    values = [checked_cache(i, row) for i, row in enumerate(plan['clips'])]
    np.savez_compressed(combined, video=np.array([row['video'] for row in plan['clips']]),
        available=np.array([row['available'] for row in plan['clips']]),
        **{name: np.stack([value[name] for value in values]) for name in DIMS})
    assert plan['source_hashes'] == hashes()
    print('All244PANNs inputs extracted', flush=True)


def verify():
    plan = load()
    encoder = feature.load_model()
    assets_before = feature.sha(FEASIBILITY / 'weights/Cnn14_mAP=0.431.pth')
    with np.load(OUT / 'features.npz', allow_pickle=False) as cache:
        assert len(cache['video']) == len(plan['clips']) == 244
        assert cache['video'].tolist() == [row['video'] for row in plan['clips']]
        np.testing.assert_array_equal(cache['available'], [row['available'] for row in plan['clips']])
        selected = []
        probe_names = {row['video'] for row in json.loads((FEASIBILITY / 'real_preflight.json').read_text())['records']}
        for i, row in enumerate(plan['clips']):
            values, wave = checked_cache(i, row), source_wave(row)
            for name in DIMS:
                assert cache[name].shape == (244, DIMS[name])
                np.testing.assert_array_equal(cache[name][i], values[name])
            if row['available'] and (i in [0, 243] or i % 12 == 0 or row['video'] in probe_names):
                replay = feature.encode(encoder, wave)
                for name in DIMS:
                    np.testing.assert_array_equal(values[name], replay[name])
                selected.append(row['video'])
                print('Independent PANNs feature replay', i + 1, flush=True)
    assert plan['source_hashes'] == hashes() and plan['environment'] == environment()
    assert assets_before == feature.sha(FEASIBILITY / 'weights/Cnn14_mAP=0.431.pth')
    report = {'passed': True, 'protocol_sha256': feature.sha(PROTOCOL), 'features_sha256': feature.sha(OUT / 'features.npz'),
        'all_clips': 244, 'available_clips': sum(row['available'] for row in plan['clips']),
        'all_input_cache_waveform_and_output_cache_hashes_verified': True,
        'all_keys_availability_shapes_dtype_finite_tagbounds_and_combinedrows_verified': True,
        'independently_replayed_clips': selected, 'all_replayed_vectors_exactly_equal': True,
        'weights_sources_environment_unchanged': True, 'participant_outcome_columns_read': [],
        'predictive_performance_computed': False}
    with (OUT / 'feature_verification.json').open('x') as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2), flush=True)


def all_stages():
    OUT.mkdir(parents=True, exist_ok=True)
    state = OUT / 'sequence_state.json'
    if state.exists() or PROTOCOL.exists():
        raise FileExistsError('Do not start duplicate extraction or overwrite a frozen protocol')
    def note(stage, **extra):
        state.write_text(json.dumps({'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}, indent=2))
        print('PANNs input stage', stage, flush=True)
    for name, action in [('prepare', prepare), ('extract', extract), ('verify', verify)]:
        note(name)
        try:
            action()
        except Exception:
            note('failed', failed_stage=name)
            raise
    note('completed_all_stages')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract', 'verify', 'all'], required=True)
    torch.set_num_threads(1)
    {'prepare': prepare, 'extract': extract, 'verify': verify, 'all': all_stages}[parser.parse_args().stage]()
