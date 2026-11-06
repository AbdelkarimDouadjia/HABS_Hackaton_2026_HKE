"""Outcome-blind, resumable processed-audio inputs for the existing244C4clips."""
import argparse
import importlib.metadata
import json
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

import extract_stimulus_visual as video
import stimulus_audio_features as audio

ROOT = video.ROOT
OUT = ROOT / 'out/cohort4/stimulus_audio'
PROTOCOL = ROOT / 'stimulus_audio_protocol.json'
FEASIBILITY = ROOT / 'out/stimulus_audio_feasibility'


def environment():
    return {'python': platform.python_version(), **{name: importlib.metadata.version(name) for name in ['numpy', 'scipy']}}


def hashes():
    names = ['extract_stimulus_audio.py', 'verify_stimulus_audio.py', 'stimulus_audio_features.py',
        'test_stimulus_audio_features.py', 'test_stimulus_audio_cache.py', 'preflight_stimulus_audio.py', 'stimulus_visual_protocol.json',
        'out/stimulus_audio_feasibility/aligned_preflight.json',
        'out/stimulus_audio_feasibility/probe_waveforms48k.npz', 'out/stimulus_audio_feasibility/unit_tests_v2.log',
        'out/stimulus_audio_feasibility/cache_unit.log',
        'out/cohort4/stimulus_visual/feature_verification.json']
    return {**video.hashes(), **{name: video.feature.sha(ROOT / name) for name in names}}


def prepare():
    if PROTOCOL.exists():
        raise FileExistsError('Preserve the input protocol')
    _, rows = video.load()
    visual_proof = json.loads((video.OUT / 'feature_verification.json').read_text())
    assert visual_proof['passed'] and visual_proof['protocol_sha256'] == video.feature.sha(video.PROTOCOL)
    probe = json.loads((FEASIBILITY / 'aligned_preflight.json').read_text())
    assert probe['passed'] and not probe['predictive_performance_computed']
    unit = (FEASIBILITY / 'cache_unit.log').read_text()
    assert 'Ran 1 test' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    for name, expected in probe['source_hashes'].items():
        assert video.feature.sha(ROOT / name) == expected
    assert video.feature.sha(FEASIBILITY / 'probe_waveforms48k.npz') == probe['cache_sha256']
    assert len(rows) == 244 and probe['feature_dimensions'] == {'mean': 136, 'sequence': 680}
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {'source_hashes': hashes(), 'environment': environment(), 'dataset_revision': video.feature.REVISION,
        'clips': rows, 'scope': 'Exactly244assets assigned toexisting32C4developmentIDs/1427trials; no participant outcome files or aggregate rating index read.',
        'sample_rate_hz': audio.SAMPLE_RATE, 'features': audio.NAMES, 'feature_dimensions': {'mean': 136, 'sequence': 680},
        'window': 'Firstmin(actualassetduration,10s). Mono48kHzfloat32. aresampleasync1first_pts0 andapad preserve leading/trailing silence ontheassignedvideo timeline. Syntheticdelayedstream+real3repeatabilitypreflightpassed. Exactparticipant playbackoffset/listeningvolumeunknown.',
        'features_definition': 'Hann25ms/STFT10mshop/2048FFT;64HTKtrianglemels20..20000Hz normalizedbinsum,10log10powerfloor1e-12. Globalmean/stdlogmel+8acoustics=136;5relativewindowphasesx136=680. No HABS fitting, filename/category/duration/codec or aggregate-target regressors.',
        'availability': 'Missingaudio stream alone isunavailable, with emptywaveform and allNaNfeaturevectors. Streamed silence isvalid data. Decode/nonfinite/length/assertion failures stopthejob; no quietclip or trial removed. Latermodels mustexactfallback aftercalibration forunavailable audio and retainall1427queries/trials.',
        'storage': 'One checksum-verified source container atatime inexistingownedtransient_clip folder; cleanthatverifiedfolder. Retain private processedmono first10s waveforms forreproducibility/futureaudioencoders, featurevectors andchecksums inignoredout. No sourcevideo/frames retained, noaudio played/published.',
        'probe_reuse': 'Reuse the3alreadyverified alignedpreflightwaveforms/featurearrays underboundcache/sourcehashes andpublishedassetSHA; rechecktheirfeaturesfromwaveforms. Everyotherasset downloadedandfullSHAchecked.',
        'audit': 'All244cachehashes/keys/waveformlengths/normfiniteflags/availability/combinedarrays verified. Recomputeeveryfeaturefromwaveform andindependentlycheckallglobalRMSfeatures viaexplicitframe dotproducts. Freshpublished-sourceSHA/canonicaldecodedwaveform replay first,last,every12th,andall3probes plusanymissingaudio clips. WAVreplayabsolute1e-7; same-cachefeatures exact, independentRMS1e-10.',
        'target_columns_read': [], 'predictive_performance_computed': False,
        'limits': 'Newassignedstimulusacoustic inputregime, not physiologicaldecoding. Inputprotocolonly; separatepredictiveplan required beforeanynewCV. All55closed/16protectedparticipantoutcomesremainuntouched.'}
    PROTOCOL.write_text(json.dumps(plan, indent=2))
    print('Frozen acoustic input protocol', video.feature.sha(PROTOCOL), flush=True)


def load():
    plan = json.loads(PROTOCOL.read_text())
    assert plan['source_hashes'] == hashes() and plan['environment'] == environment()
    _, rows = video.load()
    assert rows == plan['clips'] and len(rows) == 244
    return plan, rows


def cache_path(i):
    return OUT / 'clips' / f'{i:03d}.npz'


def stamp(row):
    return {'video': row['video'], 'path': row['path'], 'published_source_sha256': row['sha256'],
        'protocol_sha256': video.feature.sha(PROTOCOL)}


def write_clip(i, row, values, feature, duration, available, origin):
    path = cache_path(i)
    assert values.dtype == np.float32 and np.isfinite(values).all()
    np.savez_compressed(path, video=np.array(row['video']), waveform=values, mean=feature['mean'],
        sequence=feature['sequence'], decoded_duration_s=np.array(duration), available=np.array(available))
    path.with_suffix('.json').write_text(json.dumps({**stamp(row), 'origin': origin,
        'cache_sha256': video.feature.sha(path),
        'waveform_sha256': __import__('hashlib').sha256(values.astype('<f4').tobytes()).hexdigest()}, indent=2))


def extract():
    plan, rows = load()
    (OUT / 'clips').mkdir(exist_ok=True)
    with np.load(FEASIBILITY / 'probe_waveforms48k.npz', allow_pickle=False) as saved:
        probe = {str(name): {'waveform': saved['waveform'][i].copy(), 'mean': saved['mean'][i].copy(),
            'sequence': saved['sequence'][i].copy()} for i, name in enumerate(saved['video'])}
    proof = {r['video']: r for r in json.loads((FEASIBILITY / 'aligned_preflight.json').read_text())['real_clips']}
    for i, row in enumerate(rows):
        tick = time.monotonic()
        assert plan['source_hashes'] == hashes()
        path = cache_path(i)
        if path.exists():
            record = json.loads(path.with_suffix('.json').read_text())
            assert all(record[k] == v for k, v in stamp(row).items())
            assert video.feature.sha(path) == record['cache_sha256']
            print('Verified existing acoustic cache', i+1, flush=True)
            continue
        if row['video'] in probe:
            record, stored = proof[row['video']], probe[row['video']]
            assert record['published_source_sha256'] == row['sha256']
            values = stored['waveform']
            feature = audio.features(values)
            for name in ['mean', 'sequence']:
                np.testing.assert_array_equal(feature[name], stored[name])
            duration, available, origin = record['decoded_asset_duration_s'], True, 'aligned_preflight'
        else:
            with video.transient_clip(row, 'acoustic_input_') as container:
                info = audio.inspect(container)
                assert abs(info['duration_s'] - float(row['duration_s'])) <= .05
                duration, available, origin = info['duration_s'], info['has_audio'], 'published_source'
                if available:
                    values = audio.decode(container, duration)
                    feature = audio.features(values)
                else:
                    values = np.empty(0, dtype=np.float32)
                    feature = {'mean': np.full(136, np.nan), 'sequence': np.full(680, np.nan)}
        write_clip(i, row, values, feature, duration, available, origin)
        print('Acoustic clip', i+1, '/', len(rows), 'available', available,
            'seconds', round(time.monotonic()-tick, 1), flush=True)
    destination = OUT / 'features.npz'
    if destination.exists():
        raise FileExistsError('Preserve the combined acoustic features')
    means, sequences, availability = [], [], []
    for i, row in enumerate(rows):
        with np.load(cache_path(i), allow_pickle=False) as cached:
            assert cached['video'].item() == row['video']
            means.append(cached['mean']);sequences.append(cached['sequence']);availability.append(bool(cached['available']))
    np.savez_compressed(destination, video=np.array([r['video'] for r in rows]), mean=np.stack(means),
        sequence=np.stack(sequences), available=np.array(availability))
    (OUT / 'feature_stamp.json').write_text(json.dumps({'protocol_sha256': video.feature.sha(PROTOCOL),
        'features_sha256': video.feature.sha(destination), 'available_clips': int(sum(availability)),
        'target_columns_read': [], 'predictive_performance_computed': False}, indent=2))
    print('All244acousticfeatureinputs complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract'], required=True)
    with threadpool_limits(limits=1):
        {'prepare': prepare, 'extract': extract}[parser.parse_args().stage]()
