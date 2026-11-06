"""Verify real assigned-clip acoustics, without participant outcomes or model scoring."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

import extract_stimulus_visual as video
import stimulus_audio_features as audio


def main():
    out = video.ROOT / 'out/stimulus_audio_feasibility'
    report, cache = out / 'aligned_preflight.json', out / 'probe_waveforms48k.npz'
    if report.exists() or cache.exists():
        raise FileExistsError('Preserve the original aligned audio probe')
    unit = (out / 'unit_tests_v2.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    _, rows = video.load()
    lookup = {row['video']: row for row in rows}
    records, waveforms, means, sequences = [], [], [], []
    names = ['accident_1.mp4', 'parfums_1.mp4', 'yoga_1.mp4']
    for name in names:
        row = lookup[name]
        with video.transient_clip(row, 'aligned_audio_probe_') as path:
            info = audio.inspect(path)
            assert info['has_audio'] and abs(info['duration_s'] - float(row['duration_s'])) <= .05
            values = audio.decode(path, info['duration_s'])
            repeated = audio.decode(path, info['duration_s'])
            np.testing.assert_array_equal(values, repeated)
            feature = audio.features(values)
            repeat_features = audio.features(repeated)
            for key in ['mean', 'sequence']:
                np.testing.assert_array_equal(feature[key], repeat_features[key])
            waveforms.append(values); means.append(feature['mean']);sequences.append(feature['sequence'])
            records.append({'video': name, 'published_source_sha256': row['sha256'],
                'decoded_asset_duration_s': info['duration_s'], 'samples': len(values),
                'waveform_sha256': __import__('hashlib').sha256(values.astype('<f4').tobytes()).hexdigest(),
                'repeat_waveform_and_features_exact': True, 'mean_shape': list(feature['mean'].shape),
                'sequence_shape': list(feature['sequence'].shape)})
        print('Verified real aligned audio', name, flush=True)
    np.savez_compressed(cache, video=np.array(names), waveform=np.stack(waveforms),
        mean=np.stack(means), sequence=np.stack(sequences), sample_rate_hz=np.array(audio.SAMPLE_RATE))
    source_names = ['stimulus_audio_features.py', 'test_stimulus_audio_features.py', 'preflight_stimulus_audio.py',
        'extract_stimulus_visual.py', 'stimulus_visual_features.py', 'stimulus_visual_protocol.json',
        'out/stimulus_audio_feasibility/unit_tests_v2.log',
        'out/stimulus_clip_feasibility/asset_verification.json',
        'out/dataset_release_20261110/cohort4_development_stimuli.csv']
    result = {'passed': True, 'dataset_revision': video.feature.REVISION,
        'decoder_sha256': video.feature.sha(audio.decoder()), 'sample_rate_hz': audio.SAMPLE_RATE,
        'stream_timestamp_alignment': 'aresample async1 first_pts0; leading/trailing silence retained on assigned-video timeline, capped atmin(assetduration,10s). Synthetic.75s delay test passed.',
        'real_clips': records, 'mean_features': audio.NAMES, 'feature_dimensions': {'mean': 136, 'sequence': 680},
        'cache_sha256': video.feature.sha(cache),
        'source_hashes': {name: video.feature.sha(video.ROOT / name) for name in source_names},
        'participant_outcome_files_read': False, 'aggregate_rating_index_read': False,
        'predictive_performance_computed': False, 'original_containers_or_frames_retained': False,
        'processed_mono_waveforms_retained_privately_for_verification': True,
        'packages_or_existing_environments_changed': False,
        'limits': 'Input feasibility only. No sound is played or published. Stream timing is preserved, but exact participant playback offset and listening volume are not established. Three clips do not establish all244audioavailability. A separate input and predictive protocol is required.'}
    report.write_text(json.dumps(result, indent=2))
    print('Three real aligned audio feature/repeatability probes passed', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
