"""Waveform/cache checks, independent RMS oracle and fresh audio-source replays."""
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits

import extract_stimulus_audio as run


def main():
    plan, rows = run.load()
    path = run.OUT / 'features.npz'
    stamp = json.loads((run.OUT / 'feature_stamp.json').read_text())
    assert stamp['protocol_sha256'] == run.video.feature.sha(run.PROTOCOL)
    assert stamp['features_sha256'] == run.video.feature.sha(path)
    report = json.loads((run.FEASIBILITY / 'aligned_preflight.json').read_text())
    probes = {r['video'] for r in report['real_clips']}
    replayed, available_total = [], 0
    with np.load(path, allow_pickle=False) as combined:
        assert combined['mean'].shape == (244, 136) and combined['sequence'].shape == (244, 680)
        np.testing.assert_array_equal(combined['video'], [r['video'] for r in rows])
        for i, row in enumerate(rows):
            cached_path = run.cache_path(i)
            record = json.loads(cached_path.with_suffix('.json').read_text())
            assert all(record[k] == v for k, v in run.stamp(row).items())
            assert record['cache_sha256'] == run.video.feature.sha(cached_path)
            with np.load(cached_path, allow_pickle=False) as cached:
                assert cached['video'].item() == row['video']
                values, available = cached['waveform'], bool(cached['available'])
                duration = float(cached['decoded_duration_s'])
                assert abs(duration - float(row['duration_s'])) <= .05
                assert values.dtype == np.float32 and np.isfinite(values).all()
                assert hashlib.sha256(values.astype('<f4').tobytes()).hexdigest() == record['waveform_sha256']
                if available:
                    assert len(values) == int(round(min(duration,10.) * 48000))
                    feature = run.audio.features(values)
                    for name in ['mean', 'sequence']:
                        np.testing.assert_array_equal(feature[name], cached[name])
                    # Explicit framed dot products, independent of SciPy STFT and vectorized windows.
                    frame_db = [10*np.log10(max(float(np.dot(part,part))/1200,1e-12))
                        for start in range(0,len(values)-1200+1,480)
                        for part in [values[start:start+1200].astype(float)]]
                    np.testing.assert_allclose(np.mean(frame_db),cached['mean'][128],rtol=0,atol=1e-10)
                    available_total += 1
                else:
                    assert values.size == 0 and np.isnan(cached['mean']).all() and np.isnan(cached['sequence']).all()
                assert bool(combined['available'][i]) == available
                for name in ['mean','sequence']:
                    np.testing.assert_array_equal(combined[name][i],cached[name])
                if i%12==0 or i==len(rows)-1 or row['video'] in probes or not available:
                    with run.video.transient_clip(row,'acoustic_verify_') as source:
                        info = run.audio.inspect(source)
                        assert info['has_audio'] == available and abs(info['duration_s']-duration) <= .05
                        if available:
                            replay = run.audio.decode(source,info['duration_s'])
                            np.testing.assert_allclose(replay,values,rtol=0,atol=1e-7)
                    replayed.append(row['video'])
                    print('Replayed acoustic clip',i+1,flush=True)
    assert available_total == stamp['available_clips']
    assert plan['source_hashes'] == run.hashes()
    result = {'passed': True, 'protocol_sha256': run.video.feature.sha(run.PROTOCOL),
        'features_sha256': stamp['features_sha256'], 'all_clips':244, 'available_clips':available_total,
        'all_cache_hashes_keys_samples_availability_and_combined_features_verified':True,
        'all_available_features_recomputed_from_private_waveforms':True,
        'all_available_global_RMS_features_checked_by_independent_dot_product_oracle':True,
        'fresh_source_replayed_clips':replayed, 'waveform_replay_absolute_tolerance':1e-7,
        'source_hashes_unchanged':True,'target_columns_read':[],'predictive_performance_computed':False,
        'original_containers_or_frames_retained':False,'processed_mono_waveforms_retained_privately':True}
    (run.OUT/'feature_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
