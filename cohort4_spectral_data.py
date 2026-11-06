"""Verify spectral caches and join them without removing any primary target rows."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyedflib
import cohort4_loss_study as source
import extract_cohort4_spectra as extractor
import spectral_features as spectral

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/spectral'
PARAMETER_COLUMNS = [f'spec_r{r}_{name}' for r in range(3) for name in spectral.PARAMETERS]
FIT_COLUMNS = [f'spec_r{r}_{name}' for r in range(3) for name in spectral.FIT_QUALITY]
EEG_QUALITY_COLUMNS = [f'spec_r{r}_eeg_quality' for r in range(3)]


def hashes():
    names = ['cohort4_spectral_data.py', 'extract_cohort4_spectra.py', 'spectral_features.py', 'requirements-spectral.txt']
    return {**source.hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}}


LOADED_HASHES = hashes()


def wait_for_caches():
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    previous = -1
    while True:
        count = sum(all((extractor.OUT / f'{pid}{suffix}').exists() for suffix in ['.npz', '.json']) for pid in plan['development_ids'])
        if count == len(plan['development_ids']):
            return
        if count != previous:
            print('Waiting for spectral bundles', count, '/', len(plan['development_ids']), flush=True)
            previous = count
        assert hashes() == LOADED_HASHES
        time.sleep(5)


def load_data(ids=None):
    frame, original_verification, plan = source.load_data()
    requested = plan['development_ids'] if ids is None else ids
    assert requested and set(requested).issubset(plan['development_ids']) and set(requested).isdisjoint(plan['reserved_test_ids'])
    frame = frame.loc[frame.participant_id.isin(requested)].copy()
    powers, tables, libraries = [], [], None
    offset = 0
    for pid in requested:
        cache = extractor.OUT / f'{pid}.npz'
        stamp = json.loads(cache.with_suffix('.json').read_text())
        expected = extractor.stamp(pid)
        assert all(stamp.get(key) == value for key, value in expected.items())
        assert stamp['cache_sha256'] == extractor.sha(cache)
        assert stamp['metadata_sha256'] == plan['metadata_sha256'][pid]
        if libraries is None:
            libraries = stamp['libraries']
        else:
            assert libraries == stamp['libraries']
        timing = extractor.timing_source.recorded_timing(pid)
        with np.load(cache, allow_pickle=False) as z:
            marker = z['marker']
            start, end, duration = z['start_s'], z['end_s'], z['duration_s']
            power, params, fit, quality = z['power'], z['parameters'], z['fit_quality'], z['eeg_quality']
            n = len(marker)
            assert n == len(timing) == stamp['events']
            np.testing.assert_array_equal(marker, timing.start_marker)
            np.testing.assert_array_equal(z['frequencies'], spectral.FREQUENCIES)
            np.testing.assert_allclose(start, timing.raw_start_s, rtol=0, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(end, timing.raw_end_s, rtol=0, atol=1e-10, equal_nan=True)
            assert power.shape == (n, 3, len(spectral.FREQUENCIES)) and params.shape == (n, 3, len(spectral.PARAMETERS))
            assert fit.shape == (n, 3, len(spectral.FIT_QUALITY)) and quality.shape == (n, 3)
            assert not np.isinf(power).any() and not np.isinf(params).any() and not np.isinf(fit).any()
            assert np.isfinite(quality).all() and np.all((quality >= 0) & (quality <= 1))
            valid_power = np.isfinite(power).all(axis=2)
            assert not (np.isfinite(power).any(axis=2) & ~valid_power).any()
            assert (power[valid_power] > 0).all()
            assert int(np.isfinite(params[:, :, 1]).sum()) == stamp['finite_regional_fits']
            raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
            mapping = json.loads(raw.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
            index = mapping.get('channel_indices', [None])[0]
            if index is None:
                index = mapping['channel_ranges'][0]
            with pyedflib.EdfReader(str(raw)) as reader:
                fs = reader.getSampleFrequency(index)
                n_master = min(int(reader.getNSamples()[index]), mapping.get('TotalSamples', int(reader.getNSamples()[index])))
            present = np.isfinite(start) & np.isfinite(end)
            first = np.rint(start[present] * fs)
            stop = np.minimum(np.minimum(first + round(10 * fs), np.floor((end[present] - .05) * fs)), n_master)
            expected_duration = np.zeros(n)
            expected_duration[present] = (stop - first) / fs
            np.testing.assert_allclose(duration, expected_duration, rtol=0, atol=1e-10)
            assert np.all(stop / fs <= end[present] - .05 + 1e-9)
            assert np.all((duration >= 0) & (duration <= 10))
            assert np.isnan(power[duration < 6]).all() and np.isnan(params[duration < 6]).all()
            columns = {'participant_id': pid, 'day': 1, 'start_marker': marker,
                'spectral_index': np.arange(n) + offset, 'spectral_duration_s': duration}
            numeric = np.column_stack([params.reshape(n, -1), fit.reshape(n, -1), quality])
            for i, name in enumerate(PARAMETER_COLUMNS + FIT_COLUMNS + EEG_QUALITY_COLUMNS):
                columns[name] = numeric[:, i]
            tables.append(pd.DataFrame(columns))
            powers.append(power)
            offset += n
    combined = np.concatenate(powers)
    frame = frame.merge(pd.concat(tables, ignore_index=True), on=['participant_id', 'day', 'start_marker'], validate='one_to_one', how='left')
    assert frame.spectral_index.notna().all()
    frame['spectral_index'] = frame.spectral_index.astype(int)
    np.testing.assert_allclose(frame.spectral_duration_s, frame.used_duration_s, rtol=0, atol=1e-10)
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids']
    assert set(frame.participant_id).isdisjoint(forbidden)
    assert all(not (extractor.OUT / f'{pid}.npz').exists() for pid in forbidden)
    available = np.isfinite(frame[[f'spec_r{r}_exponent' for r in range(3)]].to_numpy())
    info = {'passed': True, 'development_ids': len(requested), 'development_trials': len(frame), 'metadata_events': len(combined),
        'primary_any_fit_rows': int(available.any(axis=1).sum()), 'primary_all_regions_fit_rows': int(available.all(axis=1).sum()),
        'source_hashes': hashes(), 'libraries': libraries, 'original_feature_verification': original_verification,
        'actual_offset_guard_s': .05, 'window_cap_s': 10, 'minimum_window_s': 6,
        'closed_or_reserved_ids_processed': False,
        'alpha_estimation_scope': 'No participant-wide alpha frequency cached. Model must estimate from powers[fold_frame.spectral_index], after held-ID/video exclusion; validation alignment is offline and label-free.'}
    return frame, combined, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--persons', nargs='*')
    args = parser.parse_args()
    if not args.persons:
        wait_for_caches()
    frame, powers, verified = load_data(args.persons)
    OUT.mkdir(parents=True, exist_ok=True)
    name = 'feature_verification.json' if not args.persons else 'pilot_feature_verification.json'
    (OUT / name).write_text(json.dumps(verified, indent=2))
    print(json.dumps({key: value for key, value in verified.items() if key not in ['source_hashes', 'original_feature_verification']}, indent=2))
