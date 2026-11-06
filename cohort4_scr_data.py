"""Extract and verify the fixed SCR extension on development recordings only."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits
import cohort4_duration_data as duration
import scr_features as scr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/scr'
CACHE = OUT / 'features'


def hashes():
    return {**duration.hashes(), **{n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest()
        for n in ['scr_features.py', 'cohort4_scr_data.py']}}


LOADED_HASHES = hashes()


def stamp(pid):
    raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
    parent = duration.extractor.OUT / f'{pid}.csv'
    return {'source_hashes': hashes(), 'raw_size': raw.stat().st_size, 'raw_mtime': raw.stat().st_mtime_ns,
        'duration_features_sha256': hashlib.sha256(parent.read_bytes()).hexdigest(),
        'libraries': {n: importlib.metadata.version(n) for n in ['numpy', 'scipy', 'pyedflib']}}


def extract():
    duration.load_data()  # Verify parent timings, measured offsets, raw binding and reserved-ID isolation first.
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    for pid in plan['development_ids']:
        assert hashes() == LOADED_HASHES
        cache = CACHE / f'{pid}.csv'
        meta = cache.with_suffix('.json')
        current = stamp(pid)
        if cache.exists() and meta.exists():
            old = json.loads(meta.read_text())
            if all(old.get(k) == v for k, v in current.items()) and old.get('features_sha256') == hashlib.sha256(cache.read_bytes()).hexdigest():
                continue
        raw = ROOT / 'sample/PREPROCESSED' / pid / f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        timing = pd.read_csv(duration.extractor.OUT / f'{pid}.csv')
        rows = []
        with pyedflib.EdfReader(str(raw)) as reader:
            labels = reader.getSignalLabels()
            assert 'GSR' in labels
            index = labels.index('GSR')
            assert reader.getPhysicalDimension(index) in ['uV', 'µV']
            signal = reader.readSignal(index)
            fs = reader.getSampleFrequency(index)
            for trial in timing.itertuples():
                values = scr.features(signal, fs, trial.start_s, trial.used_duration_s) if np.isfinite(trial.start_s) else {
                    **dict.fromkeys(scr.FEATURES, np.nan), **dict.fromkeys(scr.QUALITY, 0.)}
                rows.append({'participant_id': pid, 'day': 1, 'start_marker': trial.start_marker,
                    'scr_start_s': trial.start_s, 'scr_end_s': trial.end_s, 'scr_used_duration_s': trial.used_duration_s, **values})
        assert hashes() == LOADED_HASHES
        table = pd.DataFrame(rows)
        temporary = cache.with_suffix('.tmp.csv')
        table.to_csv(temporary, index=False)
        temporary.replace(cache)
        current['features_sha256'] = hashlib.sha256(cache.read_bytes()).hexdigest()
        meta.write_text(json.dumps(current, indent=2))
        print('SCR features', pid, len(table), 'video', int(table.scr_quality.sum()),
            'baseline', int(table.scr_baseline_quality.sum()), flush=True)


def load_data():
    frame, parent, _ = duration.load_data()
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    tables = []
    for pid in plan['development_ids']:
        cache = CACHE / f'{pid}.csv'
        meta = json.loads(cache.with_suffix('.json').read_text())
        assert all(meta.get(k) == v for k, v in stamp(pid).items())
        assert meta['features_sha256'] == hashlib.sha256(cache.read_bytes()).hexdigest()
        table = pd.read_csv(cache)
        assert table.participant_id.eq(pid).all() and table.day.eq(1).all() and not table.start_marker.duplicated().any()
        assert not np.isinf(table[scr.FEATURES].to_numpy()).any()
        assert table[scr.QUALITY].isin([0, 1]).all().all()
        assert table.loc[table.scr_quality.eq(0), scr.PHASIC].isna().all().all()
        assert table.loc[table.scr_baseline_quality.eq(0), scr.PRE + scr.RELATIVE].isna().all().all()
        original = pd.read_csv(duration.extractor.OUT / f'{pid}.csv')
        m = table.merge(original, on=['participant_id', 'day', 'start_marker'], validate='one_to_one')
        assert len(m) == len(table) == len(original)
        for a, b in [('scr_start_s', 'start_s'), ('scr_end_s', 'end_s'), ('scr_used_duration_s', 'used_duration_s')]:
            np.testing.assert_allclose(m[a], m[b], rtol=0, atol=1e-10, equal_nan=True)
        tables.append(table)
    for pid in plan['reserved_test_ids']:
        assert not (CACHE / f'{pid}.csv').exists()
    keys = ['participant_id', 'day', 'start_marker']
    frame = frame.merge(pd.concat(tables, ignore_index=True), on=keys, validate='one_to_one', how='left')
    assert len(frame) == 1427 and frame.scr_quality.notna().all()
    result = {'passed': True, 'development_ids': 32, 'development_trials': len(frame),
        'video_scr_rows': int(frame.scr_quality.sum()), 'prebaseline_rows': int(frame.scr_baseline_quality.sum()),
        'source_hashes': hashes(), 'parent_feature_verification': parent, 'reserved_ids_processed': False,
        'scope': 'All primary trials retained; measured pre-offset windows only; fixed deconvolution; no ratings used in extraction'}
    return frame, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['extract', 'verify'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == 'extract':
            extract()
        else:
            _, result = load_data()
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / 'feature_verification.json').write_text(json.dumps(result, indent=2))
            print(json.dumps({k: v for k, v in result.items() if k not in ['source_hashes', 'parent_feature_verification']}, indent=2))
