"""Verify measured-duration feature/tensor caches against the unchanged primary trials."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyedflib
import cohort4_signal_data as fixed
import extract_cohort4_duration as extractor

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/duration'


def hashes():
    return {**fixed.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
        ['cohort4_duration_data.py','extract_cohort4_duration.py','duration_physiology.py','eegnet_features.py']}}


LOADED_HASHES=hashes()


def wait_for_caches():
    plan=json.loads((ROOT/'cohort4_protocol.json').read_text());last=-1
    while True:
        count=sum(all((extractor.OUT/f'{pid}{suffix}').exists() for suffix in ['.csv','.npz','.json']) for pid in plan['development_ids'])
        if count==len(plan['development_ids']):return
        if count!=last:print('Waiting for measured-duration bundles',count,'/',len(plan['development_ids']),flush=True);last=count
        assert hashes()==LOADED_HASHES;time.sleep(5)


def load_data(ids=None,load_tensors=False):
    frame,plan=fixed.context.load_data();requested=plan['development_ids'] if ids is None else ids
    assert requested and set(requested).issubset(plan['development_ids']) and set(requested).isdisjoint(plan['reserved_test_ids'])
    frame=frame.loc[frame.participant_id.isin(requested)].copy();tables=[];timings=[];arrays=[];offset=0;libraries=None
    for pid in requested:
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        cache=extractor.OUT/f'{pid}.csv';tensor=cache.with_suffix('.npz');meta=json.loads(cache.with_suffix('.json').read_text())
        assert meta['source']==extractor.signature() and meta['raw_size']==raw.stat().st_size and meta['raw_mtime']==raw.stat().st_mtime_ns
        assert meta['metadata_sha256']==hashlib.sha256(raw.with_name(f'{pid}_day-1_metadata.json').read_bytes()).hexdigest()==plan['metadata_sha256'][pid]
        assert meta['record_map_sha256']==hashlib.sha256(raw.with_suffix('.record_map').read_bytes()).hexdigest()
        assert meta['features_sha256']==hashlib.sha256(cache.read_bytes()).hexdigest() and meta['tensors_sha256']==hashlib.sha256(tensor.read_bytes()).hexdigest()
        if libraries is None:libraries=meta['libraries']
        else:assert libraries==meta['libraries']
        table=pd.read_csv(cache);timing=fixed.recorded_timing(pid)
        assert table.participant_id.eq(pid).all() and table.day.eq(1).all() and not table.start_marker.duplicated().any()
        m=table.merge(timing,on=['participant_id','start_marker'],validate='one_to_one');assert len(m)==len(table)==len(timing)
        np.testing.assert_allclose(m.start_s,m.raw_start_s,atol=1e-9,equal_nan=True)
        np.testing.assert_allclose(m.end_s,m.raw_end_s,atol=1e-9,equal_nan=True)
        mapping=json.loads(raw.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        first=mapping.get('channel_indices',[None])[0]
        if first is None:first=mapping['channel_ranges'][0]
        with pyedflib.EdfReader(str(raw)) as reader:fs=reader.getSampleFrequency(first);end=reader.getNSamples()[first]/fs
        use=m.used_duration_s.ge(6)
        stops=(np.rint(m.loc[use,'start_s']*fs)+np.rint(m.loc[use,'used_duration_s']*fs))/fs
        assert (stops<=m.loc[use,'end_s']-.05+1e-9).all() and (stops<=end+1e-9).all()
        assert m.used_duration_s.between(0,10).all() and not np.isinf(table[fixed.FEATURES].to_numpy()).any()
        assert table[fixed.QUALITY+['tensor_quality']].ge(0).all().all() and table[fixed.QUALITY+['tensor_quality']].le(1).all().all()
        with np.load(tensor,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['marker'],table.start_marker)
            np.testing.assert_allclose(z['quality'],table.tensor_quality,atol=1e-12)
            np.testing.assert_allclose(z['start_s'],table.start_s,atol=1e-9,equal_nan=True)
            np.testing.assert_allclose(z['end_s'],table.end_s,atol=1e-9,equal_nan=True)
            if load_tensors:
                x=z['eeg'];assert x.shape==(len(table),32,1500) and np.isfinite(x).all();arrays.append(x)
        table=table.copy();table['tensor_index']=np.arange(len(table))+offset;offset+=len(table)
        tables.append(table.rename(columns={'start_s':'feature_start_s','end_s':'feature_end_s'}));timings.append(timing)
    frame=frame.merge(pd.concat(timings,ignore_index=True),on=['participant_id','start_marker'],validate='one_to_one',how='left')
    frame=frame.merge(pd.concat(tables,ignore_index=True),on=['participant_id','day','start_marker'],validate='one_to_one',how='left')
    assert frame.presentation_progress.notna().all() and frame.used_duration_s.notna().all()
    assert abs(frame.loc[frame.feature_start_s.notna(),'start_s']-frame.loc[frame.feature_start_s.notna(),'feature_start_s']).le(.05).all()
    if ids is None:assert len(frame)==1427 and frame.participant_id.nunique()==32
    info={'passed':True,'development_ids':len(requested),'development_trials':len(frame),'metadata_events':offset,
        'sensory_available_rows':int(frame[fixed.SENSORY].notna().any(axis=1).sum()),'tensor_available_rows':int(frame.tensor_quality.gt(0).sum()),
        'short_video_rows':int(frame.used_duration_s.lt(10).sum()),'quality':frame[fixed.QUALITY+['tensor_quality']].mean().to_dict(),
        'actual_offset_guard_s':.05,'window_cap_s':10,'tensor_window_s':6,'feature_libraries':libraries,
        'source_hashes':hashes(),'reserved_ids_processed':False,'scope':'Unchanged complete-trial benchmark; measured-duration signals, no post-video samples and no target-row exclusions'}
    return frame,info,np.concatenate(arrays) if load_tensors else None


if __name__=='__main__':
    wait_for_caches();frame,info,_=load_data();assert hashes()==LOADED_HASHES
    frame.to_csv(OUT/'development_features.csv',index=False);(OUT/'feature_verification.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({k:v for k,v in info.items() if k!='source_hashes'},indent=2))
