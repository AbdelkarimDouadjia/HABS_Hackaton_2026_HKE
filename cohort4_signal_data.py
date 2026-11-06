"""Audit fixed-window signal caches and retain every cohort-4 primary trial."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyedflib
import breathing_gaze as extra_signals
import breathing_gaze_study as body
import cardio_pupil
import cohort4_context_study as context
import spatial_features
from process import paired_intervals
from marker_context import intended_context

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4'
FEATURES=body.GROUPS['fusion']
QUALITY=body.context.previous.GROUPS['quality']+body.QUALITY
TIMING=['actual_video_duration_s','presentation_progress','within_block_position']
SENSORY=[c for c in FEATURES if c not in QUALITY]


def hashes():
    return {**context.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
        ['cohort4_signal_data.py','extract_cohort4.py','clean_signals.py','spatial_features.py','cardio_pupil.py','breathing_gaze.py']}}


LOADED_HASHES=hashes()


def paths(pid):
    return [OUT/'base'/f'{pid}.csv',OUT/'cardio'/f'{pid}.csv',extra_signals.OUT/f'{pid}.csv',
            ROOT/'out/spatial/covariances'/f'{pid}.npz']


def wait_for_caches():
    ids=json.loads((ROOT/'cohort4_protocol.json').read_text())['development_ids'];last=-1
    while True:
        ready=sum(all(p.exists() and p.with_suffix('.json').exists() for p in paths(pid)) for pid in ids)
        if ready==len(ids):return
        if ready!=last:print('Waiting for cohort-4 feature bundles',ready,'/',len(ids),flush=True);last=ready
        assert hashes()==LOADED_HASHES;time.sleep(5)


def recorded_timing(pid):
    raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
    metadata=json.loads(raw.with_name(f'{pid}_day-1_metadata.json').read_text())
    origin=metadata['dataset_export']['segments']['emotion-video']['metadata_time_origin_s']
    events=pd.DataFrame([{'start_marker':e['marker_id'],'metadata_start_s':e['onset_s']-origin}
                        for e in metadata['events'] if e['trial_type']=='emotion_video']).sort_values('metadata_start_s')
    assert not events.start_marker.duplicated().any()
    events['intended_emotion']=intended_context(events)
    events['presentation_progress']=np.arange(len(events))/max(len(events)-1,1)
    block=events.intended_emotion.ne(events.intended_emotion.shift()).cumsum()
    events['within_block_position']=events.groupby(block).cumcount()
    lookup=pd.read_csv(ROOT/'sample/markers.csv');lookup=lookup.loc[lookup['Start Marker']>=10100]
    ends=dict(zip(lookup['Start Marker'],lookup['End Marker']))
    mapping=json.loads(raw.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
    first=mapping.get('channel_indices',[None])[0]
    if first is None:first=mapping['channel_ranges'][0]
    with pyedflib.EdfReader(str(raw)) as reader:
        on,_,code=reader.readAnnotations();pairs=list(paired_intervals(on,code,ends))
        duration=reader.getNSamples()[first]/reader.getSampleFrequency(first)
    table=pd.DataFrame(pairs,columns=['raw_start_s','raw_end_s','start_marker'])
    assert not table.start_marker.duplicated().any()
    events=events.merge(table,on='start_marker',how='left',validate='one_to_one')
    present=events.raw_start_s.notna()
    assert abs(events.loc[present,'raw_start_s']-events.loc[present,'metadata_start_s']).le(.05).all()
    events['actual_video_duration_s']=events.raw_end_s-events.raw_start_s
    events['safe_video_duration_s']=np.minimum(10,events.actual_video_duration_s-.05)
    events['fixed10_safe']=present&events.raw_start_s.ge(2)&events.safe_video_duration_s.ge(10)&(events.raw_start_s+10).le(duration)
    events['participant_id']=pid
    return events.drop(columns='intended_emotion')


def load_data(ids=None):
    frame,plan=context.load_data();requested=plan['development_ids'] if ids is None else ids
    assert requested and set(requested).issubset(plan['development_ids']) and set(requested).isdisjoint(plan['reserved_test_ids'])
    frame=frame.loc[frame.participant_id.isin(requested)].copy();tables=[];timing=[];eligible=0
    base_source=hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['clean_signals.py','process.py','enhanced_features.py'])).hexdigest()
    for pid in requested:
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        assert hashlib.sha256(raw.with_name(f'{pid}_day-1_metadata.json').read_bytes()).hexdigest()==plan['metadata_sha256'][pid]
        base_path,cardio_path,eye_path,parent=paths(pid);size=raw.stat().st_size;mtime=raw.stat().st_mtime_ns
        assert json.loads(parent.with_suffix('.json').read_text())=={'source':spatial_features.signature(),'size':size,'mtime':mtime}
        assert json.loads(base_path.with_suffix('.json').read_text())=={'source_hash':base_source,'size':size,'mtime':mtime}
        assert json.loads(cardio_path.with_suffix('.json').read_text())=={'source':cardio_pupil.source_signature(),'size':size,'mtime':mtime}
        assert json.loads(eye_path.with_suffix('.json').read_text())=={'source':extra_signals.signature(),'size':size,'mtime':mtime,
            'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        base=pd.read_csv(base_path);cardio=pd.read_csv(cardio_path);eye=pd.read_csv(eye_path)
        with np.load(parent,allow_pickle=False) as z:
            keys=pd.DataFrame({'start_marker':z['marker'],'start_s':z['start_s'],'end_s':z['end_s']});eligible+=len(keys)
        for table in [base,cardio,eye]:
            assert table.participant_id.eq(pid).all() and not table.start_marker.duplicated().any()
            joined=keys.merge(table[['start_marker','start_s','end_s']],on='start_marker',validate='one_to_one',suffixes=('_raw','_cache'))
            assert len(joined)==len(keys)==len(table)
            np.testing.assert_allclose(joined[['start_s_raw','end_s_raw']],joined[['start_s_cache','end_s_cache']],atol=1e-8)
        merge=['participant_id','start_marker']
        combined=base.merge(cardio[merge+body.context.previous.GROUPS['new']],on=merge,validate='one_to_one')
        combined=combined.merge(eye[merge+extra_signals.RESP_COLS+extra_signals.EYE_COLS+['resp_quality','eye_quality']],on=merge,validate='one_to_one')
        tables.append(combined[merge+['start_s','end_s']+FEATURES].rename(columns={'start_s':'feature_start_s','end_s':'feature_end_s'}))
        timing.append(recorded_timing(pid))
    frame=frame.merge(pd.concat(timing,ignore_index=True),on=['participant_id','start_marker'],validate='one_to_one',how='left')
    frame=frame.merge(pd.concat(tables,ignore_index=True),on=['participant_id','start_marker'],validate='one_to_one',how='left')
    assert frame.presentation_progress.notna().all() and frame.cohort.eq(4).all()
    available=frame.feature_start_s.notna()
    assert abs(frame.loc[available,'start_s']-frame.loc[available,'feature_start_s']).le(.05).all()
    unsafe=~frame.fixed10_safe|~available
    frame.loc[unsafe,FEATURES]=np.nan;frame[QUALITY]=frame[QUALITY].fillna(0.)
    assert not frame.duplicated(['participant_id','day','start_marker']).any()
    if ids is None:assert len(frame)==1427 and frame.participant_id.nunique()==32
    info={'passed':True,'development_ids':len(requested),'development_trials':len(frame),'cached_paired_windows':eligible,
        'fixed10_safe_primary_rows':int((~unsafe).sum()),'prior_fallback_rows':int(unsafe.sum()),'features':len(FEATURES),
        'actual_short_video_rows':int(frame.actual_video_duration_s.lt(10.05).sum()),
        'timing_max_error_s':float(abs(frame.raw_start_s-frame.metadata_start_s).max()),
        'scope':'Every complete official primary trial retained; fixed-ten-second features masked if measured video offset lacks a 50 ms guard or prebaseline is unavailable',
        'quality':frame[QUALITY].mean().to_dict(),'reserved_signal_ids_processed':False,'source_hashes':hashes()}
    return frame,info


if __name__=='__main__':
    wait_for_caches();frame,info=load_data();assert hashes()==LOADED_HASHES
    frame.to_csv(OUT/'development_signal_features.csv',index=False)
    (OUT/'feature_verification.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
