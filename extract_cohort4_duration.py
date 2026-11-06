"""Extract measured-duration physiology and safe six-second EEG tensors, without labels."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import mne
import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits
import cohort4_signal_data as source
import duration_physiology as physiology
import eegnet_features as tensors
from cardio_pupil import packed_pupil_times

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/duration/features'


def signature():
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['extract_cohort4_duration.py','duration_physiology.py',
        'eegnet_features.py','cohort4_signal_data.py','cohort4_protocol.json','clean_signals.py','cardio_pupil.py','breathing_gaze.py','process.py'])).hexdigest()


LOADED_SIGNATURE=signature()


def gaze_data(reader,mapping,n_master,master_fs):
    empty=(np.array([]),np.empty((2,0)))
    output={'pupil':empty,'eye':(np.array([]),np.empty((2,0)),np.empty((2,0)),np.empty((2,0,3)))}
    gaze=next((spec for stream in mapping['stream_map'].values() for name,spec in stream.items() if name.lower()=='gaze'),None)
    if gaze is None:return output
    correction=gaze['correction'];idx=gaze.get('channel_indices')
    if idx is None:idx=list(range(gaze['channel_ranges'][0],gaze['channel_ranges'][1]+1))
    lookup={c['name']:i for c,i in zip(correction['Channels'],idx)}
    pupil=['pupildiameter_left','pupildiameter_right']
    full=['gaze_x','gaze_y']+pupil+[f'opticalaxis{axis}_{side}' for side in ['left','right'] for axis in ['x','y','z']]
    def values(names):
        count=min(int(reader.getNSamples()[lookup[n]]) for n in names)
        times,filler,stop=packed_pupil_times(n_master,master_fs,correction['EffectiveSamplingFrequency'],correction.get('OnsetSeconds',0),count)
        return times,{n:reader.readSignal(lookup[n],0,stop)[filler:] for n in names}
    if all(n in lookup for n in pupil):
        assert all(reader.getPhysicalDimension(lookup[n])=='mm' for n in pupil)
        times,v=values(pupil);output['pupil']=(times,np.asarray([v[n] for n in pupil]))
    if all(n in lookup for n in full):
        times,v=values(full);direction=np.stack([np.column_stack([v[f'opticalaxis{axis}_{side}'] for axis in ['x','y','z']]) for side in ['left','right']])
        output['eye']=(times,np.asarray([v[n] for n in full[:2]]),np.asarray([v[n] for n in pupil]),direction)
    return output


def extract(ids):
    OUT.mkdir(parents=True,exist_ok=True);plan=json.loads((ROOT/'cohort4_protocol.json').read_text())
    assert set(ids).issubset(plan['development_ids']) and set(ids).isdisjoint(plan['reserved_test_ids'])
    sizes=json.loads((ROOT/'out/cohort4/download_download_plan.json').read_text())['file_sizes']
    libraries={n:importlib.metadata.version(n) for n in ['numpy','scipy','mne','pyedflib']}
    for pid in ids:
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        files=[name for name in sizes if Path(name).parent.name==pid]
        while not all((ROOT/'sample'/name).exists() and (ROOT/'sample'/name).stat().st_size==sizes[name] for name in files):
            assert signature()==LOADED_SIGNATURE;time.sleep(5)
        assert signature()==LOADED_SIGNATURE
        stamp={'source':LOADED_SIGNATURE,'raw_size':raw.stat().st_size,'raw_mtime':raw.stat().st_mtime_ns,
            'metadata_sha256':hashlib.sha256(raw.with_name(f'{pid}_day-1_metadata.json').read_bytes()).hexdigest(),
            'record_map_sha256':hashlib.sha256(raw.with_suffix('.record_map').read_bytes()).hexdigest(),'libraries':libraries}
        assert stamp['metadata_sha256']==plan['metadata_sha256'][pid]
        cache=OUT/f'{pid}.csv';tensor_path=OUT/f'{pid}.npz';meta=cache.with_suffix('.json')
        if cache.exists() and tensor_path.exists() and meta.exists():
            previous=json.loads(meta.read_text())
            if all(previous.get(k)==v for k,v in stamp.items()) and previous.get('features_sha256')==hashlib.sha256(cache.read_bytes()).hexdigest() and previous.get('tensors_sha256')==hashlib.sha256(tensor_path.read_bytes()).hexdigest():continue
        mapping=json.loads(raw.with_suffix('.record_map').read_text());eeg_spec=mapping['stream_map']['0']['eeg'];indices=eeg_spec.get('channel_indices')
        if indices is None:indices=list(range(eeg_spec['channel_ranges'][0],eeg_spec['channel_ranges'][1]+1))
        timing=source.recorded_timing(pid);rows=[];brain=[];brain_quality=[]
        with pyedflib.EdfReader(str(raw)) as reader:
            labels=reader.getSignalLabels();names=[labels[i] for i in indices];fs=reader.getSampleFrequency(indices[0])
            assert all(reader.getSampleFrequency(i)==fs for i in indices)
            n_master=min(int(reader.getNSamples()[indices[0]]),mapping.get('TotalSamples',int(reader.getNSamples()[indices[0]])))
            streams={}
            for label in ['GSR','ECG','Resp']:
                if label in labels:
                    i=labels.index(label)
                    if label=='GSR':assert reader.getPhysicalDimension(i) in ['uV','µV']
                    if label=='Resp':assert reader.getPhysicalDimension(i)=='AU'
                    streams[label]=(reader.readSignal(i),reader.getSampleFrequency(i))
                else:streams[label]=(np.array([]),fs)
            gaze=gaze_data(reader,mapping,n_master,fs)
            eeg=mne.io.read_raw_bdf(raw,preload=False,include=names,verbose='ERROR');assert eeg.info['sfreq']==fs
            factor={'uV':1,'µV':1,'mV':1000,'V':1e6}[reader.getPhysicalDimension(indices[0])]
            np.testing.assert_allclose(eeg.get_data(picks=[names[0]],start=0,stop=100,units='uV')[0],reader.readSignal(indices[0],0,100)*factor,atol=1e-7)
            for _,trial in timing.iterrows():
                start=trial.raw_start_s;end=trial.raw_end_s
                values={c:np.nan for c in source.FEATURES};values.update({q:0. for q in source.QUALITY})
                tensor=np.zeros((32,1500),dtype=np.float32);tq=0.;duration=0.
                if pd.notna(start) and pd.notna(end):
                    first=round(start*fs);stop=min(first+round(10*fs),int(np.floor((end-.05)*fs)),int(n_master))
                    duration=(stop-first)/fs
                    assert stop/fs<=end-.05+1e-9
                    if duration>=6:
                        x=eeg.get_data(picks=names,start=first,stop=stop,units='uV')
                        ef,eq=physiology.eeg(x,names,fs,duration)
                        g,gf=streams['GSR'];gf_values,gq=physiology.eda(physiology.samples(g,gf,start-2,duration+2),gf,duration)
                        c,cf=streams['ECG'];cf_values,cq=physiology.ecg(physiology.samples(c,cf,start,duration),cf,duration)
                        p_times,p_eyes=gaze['pupil'];pf,pq=physiology.pupil(p_times,p_eyes,start,duration)
                        r,rf=streams['Resp'];rv,rq=physiology.respiration(physiology.samples(r,rf,start,duration),rf,duration)
                        e_times,xy,eyes,directions=gaze['eye'];ev,eyeq=physiology.eye(e_times,xy,eyes,directions,start,duration)
                        for columns,feature in [(physiology.old_eeg.E_COLS,ef),(physiology.old_eeg.G_COLS,gf_values),
                            (physiology.old_cardio.ECG_COLS,cf_values),(physiology.old_cardio.PUPIL_COLS,pf),
                            (physiology.old_body.RESP_COLS,rv),(physiology.old_body.EYE_COLS,ev)]:values.update(dict(zip(columns,feature)))
                        values.update(dict(zip(source.QUALITY,[eq,gq,cq,pq,rq,eyeq])))
                        if all(c in names for c in tensors.CHANNELS):tensor,tq=tensors.preprocess(x[[names.index(c) for c in tensors.CHANNELS]],fs)
                rows.append({'participant_id':pid,'day':1,'start_marker':int(trial.start_marker),
                    'start_s':start,'end_s':end,'used_duration_s':duration,'tensor_quality':tq,**values})
                brain.append(tensor);brain_quality.append(tq)
            eeg.close()
        assert signature()==LOADED_SIGNATURE
        frame=pd.DataFrame(rows);temporary=cache.with_suffix('.tmp.csv');frame.to_csv(temporary,index=False);temporary.replace(cache)
        tmp=OUT/f'{pid}.tmp.npz';np.savez_compressed(tmp,eeg=np.asarray(brain),quality=np.asarray(brain_quality),
            marker=frame.start_marker.to_numpy(),start_s=frame.start_s.to_numpy(),end_s=frame.end_s.to_numpy())
        tmp.replace(tensor_path);stamp['features_sha256']=hashlib.sha256(cache.read_bytes()).hexdigest();stamp['tensors_sha256']=hashlib.sha256(tensor_path.read_bytes()).hexdigest()
        meta.write_text(json.dumps(stamp,indent=2))
        print(f'Measured-duration features {pid}: {len(rows)} events, EEG {frame.clean_eeg_quality.mean():.3f}, EDA {frame.clean_gsr_quality.mean():.3f}, tensors {np.mean(brain_quality):.3f}',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--persons',nargs='*');args=parser.parse_args()
    with threadpool_limits(limits=1):extract(args.persons or json.loads((ROOT/'cohort4_protocol.json').read_text())['development_ids'])
