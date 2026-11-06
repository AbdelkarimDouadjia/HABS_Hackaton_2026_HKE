"""Video-only respiration and eye-motion proxies, without rating inputs."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter,detrend,find_peaks,resample_poly,sosfiltfilt,welch

from cardio_pupil import packed_pupil_times

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/breathing_gaze/features'
RESP_COLS=['resp_log_amplitude','resp_slope_relative','resp_early_late','resp_late_amp_ratio',
           'resp_velocity_relative','resp_peak_proxy','resp_spectral_proxy','resp_concentration',
           'resp_cycle_cv','resp_turning_fraction']
EYE_COLS=['eye_speed_median','eye_speed_p90','eye_speed_late_change','eye_motion_fraction','eye_dispersion',
          'eye_path_relative','eye_acceleration','eye_binocular_speed_agreement','gaze_iqr_x','gaze_iqr_y',
          'gaze_path_relative','pupil_dropout_proxy']


def signature():
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['breathing_gaze.py','cardio_pupil.py','process.py'])).hexdigest()


LOADED_SIGNATURE=signature()


def respiration_features(signal,fs):
    missing=np.full(len(RESP_COLS),np.nan);signal=np.asarray(signal,dtype=float)
    if len(signal)!=round(10*fs) or not np.isfinite(signal).all() or np.std(signal)<1e-8:return missing,0.
    if np.mean(np.diff(signal)==0)>.8:return missing,0.
    x=resample_poly(signal-np.median(signal),*Fraction(20/fs).limit_denominator(10000).as_integer_ratio(),padtype='line')[:200]
    amplitude=max(float(np.quantile(x,.9)-np.quantile(x,.1)),1e-8)
    t=np.arange(200)/20;slope=np.polyfit(t,x,1)[0]
    y=sosfiltfilt(butter(2,(.05,1.),btype='bandpass',fs=20,output='sos'),detrend(x),padlen=100)
    spread=max(float(np.quantile(y,.9)-np.quantile(y,.1)),1e-8)
    peaks,_=find_peaks(y,distance=16,prominence=.25*spread);intervals=np.diff(peaks)/20
    cycle_cv=float(np.std(intervals)/np.mean(intervals)) if len(intervals)>=2 else np.nan
    f,p=welch(y,fs=20,nperseg=200);band=(f>=.1)&(f<=1.)
    power=p[band];rate=f[band][np.argmax(power)]*60;concentration=float(power.max()/max(power.sum(),1e-12))
    early=np.quantile(y[20:90],.9)-np.quantile(y[20:90],.1)
    late=np.quantile(y[110:180],.9)-np.quantile(y[110:180],.1)
    values=[np.log1p(amplitude),slope/amplitude,(np.mean(x[100:180])-np.mean(x[20:100]))/amplitude,
            np.log((late+1e-8)/(early+1e-8)),np.mean(abs(np.diff(y)))*20/spread,len(peaks)*6.,rate,
            concentration,cycle_cv,np.mean(np.diff(y)[:-1]*np.diff(y)[1:]<0)]
    return np.asarray(values),1.


def eye_features(times,coordinates,pupils,directions,start):
    missing=np.full(len(EYE_COLS),np.nan);keep=(times>=start)&(times<start+10)
    if keep.sum()<200:return missing,0.
    t=times[keep]-start;xy=np.asarray(coordinates)[:,keep].T;pupil=np.asarray(pupils)[:,keep]
    direction=np.asarray(directions)[:,keep,:];norm=np.linalg.norm(direction,axis=2)
    good=np.isfinite(pupil)&(pupil>=1)&(pupil<=9)&np.isfinite(direction).all(axis=2)&(norm>=.5)&(norm<=1.5)
    bins=np.minimum((t*20).astype(int),199);traces=[];speeds=[];dispersions=[];coverage=[]
    for eye in range(2):
        trace=np.full((200,3),np.nan)
        for b in np.unique(bins):
            use=(bins==b)&good[eye]
            if use.sum()>=2:
                v=np.median(direction[eye,use],axis=0);length=np.linalg.norm(v)
                if length>.1:trace[b]=v/length
        valid=np.isfinite(trace).all(axis=1);quality=float(valid.mean());coverage.append(quality)
        if quality<.6:trace[:]=np.nan;valid[:]=False
        speed=np.full(199,np.nan);adjacent=valid[:-1]&valid[1:]
        speed[adjacent]=np.degrees(np.arccos(np.clip(np.sum(trace[:-1][adjacent]*trace[1:][adjacent],axis=1),-1,1)))*20
        if valid.any():
            center=np.median(trace[valid],axis=0);center/=np.linalg.norm(center)
            dispersions.append(float(np.median(np.degrees(np.arccos(np.clip(trace[valid]@center,-1,1))))))
        traces.append(trace);speeds.append(speed)
    usable=[s for s in speeds if np.isfinite(s).sum()>=80]
    if not usable:return missing,0.
    stack=np.asarray(usable);count=np.isfinite(stack).sum(axis=0)
    combined=np.divide(np.nansum(stack,axis=0),count,out=np.full(199,np.nan),where=count>0)
    valid=np.isfinite(combined);sample=combined[valid];clock=(np.arange(199)+.5)/20
    early=valid&(clock>=1)&(clock<4.5);late=valid&(clock>=5)&(clock<9)
    change=float(np.mean(combined[late])-np.mean(combined[early])) if early.any() and late.any() else np.nan
    dispersion=float(np.median(dispersions));adjacent=np.isfinite(combined[:-1])&np.isfinite(combined[1:])
    acceleration=float(np.median(abs(np.diff(combined)[adjacent]))*20) if adjacent.any() else np.nan
    agreement=np.nan;both=np.isfinite(speeds[0])&np.isfinite(speeds[1])
    if both.sum()>=80 and min(np.std(speeds[0][both]),np.std(speeds[1][both]))>1e-6:
        agreement=float(np.corrcoef(speeds[0][both],speeds[1][both])[0,1])
    grid=np.full((200,2),np.nan);gaze_good=good.any(axis=0)&np.isfinite(xy).all(axis=1)
    for b in np.unique(bins):
        use=(bins==b)&gaze_good
        if use.sum()>=2:grid[b]=np.median(xy[use],axis=0)
    available=np.isfinite(grid).all(axis=1);spread=np.full(2,np.nan);path=np.nan
    if available.sum()>=120:
        spread=np.quantile(grid[available],.75,axis=0)-np.quantile(grid[available],.25,axis=0)
        same=available[:-1]&available[1:]
        path=float(np.linalg.norm(np.diff(grid,axis=0)[same],axis=1).sum()/max(np.linalg.norm(spread),1e-8))
    values=[np.median(sample),np.quantile(sample,.9),change,np.mean(sample>30),dispersion,
            sample.sum()/20/max(dispersion,.1),acceleration,agreement,*spread,path,1-float(good.any(axis=0).mean())]
    return np.asarray(values),float(np.mean(coverage))


def extract(persons):
    OUT.mkdir(parents=True,exist_ok=True);assert signature()==LOADED_SIGNATURE
    covariance_signature=hashlib.sha256((ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    for person in persons:
        raw=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{person}.npz'
        assert json.loads(parent.with_suffix('.json').read_text())=={'source':covariance_signature,'size':raw.stat().st_size,'mtime':raw.stat().st_mtime_ns}
        stamp={'source':signature(),'size':raw.stat().st_size,'mtime':raw.stat().st_mtime_ns,
               'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        cache=OUT/f'{person}.csv';meta=cache.with_suffix('.json')
        if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:continue
        with np.load(parent,allow_pickle=False) as z:markers=z['marker'];starts=z['start_s'];ends=z['end_s']
        mapping=json.loads(raw.with_suffix('.record_map').read_text());rows=[]
        with pyedflib.EdfReader(str(raw)) as reader:
            labels=reader.getSignalLabels();eeg=mapping['stream_map']['0']['eeg']
            first=eeg.get('channel_indices',[None])[0]
            if first is None:first=eeg['channel_ranges'][0]
            master_fs=reader.getSampleFrequency(first);n_master=min(int(reader.getNSamples()[first]),mapping.get('TotalSamples',int(reader.getNSamples()[first])))
            respiration=np.array([]);resp_fs=master_fs
            if 'Resp' in labels:
                i=labels.index('Resp');assert reader.getPhysicalDimension(i)=='AU'
                respiration=reader.readSignal(i);resp_fs=reader.getSampleFrequency(i)
            gaze=next((spec for stream in mapping['stream_map'].values() for name,spec in stream.items() if name.lower()=='gaze'),None)
            times=np.array([]);xy=np.empty((2,0));pupils=np.empty((2,0));directions=np.empty((2,0,3))
            if gaze is not None:
                correction=gaze['correction'];indices=gaze.get('channel_indices')
                if indices is None:indices=list(range(gaze['channel_ranges'][0],gaze['channel_ranges'][1]+1))
                lookup={detail['name']:i for detail,i in zip(correction['Channels'],indices)}
                wanted=['gaze_x','gaze_y','pupildiameter_left','pupildiameter_right']+[
                    f'opticalaxis{axis}_{eye}' for eye in ['left','right'] for axis in ['x','y','z']]
                if all(name in lookup for name in wanted):
                    available=min(int(reader.getNSamples()[lookup[n]]) for n in wanted)
                    times,filler,count=packed_pupil_times(n_master,master_fs,correction['EffectiveSamplingFrequency'],correction.get('OnsetSeconds',0),available)
                    values={name:reader.readSignal(lookup[name],0,count)[filler:] for name in wanted}
                    xy=np.asarray([values[n] for n in wanted[:2]]);pupils=np.asarray([values[n] for n in wanted[2:4]])
                    directions=np.stack([np.column_stack([values[f'opticalaxis{axis}_{eye}'] for axis in ['x','y','z']]) for eye in ['left','right']])
            for marker,start,end in zip(markers,starts,ends):
                a=round(start*resp_fs);rf,rq=respiration_features(respiration[a:a+round(10*resp_fs)],resp_fs)
                ef,eq=eye_features(times,xy,pupils,directions,start)
                rows.append({'participant_id':person,'start_marker':int(marker),'start_s':start,'end_s':end,
                    'resp_quality':rq,'eye_quality':eq,**dict(zip(RESP_COLS,rf)),**dict(zip(EYE_COLS,ef))})
        assert signature()==LOADED_SIGNATURE
        table=pd.DataFrame(rows);tmp=cache.with_suffix('.tmp.csv');table.to_csv(tmp,index=False);tmp.replace(cache)
        meta.write_text(json.dumps(stamp));print(f'Breathing/gaze {person}: {len(table)} windows; respiration {table.resp_quality.mean():.3f}; eyes {table.eye_quality.mean():.3f}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--persons',nargs='*');args=parser.parse_args()
    ids=args.persons or json.loads((ROOT/'eegfm_protocol.json').read_text())['development_ids']
    extract(ids)
