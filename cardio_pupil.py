"""Short-window ECG and record-map-aligned pupillometry; no rating inputs."""
import hashlib
import json
import warnings
from pathlib import Path
from fractions import Fraction

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, sosfiltfilt, find_peaks, resample_poly

from process import paired_intervals

ECG_COLS=['heart_rate','heart_rate_change','rr_mad','rr_range','rr_successive_difference','qrs_amplitude_cv']
PUPIL_COLS=['pupil_level','pupil_change','pupil_peak_change','pupil_late_change','pupil_slope',
            'pupil_variability','pupil_relative_change','pupil_relative_slope','pupil_eye_agreement','pupil_missing_fraction']
REL_PUPIL_COLS=['pupil_change','pupil_peak_change','pupil_late_change','pupil_relative_change','pupil_relative_slope','pupil_eye_agreement','pupil_missing_fraction']


def source_signature():
    return hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('process.py').read_bytes()).hexdigest()


LOADED_SIGNATURE=source_signature()


def ecg_features(signal,fs):
    missing=np.full(len(ECG_COLS),np.nan)
    if len(signal)<round(10*fs) or not np.isfinite(signal).all() or np.std(signal)<1e-8:
        return missing,0.,np.array([],dtype=int),np.array([])
    ratio=Fraction(250/fs).limit_denominator(10000)
    # Zero padding a large stored DC offset creates false edge transients.
    x=resample_poly(signal-np.median(signal),ratio.numerator,ratio.denominator,padtype='line')[:2500]
    filtered=sosfiltfilt(butter(3,(5,20),fs=250,btype='bandpass',output='sos'),x)
    envelope=np.convolve(filtered**2,np.ones(25)/25,mode='same')
    peaks,_=find_peaks(envelope,distance=round(.33*250),prominence=.5*np.std(envelope[125:-125]))
    peaks=peaks[(peaks>62)&(peaks<2438)]
    # Refine each envelope maximum to the local absolute QRS maximum.
    peaks=np.array([p-20+np.argmax(abs(filtered[p-20:p+21])) for p in peaks],dtype=int)
    peaks=np.unique(peaks)
    rr=np.diff(peaks)/250
    good=(rr>=.33)&(rr<=1.8)
    if len(rr)<5 or good.mean()<.8:
        return missing,0.,peaks,filtered
    rr=rr[good]; times=peaks[1:][good]/250; hr=60/rr
    early=times<5; late=times>=5
    if not early.any() or not late.any():return missing,0.,peaks,filtered
    amplitudes=abs(filtered[peaks]); median=np.median(rr)
    values=[np.median(hr),np.median(hr[late])-np.median(hr[early]),
            np.median(abs(rr-median)),np.quantile(rr,.9)-np.quantile(rr,.1),
            np.median(abs(np.diff(rr))),np.std(amplitudes)/max(np.mean(amplitudes),1e-12)]
    return np.array(values),float(good.mean()),peaks,filtered


def packed_pupil_times(n_master,master_fs,effective_fs,onset_s,available_count):
    """Follow the organizer's uniform reconstruction; absent tail samples stay absent."""
    if not (n_master>0 and master_fs>0 and 0<effective_fs<master_fs and onset_s>=0):
        raise ValueError('Invalid pupil record-map timing')
    expected=round(n_master*effective_fs/master_fs)
    filler=round(onset_s*effective_fs)
    if expected<=filler:raise ValueError('No mapped pupil samples')
    times=np.linspace(round(onset_s*master_fs)/master_fs,(n_master-1)/master_fs,expected-filler)
    valid_count=max(0,min(expected,available_count)-filler)
    return times[:valid_count],filler,min(expected,available_count)


def pupil_features(times,eyes,start):
    grid=np.arange(200)/20
    traces=[];cover=[]
    for eye in eyes:
        t=times-start
        keep=(t>=0)&(t<10);tt=t[keep];v=eye[keep].copy()
        valid=np.isfinite(v)&(v>=1)&(v<=9)
        bins=np.full(200,np.nan)
        for i in range(200):
            values=v[valid&(tt>=grid[i])&(tt<grid[i]+.05)]
            if len(values)>=2:bins[i]=np.median(values)
        # Native frame jitter can exceed a physiological velocity threshold.
        # Apply it to robust 20-Hz bins, then mask around abrupt transitions.
        jumps=np.flatnonzero(abs(np.diff(bins))*20>10)
        for j in jumps:bins[max(0,j-1):min(200,j+3)]=np.nan
        coverage=float(np.isfinite(bins).mean())
        if coverage<.6 or np.isfinite(bins[:40]).sum()<20 or np.nanstd(bins)<.005:
            bins[:]=np.nan;coverage=0.
        traces.append(bins);cover.append(coverage)
    quality=float(np.mean(cover))
    usable=[x for x in traces if np.isfinite(x).any()]
    if not usable:return np.full(len(PUPIL_COLS),np.nan),0.
    values=[]
    for x in usable:
        valid=np.isfinite(x);base=float(np.nanmedian(x[:40]));change=x-base
        response=(grid>=2)&(grid<9)&valid;late=(grid>=5)&(grid<9)&valid;early=(grid>=2)&(grid<5)&valid
        slope=np.polyfit(grid[response],x[response],1)[0]
        late_change=np.mean(change[late])-np.mean(change[early]) if late.any() and early.any() else np.nan
        values.append([np.nanmedian(x),np.mean(change[response]),np.quantile(change[response],.9),
                       late_change,slope,np.nanstd(x),
                       np.mean(change[response])/base,slope/base])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        combined=np.nanmedian(np.asarray(values),axis=0)
    agreement=np.nan
    both=np.isfinite(traces[0])&np.isfinite(traces[1])
    if both.sum()>=80 and min(np.std(traces[0][both]),np.std(traces[1][both]))>.005:
        agreement=float(np.corrcoef(traces[0][both],traces[1][both])[0,1])
    return np.r_[combined,agreement,1-quality],quality


def extract(data_dir,persons,out):
    out.mkdir(parents=True,exist_ok=True)
    signature=source_signature()
    assert signature==LOADED_SIGNATURE,'Source changed during worker lifetime; restart extraction'
    markers=pd.read_csv(data_dir/'markers.csv'); markers=markers.loc[markers['Start Marker']>=10100]
    ends=dict(zip(markers['Start Marker'],markers['End Marker']));tables=[]
    for person in persons:
        path=data_dir/'PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        stamp={'source':signature,'size':path.stat().st_size,'mtime':path.stat().st_mtime_ns}
        cache,meta=out/(person+'.csv'),out/(person+'.json')
        if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:
            tables.append(pd.read_csv(cache));continue
        mapping=json.loads(path.with_suffix('.record_map').read_text(encoding='utf-8'))
        with pyedflib.EdfReader(str(path)) as r:
            labels=r.getSignalLabels()
            eeg=mapping['stream_map']['0']['eeg'];first=eeg.get('channel_indices',[None])[0]
            if first is None:first=eeg['channel_ranges'][0]
            master_fs=r.getSampleFrequency(first); samples=int(r.getNSamples()[first])
            n_master=min(samples,mapping.get('TotalSamples',samples))
            fs=master_fs;ecg=np.array([])
            if 'ECG' in labels:
                ci=labels.index('ECG');ecg=r.readSignal(ci);fs=r.getSampleFrequency(ci)
            gaze=next((spec for stream in mapping['stream_map'].values() for name,spec in stream.items() if name.lower()=='gaze'),None)
            times=np.array([]);eyes=[np.array([]),np.array([])]
            if gaze is not None:
                correction=gaze['correction'];indices=gaze.get('channel_indices')
                if indices is None:indices=list(range(gaze['channel_ranges'][0],gaze['channel_ranges'][1]+1))
                lookup={detail['name']:idx for detail,idx in zip(correction['Channels'],indices)}
                if all(n in lookup for n in ['pupildiameter_left','pupildiameter_right']):
                    eye_indices=[lookup['pupildiameter_left'],lookup['pupildiameter_right']]
                    if any(r.getPhysicalDimension(i)!='mm' for i in eye_indices):raise ValueError('Unexpected pupil units')
                    if r.getSampleFrequency(eye_indices[0])!=r.getSampleFrequency(eye_indices[1]):raise ValueError('Pupil rates disagree')
                    available=min(int(r.getNSamples()[i]) for i in eye_indices)
                    times,filler,count=packed_pupil_times(n_master,master_fs,correction['EffectiveSamplingFrequency'],correction.get('OnsetSeconds',0),available)
                    eyes=[r.readSignal(i,0,count)[filler:] for i in eye_indices]
            on,_,codes=r.readAnnotations(); rows=[]
            for start,end,marker in paired_intervals(on,codes,ends):
                if start<2 or end-start<9.9 or start+10>samples/master_fs:continue
                x=ecg[round(start*fs):round(start*fs)+round(10*fs)]
                ef,eq,_,_=ecg_features(x,fs);pf,pq=pupil_features(times,eyes,start)
                rows.append({'participant_id':person,'day':1,'start_marker':marker,'start_s':start,'end_s':end,
                             'ecg_quality':eq,'pupil_quality':pq,
                             **dict(zip(ECG_COLS,ef)),**dict(zip(PUPIL_COLS,pf))})
        assert source_signature()==signature,'Source changed during extraction; discard this run and restart'
        table=pd.DataFrame(rows);table.to_csv(cache,index=False);meta.write_text(json.dumps(stamp))
        tables.append(table)
        print(f'ECG/pupil {person}: {len(table)} trials; ECG {table.ecg_quality.mean():.2f}; pupil {table.pupil_quality.mean():.2f}',flush=True)
    return pd.concat(tables,ignore_index=True)
