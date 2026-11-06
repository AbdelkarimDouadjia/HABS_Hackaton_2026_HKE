"""Label-free filter-bank EEG covariance features, preserving spatial and temporal structure."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyedflib
from scipy.linalg import helmert
from scipy.signal import butter,resample_poly,sosfiltfilt

from process import paired_intervals

ROOT=Path(__file__).resolve().parent
CHANNELS='Fp1 Fp2 AF3 AF4 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 C4 T8 CP5 CP1 CP2 CP6 P7 P3 Pz P4 P8 PO3 PO4 O1 O2 FCz POz'.split()
BANDS=[(2,4),(4,8),(8,13),(13,30),(30,45)]
WINDOWS=[(.5,9.5),(.5,4.5),(5.5,9.5)]
BASIS=helmert(len(CHANNELS),full=False)


def signature():
    return hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()


LOADED_SIGNATURE=signature()


def covariance_epoch(signal,fs):
    """Return full/early/late SPD covariances and a heuristic artifact-quality score."""
    missing=np.full((3,len(BANDS),len(CHANNELS)-1,len(CHANNELS)-1),np.nan)
    if signal.shape!=(len(CHANNELS),round(10*fs)):return missing,0.
    finite=np.isfinite(signal).all(axis=1)
    x=np.where(np.isfinite(signal),signal,0.)
    x-=np.median(x,axis=1,keepdims=True)
    ratio=Fraction(250/fs).limit_denominator(10000)
    x=resample_poly(x,ratio.numerator,ratio.denominator,axis=1,padtype='line')[:,:2500]
    middle=x[:,125:2375]
    good=finite&(middle.std(axis=1)>=.5)&(middle.std(axis=1)<=80)&(np.ptp(middle,axis=1)<=250)
    if good.mean()<.75:return missing,float(good.mean())
    med=np.median(x,axis=1,keepdims=True)
    scale=np.maximum(1.4826*np.median(abs(x-med),axis=1,keepdims=True),1.)
    clipped=np.mean(abs(x[good]-med[good])>6*scale[good])
    if clipped>.2:return missing,0.
    x=np.clip(x,med-6*scale,med+6*scale);x[~good]=0.
    x=BASIS@x
    result=np.empty_like(missing)
    for b,(lo,hi) in enumerate(BANDS):
        filtered=sosfiltfilt(butter(4,(lo,hi),fs=250,btype='bandpass',output='sos'),x,axis=1,padlen=750)
        for window,(start,end) in enumerate(WINDOWS):
            segment=filtered[:,round(start*250):round(end*250)]
            segment=segment-segment.mean(axis=1,keepdims=True)
            cov=segment@segment.T/segment.shape[1]
            unit=max(float(np.trace(cov)/len(cov)),1e-9)
            result[window,b]=.9*cov+.1*unit*np.eye(len(cov))
    return result,float(good.mean()*(1-clipped))


def extract(data_dir,persons,out):
    assert signature()==LOADED_SIGNATURE,'Source changed during worker lifetime; restart'
    out.mkdir(parents=True,exist_ok=True)
    markers=pd.read_csv(data_dir/'markers.csv');markers=markers.loc[markers['Start Marker']>=10100]
    ends=dict(zip(markers['Start Marker'],markers['End Marker']))
    for person in persons:
        path=data_dir/'PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        stamp={'source':LOADED_SIGNATURE,'size':path.stat().st_size,'mtime':path.stat().st_mtime_ns}
        cache=out/f'{person}.npz';meta=out/f'{person}.json'
        if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:
            with np.load(cache,allow_pickle=False) as z:
                assert len(z['marker'])==len(z['cov']) and z['cov'].shape[1:]==(3,5,31,31)
            continue
        mapping=json.loads(path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        indices=mapping.get('channel_indices')
        if indices is None:indices=list(range(mapping['channel_ranges'][0],mapping['channel_ranges'][1]+1))
        with pyedflib.EdfReader(str(path)) as r:
            labels=r.getSignalLabels();names=[labels[i] for i in indices];fs=r.getSampleFrequency(indices[0])
            if any(r.getSampleFrequency(i)!=fs for i in indices):raise ValueError('Inconsistent EEG sample rates')
            gi=labels.index('GSR');duration=min(r.getNSamples()[indices[0]]/fs,r.getNSamples()[gi]/r.getSampleFrequency(gi))
            on,_,codes=r.readAnnotations();intervals=list(paired_intervals(on,codes,ends))
            present=all(name in names for name in CHANNELS)
            if present:
                raw=mne.io.read_raw_bdf(path,preload=False,exclude=[name for name in labels if name not in CHANNELS],verbose='ERROR')
                if raw.info['sfreq']!=fs:raise ValueError('EEG reader rate mismatch')
                eeg=raw.get_data(picks=CHANNELS,units='uV');raw.close()
                first=labels.index(CHANNELS[0]);factor={'uV':1,'µV':1,'mV':1000,'V':1e6}[r.getPhysicalDimension(first)]
                np.testing.assert_allclose(eeg[0,:100],r.readSignal(first,0,100)*factor,atol=1e-7)
            covs=[];quality=[];kept=[]
            for start,end,marker in intervals:
                if start<2 or end-start<9.9 or start+10>duration:continue
                if present:
                    first=round(start*fs);c,q=covariance_epoch(eeg[:,first:first+round(10*fs)],fs)
                else:c,q=np.full((3,5,31,31),np.nan),0.
                covs.append(c);quality.append(q);kept.append((marker,start,end))
        assert signature()==LOADED_SIGNATURE,'Source changed during extraction; restart'
        kept=np.asarray(kept)
        tmp=out/f'{person}.tmp.npz'
        np.savez_compressed(tmp,cov=np.asarray(covs,dtype=np.float32),quality=np.asarray(quality),
                            marker=kept[:,0].astype(int),start_s=kept[:,1],end_s=kept[:,2])
        tmp.replace(cache);meta.write_text(json.dumps(stamp))
        print(f'Spatial covariance {person}: {len(kept)} windows, quality {np.mean(quality):.3f}',flush=True)
