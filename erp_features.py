"""Label-free event-related voltage features, using only -2 to +10 seconds."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import mne
import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter,resample_poly,sosfiltfilt
import spatial_features as spatial

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/erp/features'
ROIS={'frontal':'F3 Fz F4 FC1 FC2'.split(),'central':'C3 C4 CP1 CP2 CP5 CP6 Pz'.split(),
      'posterior':'P3 Pz P4 PO3 POz PO4 O1 O2'.split(),'centroparietal':'CP1 CP2 P3 Pz P4'.split()}
WINDOWS=[(.08,.15),(.15,.25),(.2,.35),(.35,.6),(.6,1.),(1.,2.),(2.,4.),(4.,8.)]
ELECTRODES='C3 C4 CP1 CP2 CP5 CP6 P3 Pz P4 PO3 POz PO4'.split()
COLS=[f'erp_{roi}_w{i}' for roi in ROIS for i in range(len(WINDOWS))]
COLS+=[f'erp_lpp_{c}' for c in ELECTRODES]
COLS+=[f'erp_gfp_w{i}' for i in range(3)]+['erp_lpp_posterior_frontal','erp_slow_posterior_frontal']


def signature():
    return hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()


LOADED_SIGNATURE=signature()


def epoch_features(signal,fs,names):
    missing=np.full(len(COLS),np.nan);signal=np.asarray(signal,dtype=float)
    if signal.shape!=(len(names),round(12*fs)):return missing,0.
    finite=np.isfinite(signal).all(axis=1)
    x=np.where(np.isfinite(signal),signal,0.)
    good=finite&(x.std(axis=1)>=.1)&(x.std(axis=1)<=80)&(np.ptp(x,axis=1)<=250)
    quality=float(good.mean())
    if quality<.75:return missing,quality
    ratio=Fraction(250/fs).limit_denominator(10000)
    x=resample_poly(x,ratio.numerator,ratio.denominator,axis=1,padtype='line')[:,:3000]
    # A low-pass avoids a long high-pass impulse in these short event epochs.
    x=sosfiltfilt(butter(4,30,fs=250,output='sos'),x,axis=1,padlen=250)
    x-=x[good].mean(axis=0,keepdims=True)
    x-=x[:,450:500].mean(axis=1,keepdims=True)
    x[~good]=np.nan;names=np.asarray(names)
    def mean_window(v,start,end):
        return float(np.mean(v[500+round(start*250):500+round(end*250)]))
    values=[];regional={}
    for region,channels in ROIS.items():
        use=np.isin(names,channels)&good
        v=np.mean(x[use],axis=0) if use.any() else np.full(3000,np.nan)
        regional[region]=v
        values.extend(mean_window(v,start,end) for start,end in WINDOWS)
    for name in ELECTRODES:
        use=(names==name)&good
        values.append(mean_window(np.mean(x[use],axis=0),.4,1.) if use.any() else np.nan)
    gfp=np.std(x[good],axis=0)
    values.extend(mean_window(gfp,start,end) for start,end in [(0.,.3),(.3,1.),(1.,4.)])
    contrast=regional['posterior']-regional['frontal']
    values.extend([mean_window(contrast,.4,1.),mean_window(contrast,1.,4.)])
    return np.asarray(values),quality


def extract(ids):
    assert signature()==LOADED_SIGNATURE
    OUT.mkdir(parents=True,exist_ok=True)
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    assert set(ids).issubset(plan['development_ids']) and set(ids).isdisjoint(plan['reserved_test_ids'])
    for pid in ids:
        assert signature()==LOADED_SIGNATURE
        path=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{pid}.npz'
        parent_meta=json.loads(parent.with_suffix('.json').read_text())
        assert parent_meta=={'source':spatial.signature(),'size':path.stat().st_size,'mtime':path.stat().st_mtime_ns}
        stamp={'source':LOADED_SIGNATURE,'raw_size':path.stat().st_size,'raw_mtime':path.stat().st_mtime_ns,
               'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        cache=OUT/f'{pid}.csv';meta=cache.with_suffix('.json')
        if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:continue
        with np.load(parent,allow_pickle=False) as z:markers=z['marker'];starts=z['start_s'];ends=z['end_s']
        mapping=json.loads(path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        idx=mapping.get('channel_indices')
        if idx is None:idx=list(range(mapping['channel_ranges'][0],mapping['channel_ranges'][1]+1))
        with pyedflib.EdfReader(str(path)) as reader:
            labels=reader.getSignalLabels();mapped=[labels[i] for i in idx]
            assert all(c in mapped for c in spatial.CHANNELS)
            fs=reader.getSampleFrequency(idx[0]);assert all(reader.getSampleFrequency(i)==fs for i in idx)
            raw=mne.io.read_raw_bdf(path,preload=False,include=spatial.CHANNELS,verbose='ERROR')
            assert raw.info['sfreq']==fs
            eeg=raw.get_data(picks=spatial.CHANNELS,units='uV');raw.close()
            first=labels.index(spatial.CHANNELS[0]);factor={'uV':1,'µV':1,'mV':1000,'V':1e6}[reader.getPhysicalDimension(first)]
            np.testing.assert_allclose(eeg[0,:100],reader.readSignal(first,0,100)*factor,atol=1e-7)
        rows=[]
        for marker,start,end in zip(markers,starts,ends):
            a=round((start-2)*fs);b=a+round(12*fs)
            assert a>=0 and b<=eeg.shape[1] and end-start>=9.9
            features,q=epoch_features(eeg[:,a:b],fs,spatial.CHANNELS)
            rows.append({'participant_id':pid,'day':1,'start_marker':int(marker),'start_s':start,'end_s':end,
                         'erp_quality':q,**dict(zip(COLS,features))})
        assert signature()==LOADED_SIGNATURE
        pd.DataFrame(rows).to_csv(cache,index=False);meta.write_text(json.dumps(stamp))
        print(f'ERP complete {pid}: {len(rows)} windows, mean quality {np.mean([r["erp_quality"] for r in rows]):.3f}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--persons',nargs='*');a=parser.parse_args()
    extract(a.persons or json.loads((ROOT/'expanded_pool_protocol.json').read_text())['development_ids'])
