"""Local, frozen LaBraM embeddings; input consists only of video-window EEG signals."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter,resample_poly,sosfiltfilt,iirnotch,filtfilt

ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'data/models/labram'
OUT=ROOT/'out/eegfm/features'
LOADED_SOURCE=Path(__file__).read_bytes()


def preprocess(signal,fs):
    if signal.ndim!=2 or signal.shape[1]!=round(10*fs):raise ValueError('Need a complete ten-second EEG video window')
    finite=np.isfinite(signal).all(axis=1);x=np.where(np.isfinite(signal),signal,0.).astype(float)
    x-=np.median(x,axis=1,keepdims=True)
    good=finite&(x.std(axis=1)>=.1)&(x.std(axis=1)<=200)
    quality=float(good.mean())
    if quality<.75:return np.zeros((len(signal),2000),dtype=np.float32),0.
    x[~good]=0.
    ratio=Fraction(200/fs).limit_denominator(10000)
    x=resample_poly(x,ratio.numerator,ratio.denominator,axis=1,padtype='line')[:,:2000]
    x=sosfiltfilt(butter(4,(.1,75),fs=200,btype='bandpass',output='sos'),x,axis=1,padlen=1000)
    b,a=iirnotch(50,30,fs=200);x=filtfilt(b,a,x,axis=1,padlen=200)
    return (x/100).astype(np.float32),quality


def load_model():
    import torch
    from braindecode.models import Labram
    from safetensors.torch import load_file
    os.environ['HF_HUB_OFFLINE']='1'
    info=json.loads((MODEL/'revision.json').read_text())
    assert hashlib.sha256((MODEL/'model.safetensors').read_bytes()).hexdigest()==info['weights_sha256']
    # Keep the checkpoint's token-wise normalization for frozen feature extraction.
    model=Labram.from_pretrained(str(MODEL),n_times=2000,use_mean_pooling=False)
    tensors=load_file(str(MODEL/'model.safetensors'))
    model.load_state_dict(tensors,strict=True)
    state=model.state_dict()
    for name,tensor in tensors.items():
        assert name in state and torch.equal(state[name].cpu(),tensor),f'Unverified pretrained tensor: {name}'
    assert len(tensors)==len(state)
    assert model.fc_norm is None
    model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    info['library_versions']={name:importlib.metadata.version(name) for name in ['torch','braindecode','numpy','scipy','mne','safetensors']}
    info['checkpoint_tensors_verified']=len(tensors)
    info['input_samples']=2000;info['sample_rate']=200
    info['readout']='Pretrained token-wise normalization; token mean, temporal std, late-early and CLS'
    return model,info


def encode(model,windows,channels):
    import torch
    with torch.inference_mode():
        result=model(torch.from_numpy(np.asarray(windows,dtype=np.float32)),return_features=True,ch_names=channels)
        patches=result['features'];cls=result['cls_token']
        assert patches.shape[1]==len(channels)*10 and patches.shape[-1]==200
        pooled=patches.mean(dim=1)
        temporal=patches.reshape(len(windows),len(channels),10,200).mean(dim=1)
        feature=torch.cat([pooled,temporal.std(dim=1,correction=0),
            temporal[:,-3:].mean(dim=1)-temporal[:,:3].mean(dim=1),cls],dim=1)
        assert feature.shape==(len(windows),800) and torch.isfinite(feature).all()
        return feature.cpu().numpy()


def extract(persons,batch_size=2):
    import torch
    assert Path(__file__).read_bytes()==LOADED_SOURCE,'Source changed during worker lifetime; restart'
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model,model_info=load_model();OUT.mkdir(parents=True,exist_ok=True)
    allowed={c['ch_name'].upper() for c in json.loads((MODEL/'config.json').read_text())['chs_info']}
    source=hashlib.sha256(LOADED_SOURCE).hexdigest()
    covariance_source=hashlib.sha256((ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    for person in persons:
        path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{person}.npz'
        parent_stamp=json.loads(parent.with_suffix('.json').read_text())
        assert parent_stamp=={'source':covariance_source,'size':path.stat().st_size,'mtime':path.stat().st_mtime_ns}
        stamp={'source':source,'model':model_info,'raw_size':path.stat().st_size,'raw_mtime':path.stat().st_mtime_ns,
               'trial_manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        cache=OUT/f'{person}.npz';meta=OUT/f'{person}.json'
        if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:continue
        with np.load(parent,allow_pickle=False) as z:
            markers=z['marker'];starts=z['start_s'];ends=z['end_s']
        mapping=json.loads(path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        names=[c['name'] for c in mapping['correction']['Channels'] if c['name'].upper() in allowed]
        raw=mne.io.read_raw_bdf(path,preload=False,include=names,verbose='ERROR');fs=raw.info['sfreq']
        features=np.full((len(markers),800),np.nan,dtype=np.float32);quality=np.zeros(len(markers))
        windows=[];indices=[]
        for i,start in enumerate(starts):
            first=round(start*fs);signal=raw.get_data(picks=names,start=first,stop=first+round(10*fs),units='uV')
            x,q=preprocess(signal,fs);quality[i]=q
            if q:windows.append(x);indices.append(i)
            if len(windows)==batch_size or (i==len(starts)-1 and windows):
                features[indices]=encode(model,windows,names);windows=[];indices=[]
            if (i+1)%10==0:print(f'LaBraM {person}: {i+1}/{len(markers)} windows',flush=True)
        raw.close()
        assert Path(__file__).read_bytes()==LOADED_SOURCE,'Source changed during extraction; discard run'
        tmp=OUT/f'{person}.tmp.npz'
        np.savez_compressed(tmp,features=features,quality=quality,marker=markers,start_s=starts,end_s=ends,channels=np.asarray(names))
        tmp.replace(cache);meta.write_text(json.dumps(stamp))
        print(f'LaBraM complete {person}: {len(markers)} windows, {len(names)} channels, quality {quality.mean():.3f}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--persons',nargs='*');a=parser.parse_args()
    ids=a.persons or json.loads((ROOT/'context_protocol.json').read_text())['development_ids']
    extract(ids)
