"""Frozen regional and temporal LaBraM features from middle and final encoder layers."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mne
import numpy as np

from eegfm_features import load_model,preprocess,MODEL

# Keep the encoder independent of process.py's EDF dependency; base tests verify these sets match.
REGIONS=[set('Fp1 Fp2 AF3 AF4 F3 Fz F4 F7 F8'.split()),
         set('FC1 FC2 C3 Cz C4 CP1 CP2'.split()),
         set('P3 Pz P4 PO3 POz PO4 O1 Oz O2'.split())]

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/regional_eegfm/features'


def signature():
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in
        ['regional_eegfm_features.py','eegfm_features.py','process.py','spatial_features.py'])).hexdigest()


LOADED_SIGNATURE=signature()


def pool_regions(patches,names):
    """LaBraM's channel-major token order is (channel, ten temporal patches, embedding)."""
    patches=np.asarray(patches);assert patches.ndim==3 and patches.shape[1:]==(len(names)*10,200)
    x=patches.reshape(len(patches),len(names),10,200);upper=np.asarray([n.upper() for n in names])
    regions=[]
    for group in REGIONS:
        selected=np.isin(upper,[n.upper() for n in group])
        regions.append(x[:,selected].mean(axis=1) if selected.any() else np.full((len(x),10,200),np.nan))
    left=np.isin(upper,['FP1','AF3','F3','F7']);right=np.isin(upper,['FP2','AF4','F4','F8'])
    asym=x[:,left].mean(axis=(1,2))-x[:,right].mean(axis=(1,2)) if left.any() and right.any() else np.full((len(x),200),np.nan)
    features=np.concatenate([*[r.mean(axis=1) for r in regions],asym,
        *[r.std(axis=1) for r in regions],*[r[:,-3:].mean(axis=1)-r[:,:3].mean(axis=1) for r in regions]],axis=1)
    assert features.shape==(len(patches),2000)
    return features.astype(np.float32)


def extract(persons,batch_size=2):
    import torch
    assert signature()==LOADED_SIGNATURE
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    model,info=load_model();assert len(model.blocks)==12
    info['regional_features']='Block 7 output before final norm and final normalized tokens; each has three region means, frontal left-right contrast, three temporal standard deviations and three late-minus-early contrasts'
    capture={}
    def hook(_module,_inputs,output):capture['mid']=output.detach().cpu().numpy().copy()
    handle=model.blocks[7].register_forward_hook(hook)
    allowed={c['ch_name'].upper() for c in json.loads((MODEL/'config.json').read_text())['chs_info']}
    covariance_source=hashlib.sha256((ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        for person in persons:
            assert signature()==LOADED_SIGNATURE
            raw_path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
            parent=ROOT/'out/spatial/covariances'/f'{person}.npz';announced=False
            while not (parent.exists() and parent.with_suffix('.json').exists() and raw_path.exists()):
                if not announced:print('Waiting for regional encoder timing manifest',person,flush=True);announced=True
                assert signature()==LOADED_SIGNATURE;time.sleep(5)
            assert json.loads(parent.with_suffix('.json').read_text())=={'source':covariance_source,'size':raw_path.stat().st_size,'mtime':raw_path.stat().st_mtime_ns}
            stamp={'source':signature(),'raw_size':raw_path.stat().st_size,'raw_mtime':raw_path.stat().st_mtime_ns,
                   'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest(),'model':info}
            cache=OUT/f'{person}.npz';meta=cache.with_suffix('.json')
            if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:continue
            with np.load(parent,allow_pickle=False) as z:markers=z['marker'];starts=z['start_s'];ends=z['end_s']
            correction=json.loads(raw_path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']['correction']
            names=[c['name'] for c in correction['Channels'] if c['name'].upper() in allowed]
            raw=mne.io.read_raw_bdf(raw_path,preload=False,include=names,verbose='ERROR');fs=raw.info['sfreq']
            features=np.full((len(markers),4000),np.nan,dtype=np.float32)
            legacy=np.full((len(markers),800),np.nan,dtype=np.float32);quality=np.zeros(len(markers));windows=[];indices=[]
            for i,start in enumerate(starts):
                first=round(start*fs);signal=raw.get_data(picks=names,start=first,stop=first+round(10*fs),units='uV')
                x,q=preprocess(signal,fs);quality[i]=q
                if q:windows.append(x);indices.append(i)
                if len(windows)==batch_size or (i==len(starts)-1 and windows):
                    capture.clear()
                    with torch.inference_mode():result=model(torch.from_numpy(np.asarray(windows)),return_features=True,ch_names=names)
                    tokens=result['features'];temporal=tokens.reshape(len(windows),len(names),10,200).mean(dim=1)
                    original=torch.cat([tokens.mean(dim=1),temporal.std(dim=1,correction=0),
                        temporal[:,-3:].mean(dim=1)-temporal[:,:3].mean(dim=1),result['cls_token']],dim=1)
                    legacy[indices]=original.cpu().numpy()
                    mid=capture['mid'][:,1:,:];final=tokens.detach().cpu().numpy()
                    assert mid.shape==final.shape and np.isfinite(mid).all() and np.isfinite(final).all()
                    features[indices]=np.c_[pool_regions(mid,names),pool_regions(final,names)]
                    windows=[];indices=[]
                if (i+1)%10==0:print(f'Regional LaBraM {person}: {i+1}/{len(markers)} windows',flush=True)
            raw.close();assert signature()==LOADED_SIGNATURE
            temporary=OUT/f'{person}.tmp.npz'
            np.savez_compressed(temporary,features=features,legacy_features=legacy,quality=quality,marker=markers,start_s=starts,end_s=ends,channels=np.asarray(names))
            temporary.replace(cache);meta.write_text(json.dumps(stamp))
            print(f'Regional LaBraM complete {person}: {len(markers)} windows, quality {quality.mean():.3f}',flush=True)
    finally:handle.remove()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--persons',nargs='*');args=parser.parse_args()
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    ids=args.persons or plan['existing_development_ids']+plan['added_training_ids']
    extract(ids)
