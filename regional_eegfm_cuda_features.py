"""Isolated CUDA implementation of the same frozen regional EEG representation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import mne
import numpy as np

from eegfm_features import MODEL,load_model,preprocess
from regional_eegfm_features import pool_regions

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/regional_eegfm_cuda/features'


def signature():
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['regional_eegfm_cuda_features.py',
        'regional_eegfm_features.py','eegfm_features.py','process.py','spatial_features.py'])).hexdigest()


LOADED_SIGNATURE=signature()


def setup():
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable in this environment')
    capability=torch.cuda.get_device_capability()
    if f'sm_{capability[0]}{capability[1]}' not in torch.cuda.get_arch_list():raise RuntimeError('Installed PyTorch binary does not support this GPU')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model,info=load_model();assert len(model.blocks)==12
    info['backend']={'device':torch.cuda.get_device_name(),'capability':list(capability),'precision':'float32; TF32 disabled'}
    info['regional_features']='Block 7 output before final norm and final normalized tokens; identical pooling to CPU regional extractor'
    capture={}
    def hook(_module,_inputs,output):capture['mid']=output.detach().clone()
    handle=model.blocks[7].register_forward_hook(hook)
    return model,info,capture,handle


def encode(model,capture,windows,names,device):
    import torch
    capture.clear()
    with torch.inference_mode():
        x=torch.from_numpy(np.asarray(windows,dtype=np.float32)).to(device)
        result=model(x,return_features=True,ch_names=names);tokens=result['features']
        temporal=tokens.reshape(len(windows),len(names),10,200).mean(dim=1)
        old=torch.cat([tokens.mean(dim=1),temporal.std(dim=1,correction=0),
            temporal[:,-3:].mean(dim=1)-temporal[:,:3].mean(dim=1),result['cls_token']],dim=1).cpu().numpy()
        mid=capture['mid'][:,1:,:].cpu().numpy();final=tokens.cpu().numpy()
        regional=np.c_[pool_regions(mid,names),pool_regions(final,names)]
    assert np.isfinite(regional).all() and np.isfinite(old).all()
    return regional,old


def input_reader(person):
    raw_path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
    allowed={c['ch_name'].upper() for c in json.loads((MODEL/'config.json').read_text())['chs_info']}
    correction=json.loads(raw_path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']['correction']
    names=[c['name'] for c in correction['Channels'] if c['name'].upper() in allowed]
    raw=mne.io.read_raw_bdf(raw_path,preload=False,include=names,verbose='ERROR')
    return raw,raw_path,names


def benchmark():
    import torch
    model,info,capture,handle=setup();raw,_,names=input_reader('P160');fs=raw.info['sfreq']
    with np.load(ROOT/'out/spatial/covariances/P160.npz',allow_pickle=False) as z:starts=z['start_s'][:2]
    windows=[]
    for start in starts:
        first=round(start*fs);x,q=preprocess(raw.get_data(picks=names,start=first,stop=first+round(10*fs),units='uV'),fs)
        assert q>0;windows.append(x)
    raw.close();timings={};outputs={}
    try:
        for device in ['cpu','cuda']:
            model.to(device);encode(model,capture,windows,names,device)
            if device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            for _ in range(3):outputs[device]=encode(model,capture,windows,names,device)
            if device=='cuda':torch.cuda.synchronize()
            timings[device]=(time.perf_counter()-start)/3
        parity=bool(np.allclose(outputs['cpu'][0],outputs['cuda'][0],atol=1e-4,rtol=1e-7) and
                    np.allclose(outputs['cpu'][1],outputs['cuda'][1],atol=1e-4,rtol=1e-7))
        with np.load(ROOT/'out/regional_eegfm/features/P160.npz',allow_pickle=False) as old:
            parity=parity and bool(np.allclose(outputs['cuda'][0],old['features'][:2],atol=1e-4,rtol=1e-7) and
                                   np.allclose(outputs['cuda'][1],old['legacy_features'][:2],atol=1e-4,rtol=1e-7))
        report={'passed':parity,'source':signature(),'model':info,'batch_windows':2,'seconds_per_batch':timings,
            'speedup':timings['cpu']/timings['cuda'],'peak_allocated_mib':torch.cuda.max_memory_allocated()/1024**2,
            'regional_max_abs_cpu_cuda':float(np.max(abs(outputs['cpu'][0]-outputs['cuda'][0]))),
            'legacy_max_abs_cpu_cuda':float(np.max(abs(outputs['cpu'][1]-outputs['cuda'][1]))),'parity_atol':1e-4,
            'interpretation':'The original numerical tolerance is unchanged. A failed gate prevents replacing the CPU feature caches.'}
        (ROOT/'out/eegfm_cuda_benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
        if not parity:raise RuntimeError('CUDA encoder failed the preset equivalence gate; keep CPU feature caches')
    finally:handle.remove()


def extract(persons,batch_size):
    model,info,capture,handle=setup();model.to('cuda');info['backend']['batch_size']=batch_size
    OUT.mkdir(parents=True,exist_ok=True)
    covariance_source=hashlib.sha256((ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    try:
        for person in persons:
            assert signature()==LOADED_SIGNATURE
            raw_path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
            parent=ROOT/'out/spatial/covariances'/f'{person}.npz'
            assert json.loads(parent.with_suffix('.json').read_text())=={'source':covariance_source,'size':raw_path.stat().st_size,'mtime':raw_path.stat().st_mtime_ns}
            stamp={'source':signature(),'raw_size':raw_path.stat().st_size,'raw_mtime':raw_path.stat().st_mtime_ns,
                   'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest(),'model':info}
            cache=OUT/f'{person}.npz';meta=cache.with_suffix('.json')
            if cache.exists() and meta.exists() and json.loads(meta.read_text())==stamp:continue
            with np.load(parent,allow_pickle=False) as z:markers=z['marker'];starts=z['start_s'];ends=z['end_s']
            raw,_,names=input_reader(person);fs=raw.info['sfreq']
            regional=np.full((len(markers),4000),np.nan,dtype=np.float32);old=np.full((len(markers),800),np.nan,dtype=np.float32)
            quality=np.zeros(len(markers));windows=[];indices=[]
            for i,start in enumerate(starts):
                first=round(start*fs);x,q=preprocess(raw.get_data(picks=names,start=first,stop=first+round(10*fs),units='uV'),fs);quality[i]=q
                if q:windows.append(x);indices.append(i)
                if len(windows)==batch_size or (i==len(starts)-1 and windows):
                    regional[indices],old[indices]=encode(model,capture,windows,names,'cuda');windows=[];indices=[]
                if (i+1)%10==0:print(f'CUDA regional LaBraM {person}: {i+1}/{len(markers)} windows',flush=True)
            raw.close();assert signature()==LOADED_SIGNATURE
            temporary=OUT/f'{person}.tmp.npz'
            np.savez_compressed(temporary,features=regional,legacy_features=old,quality=quality,marker=markers,start_s=starts,end_s=ends,channels=np.asarray(names))
            temporary.replace(cache);meta.write_text(json.dumps(stamp));print('CUDA regional LaBraM complete',person,flush=True)
    finally:handle.remove()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['benchmark','extract'],default='benchmark')
    parser.add_argument('--persons',nargs='*');parser.add_argument('--batch-size',type=int,default=2);args=parser.parse_args()
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    if args.stage=='benchmark':benchmark()
    else:
        report=json.loads((ROOT/'out/eegfm_cuda_benchmark.json').read_text())
        if not report['passed'] or report['source']!=signature():raise RuntimeError('A current passing equivalence benchmark is required for CUDA feature extraction')
        extract(args.persons or plan['development_ids'],args.batch_size)
