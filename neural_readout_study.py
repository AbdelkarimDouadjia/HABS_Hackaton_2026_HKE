"""Small supervised neural readouts of verified CPU EEG embeddings; development only."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import expanded_modal_study as body
import hierarchical_style_study as hierarchy
import rating_style_study as style
import regional_eegfm_study as regional
from fast_alignment import normalize
from improve_models import strict_training
from marker_context import median_prior
from multitask_latent_study import centered_target
from participant_study import chronological
from report_regional_eegfm import cached_data

ROOT=Path(__file__).resolve().parent
SEED=20261109
EPOCHS=20
GROUPS=['pooled','regional','fusion']


def hashes():
    names=['neural_readout_study.py','multitask_latent_study.py','report_regional_eegfm.py','requirements-eegfm-cuda.lock.txt']
    return {**regional.hashes(),**body.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}}


LOADED_HASHES=hashes()


def load_data(pool):
    config=json.loads((body.OUT/'development_config.json').read_text())
    assert config['source_hashes']==body.hashes()
    frame,r,g=cached_data(pool,'cpu')
    scalar=pd.read_csv(body.OUT/'development_features.csv')
    keys=['participant_id','day','start_marker']
    joined=frame.merge(scalar[keys+['video','rating_arousal']+body.SETS['fusion']],on=keys,validate='one_to_one',suffixes=('','_body'))
    assert len(joined)==len(frame) and joined.video.eq(joined.video_body).all()
    np.testing.assert_allclose(joined.rating_arousal,joined.rating_arousal_body)
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1),keys+['rating_valence']].rename(columns={'rating_valence':'aux_valence'})
    joined=joined.merge(labels,on=keys,validate='one_to_one');joined['neural_index']=np.arange(len(joined))
    index=joined.regional_index.to_numpy()
    arrays={'pooled':g[index].astype('float32'),'regional':r[index].astype('float32')}
    arrays['fusion']=np.c_[arrays['regional'],joined[body.SETS['fusion']].to_numpy(dtype='float32')]
    assert len(joined)==(1914 if pool=='original40' else 3244)
    info={'feature_backend':'Existing verified CPU encoder caches; CUDA encoder parity gate failed and caches are not replaced',
          'scalar_features_sha256':hashlib.sha256((body.OUT/'development_features.csv').read_bytes()).hexdigest(),
          'official_labels_sha256':hashlib.sha256((ROOT/'sample/labels_train.csv').read_bytes()).hexdigest()}
    return joined,arrays,info


def training_targets(train,joint):
    values=[centered_target(train,train.rating_arousal.to_numpy())]
    if joint:
        for v in [train.aux_valence.to_numpy(),abs(train.aux_valence.to_numpy()-5)]:
            good=np.isfinite(v);target=np.full(len(train),np.nan)
            target[good]=centered_target(train.loc[good],v[good]);values.append(target)
    y=np.column_stack(values);scale=np.maximum(np.nanstd(y,axis=0),.1)
    assert np.isfinite(y[:,0]).all()
    return y/scale,scale


def fit_network(x,z,y,weights,epochs=EPOCHS,device='cuda'):
    import torch
    from torch import nn
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is required for the registered development run')
    torch.set_num_threads(1);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,16),nn.GELU(),nn.Linear(16,y.shape[1])).to(device)
    nn.init.zeros_(model[-1].weight);nn.init.zeros_(model[-1].bias)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    tx=torch.as_tensor(x,dtype=torch.float32,device=device);tz=torch.as_tensor(z,dtype=torch.float32,device=device)
    mask=torch.as_tensor(np.isfinite(y),dtype=torch.float32,device=device)
    ty=torch.as_tensor(np.nan_to_num(y),dtype=torch.float32,device=device)
    w=torch.as_tensor(weights,dtype=torch.float32,device=device)
    task=torch.tensor([1.]+[.25]*(y.shape[1]-1),device=device)
    criterion=nn.SmoothL1Loss(beta=.5,reduction='none');losses=[]
    for _ in range(epochs):
        model.train();total=0.
        order=torch.randperm(len(tx),device=device)
        for batch in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss=((criterion(model(tx[batch]),ty[batch])*mask[batch]*task).sum(dim=1)*w[batch]).mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())*len(batch)
        losses.append(total/len(tx))
    model.eval()
    with torch.no_grad():prediction=model(tz).cpu().numpy()
    assert np.isfinite(prediction).all() and np.isfinite(losses).all()
    return prediction,losses


def adjustments(train,valid,arrays,epochs=EPOCHS,device='cuda'):
    levels=sorted(train.intended_emotion.unique())
    design=lambda f:np.column_stack([f.intended_emotion.eq(c).to_numpy() for c in levels]).astype(float)
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    result={};history={}
    for group,features in arrays.items():
        x=normalize(features[train.neural_index.to_numpy()],train.participant_id.to_numpy())
        z=normalize(features[valid.neural_index.to_numpy()],valid.participant_id.to_numpy())
        available=np.isfinite(z).any(axis=1)
        x=np.nan_to_num(x);z=np.nan_to_num(z)
        scaler=StandardScaler();x=scaler.fit_transform(x);z=scaler.transform(z)
        x=np.c_[np.clip(x,-8,8),design(train)];z=np.c_[np.clip(z,-8,8),design(valid)]
        for joint in [False,True]:
            y,scale=training_targets(train,joint);name=group+('_joint' if joint else '_arousal')
            p,loss=fit_network(x,z,y,weights,epochs,device);delta=p[:,0]*scale[0];delta[~available]=0
            result[name]=delta;history[name]={'first_loss':loss[0],'last_loss':loss[-1]}
    return result,history


def predict(train,valid,arrays,epochs=EPOCHS,device='cuda'):
    n=10;base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy();mask=style.query_mask(valid,n)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    prior=hierarchy.fit_prior(train,'latent_0.5')
    zero={'intended_median':base};cal={}
    for multiplier in [1.,4.]:cal[f'category_noise{multiplier:g}']=np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise*multiplier),1,9)[mask]
    cal['hierarchical_style']=np.clip(base[n:]+hierarchy.conditional_adjustment(prior,valid,known-base[:n],True),1,9)[mask]
    deltas,history=adjustments(train,valid,arrays,epochs,device)
    for name,delta in deltas.items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            cal[key]=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise),1,9)[mask]
            cal[key+'_hierarchical']=np.clip(p[n:]+hierarchy.conditional_adjustment(prior,valid,known-p[:n],True),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal},history


def development(pool):
    import torch
    assert hashes()==LOADED_HASHES
    out=ROOT/'out/neural_readout'/pool;out.mkdir(parents=True,exist_ok=True)
    frame,arrays,info=load_data(pool);frame.to_csv(out/'development_trials.csv',index=False)
    plan={'source_hashes':hashes(),**info,'development_ids':sorted(frame.participant_id.unique()),'development_trials':len(frame),
          'architecture':'64 GELU, dropout 0.3, 16 GELU, linear; fixed 20 epochs, batch 256, AdamW 0.001 / 0.01; participant-balanced SmoothL1',
          'target':'Category- and participant-centered arousal; optional training-only valence and abs(valence-5), auxiliary loss weight 0.25',
          'input':'Within-ID offline label-free median/IQR alignment; training-only scaling; intended-category one-hot; no IDs/videos/numeric markers or query ratings as covariates',
          'seed':SEED,'epoch_selection':'Fixed before the run; no query-based stopping','pool':pool,'fresh_test_opened':False,
          'environment':{n:importlib.metadata.version(n) for n in ['torch','numpy','scipy','pandas','scikit-learn']},
          'device':torch.cuda.get_device_name(0)}
    (out/'study_plan.json').write_text(json.dumps(plan,indent=2));rows=[];records=[];histories={};start=time.perf_counter()
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[style.query_mask(valid,10)]
        result,history=predict(train,valid,arrays);histories[pid]=history
        for setting,models in result.items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(table.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        pd.DataFrame(rows).to_csv(out/'partial_cv.csv',index=False)
        print('Neural readout',pool,pid,'elapsed',round(time.perf_counter()-start,1),flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(out/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(out/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(out/'development_summary.csv',index=False)
    (out/'training_histories.json').write_text(json.dumps(histories,indent=2));(out/'development_config.json').write_text(json.dumps(plan,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pool',choices=['original40','expanded68'],default='expanded68');args=parser.parse_args()
    with threadpool_limits(limits=1):development(args.pool)
