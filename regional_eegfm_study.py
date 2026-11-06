"""Compare regional frozen EEG embeddings with matched globally pooled embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

import eegfm_study as fm
import rating_style_study as style
import regional_eegfm_features as encoder
import hierarchical_style_study as hierarchy
from fast_alignment import normalize
from audit_labels import reconcile,analysis_labels
from improve_models import strict_training
from marker_context import intended_context,median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent


def hashes(backend='cpu'):
    result={**hierarchy.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
        ['regional_eegfm_features.py','regional_eegfm_study.py','expanded_pool_protocol.json','fast_alignment.py']}}
    if backend=='cuda':result['regional_eegfm_cuda_features.py']=hashlib.sha256((ROOT/'regional_eegfm_cuda_features.py').read_bytes()).hexdigest()
    return result


LOADED_HASHES=hashes()


def feature_source(backend):
    if backend=='cpu':return encoder.OUT,encoder.signature,1e-5
    import regional_eegfm_cuda_features as cuda_encoder
    return cuda_encoder.OUT,cuda_encoder.signature,1e-4


def load_data(pool,backend='cpu'):
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    ids=plan['existing_development_ids'] if pool=='original40' else plan['development_ids']
    regional=[];global_features=[];tables=[];offset=0;model=None;parity=0
    feature_root,feature_signature,tolerance=feature_source(backend)
    for pid in sorted(ids):
        path=feature_root/f'{pid}.npz';meta=json.loads(path.with_suffix('.json').read_text())
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{pid}.npz'
        assert meta['source']==feature_signature() and meta['raw_size']==raw.stat().st_size and meta['raw_mtime']==raw.stat().st_mtime_ns
        assert meta['manifest_sha256']==hashlib.sha256(parent.read_bytes()).hexdigest()
        assert meta['model']['checkpoint_tensors_verified']==221
        if model is None:model=meta['model']
        else:assert model==meta['model']
        with np.load(path,allow_pickle=False) as z:
            regional.append(z['features']);global_features.append(z['legacy_features']);n=len(z['marker'])
            assert z['features'].shape==(n,4000) and z['legacy_features'].shape==(n,800)
            tables.append(pd.DataFrame({'participant_id':pid,'day':1,'start_marker':z['marker'],
                'start_s':z['start_s'],'end_s':z['end_s'],'regional_quality':z['quality'],'regional_index':np.arange(n)+offset}))
            previous=ROOT/'out/eegfm/features'/f'{pid}.npz'
            if pid in plan['existing_development_ids']:
                with np.load(previous,allow_pickle=False) as old:
                    np.testing.assert_array_equal(z['marker'],old['marker']);np.testing.assert_allclose(z['start_s'],old['start_s'])
                    np.testing.assert_allclose(z['legacy_features'],old['features'],atol=tolerance,equal_nan=True)
                parity+=n
            offset+=n
    audited=reconcile(pd.concat(tables,ignore_index=True),ROOT/'sample')
    frame=analysis_labels(audited,'official_csv')
    assert frame.cohort.eq(2).all() and frame.timing_error_s.le(.05).all() and frame.metadata_video.notna().all()
    frame=frame[['participant_id','day','start_marker','start_s','end_s','video','rating_arousal','cohort','regional_quality','regional_index']].copy()
    frame['intended_emotion']=intended_context(frame)
    assert frame.intended_emotion.ne('missing_context').all() and set(frame.participant_id)==set(ids)
    if pool=='original40':assert len(frame)==1914
    info={'encoder':model,'eligible_windows':offset,'official_trials':len(frame),'legacy_parity_windows':parity,
          'unrated_windows':offset-len(frame),'pool':pool,'backend':backend,'legacy_parity_atol':tolerance,
          'quality':float(frame.regional_quality.mean())}
    return frame,np.concatenate(regional),np.concatenate(global_features),info


def adjustments(train,valid,regional,global_features):
    a=normalize(regional[train.regional_index.to_numpy()],train.participant_id.to_numpy())
    b=normalize(regional[valid.regional_index.to_numpy()],valid.participant_id.to_numpy())
    old_a=normalize(global_features[train.regional_index.to_numpy()],train.participant_id.to_numpy())
    old_b=normalize(global_features[valid.regional_index.to_numpy()],valid.participant_id.to_numpy())
    groups={'pooled':(old_a,old_b),'middle':(a[:,:2000],b[:,:2000]),'final':(a[:,2000:],b[:,2000:]),'combined':(a,b)}
    residual=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    target=residual-pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean();result={}
    for group,(x,z) in groups.items():
        transform=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler())
        x=transform.fit_transform(x);z=transform.transform(z)
        ridge=Ridge(alpha=1000,fit_intercept=False);ridge.fit(x,target,sample_weight=weights)
        result[group+'_ridge']=ridge.predict(z)
        pca=PCA(n_components=min(64,len(train)-1,x.shape[1]),whiten=True,svd_solver='randomized',random_state=20261112)
        low=pca.fit_transform(x);low_test=pca.transform(z)
        svr=SVR(C=1,epsilon=.1,gamma='scale');svr.fit(low,target,sample_weight=weights)
        result[group+'_kernel']=svr.predict(low_test)
        available=np.isfinite(regional[valid.regional_index.to_numpy()]).any(axis=1)
        for key in [group+'_ridge',group+'_kernel']:result[key][~available]=0.
    return result


def predict(train,valid,regional,global_features):
    n=10;base=median_prior(train,valid,'intended_emotion');mask=style.query_mask(valid,n)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    known=valid.rating_arousal.iloc[:n].to_numpy();zero={'intended_median':base}
    cal={'category_style':np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise),1,9)[mask]}
    cal['category_noise4']=np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise*4),1,9)[mask]
    prior=hierarchy.fit_prior(train,'latent_0.5')
    cal['hierarchical_style']=np.clip(base[n:]+hierarchy.conditional_adjustment(prior,valid,known-base[:n],True),1,9)[mask]
    for name,delta in adjustments(train,valid,regional,global_features).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            cal[key]=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal}


def development(pool,backend='cpu'):
    assert hashes()==LOADED_HASHES;loaded=hashes(backend)
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text());ids=plan['existing_development_ids'] if pool=='original40' else plan['development_ids']
    last=-1;feature_root,_,_=feature_source(backend)
    while True:
        ready=sum((feature_root/f'{pid}.npz').exists() and (feature_root/f'{pid}.json').exists() for pid in ids)
        if ready==len(ids):break
        if ready!=last:print(f'Waiting for regional encoder caches: {ready}/{len(ids)}',flush=True);last=ready
        assert hashes(backend)==loaded;time.sleep(5)
    out=ROOT/'out/regional_eegfm'/backend/pool;out.mkdir(parents=True,exist_ok=True)
    frame,regional,global_features,info=load_data(pool,backend);frame.to_csv(out/'development_trials.csv',index=False);rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes(backend)==loaded
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[style.query_mask(valid,10)]
        for setting,models in predict(train,valid,regional,global_features).items():
            table=valid if setting=='zero' else query;y=table.rating_arousal.to_numpy()
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Regional-EEG development',pool,pid,flush=True)
    assert hashes(backend)==loaded
    scores=pd.DataFrame(rows);scores.to_csv(out/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(out/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(out/'development_summary.csv',index=False)
    (out/'development_config.json').write_text(json.dumps({'source_hashes':hashes(backend),**info,'development_ids':len(ids),
        'scope':'Development only; strict ID/video exclusion and offline label-free feature alignment; matched original pooled readouts retained',
        'calibration':'Ten chronological arousal ratings only; later query videos disjoint from calibration'},indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(6).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pool',choices=['original40','expanded68'],default='original40')
    parser.add_argument('--backend',choices=['cpu','cuda'],default='cpu');args=parser.parse_args()
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development(args.pool,args.backend)
