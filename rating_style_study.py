"""Development-only category response-style and local physiological calibration."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import eegfm_study as fm
import context_study as context
from improve_models import strict_training
from marker_context import median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/rating_style'
BUDGETS=[5,10,20]


def hashes():
    return {**fm.hashes(),'rating_style_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def style_prior(train):
    levels=sorted(train.intended_emotion.unique())
    residual=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    rows=train[['participant_id','intended_emotion']].copy();rows['residual']=residual
    table=rows.pivot_table(index='participant_id',columns='intended_emotion',values='residual',aggfunc='median').reindex(columns=levels)
    offset=rows.groupby('participant_id').residual.median().reindex(table.index).to_numpy()
    patterns=table.to_numpy();patterns=np.where(np.isfinite(patterns),patterns,offset[:,None])
    covariance=LedoitWolf().fit(patterns).covariance_
    # Group medians are noisy; the diagonal noise floor prevents treating them as exact traits.
    covariance+=np.eye(len(levels))*.05
    within=rows.residual-rows.groupby(['participant_id','intended_emotion']).residual.transform('median')
    noise=max(float((1.4826*np.median(abs(within-np.median(within))))**2),.5)
    return levels,covariance,noise


def category_covariance(levels,covariance,valid):
    positions={c:i for i,c in enumerate(levels)}
    known=valid.intended_emotion.map(positions)
    design=np.zeros((len(valid),len(levels)))
    present=known.notna().to_numpy();design[np.flatnonzero(present),known.loc[present].to_numpy(dtype=int)]=1
    return design@covariance@design.T


def feature_kernel(train,valid,embeddings,kind):
    if kind=='fm':
        x=fm.normalize(embeddings[train.fm_index.to_numpy()],train.participant_id.to_numpy())
        z=fm.normalize(embeddings[valid.fm_index.to_numpy()],valid.participant_id.to_numpy())
    elif kind=='body':x=context.normalize_body(train);z=context.normalize_body(valid)
    else:raise ValueError(kind)
    pipeline=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler(),
                           PCA(n_components=min(32,x.shape[1],len(x)-1),svd_solver='randomized',random_state=20261112))
    a=pipeline.fit_transform(x);b=pipeline.transform(z)
    widths=[]
    for pid in train.participant_id.unique():
        v=a[train.participant_id.eq(pid).to_numpy()];i,j=np.triu_indices(len(v),1)
        if len(i):widths.extend(np.sum((v[i]-v[j])**2,axis=1).tolist())
    width=max(float(np.median(widths)),1e-8)
    distance=np.sum((b[:,None,:]-b[None,:,:])**2,axis=2)
    return np.exp(-distance/(2*width))


def posterior(covariance,residual,n,noise):
    return covariance[n:,:n]@np.linalg.solve(covariance[:n,:n]+np.eye(n)*noise,residual)


def query_mask(valid,n):
    return ~valid.video.iloc[n:].isin(valid.video.iloc[:n]).to_numpy()


def predict_styles(train,valid,embeddings,n,prepared=None):
    """Only the first n chronological ratings are read; all later ratings may be absent."""
    base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy()-base[:n]
    if prepared is None:
        levels,cov,noise=style_prior(train)
        prepared=(category_covariance(levels,cov,valid),noise,
                  {kind:feature_kernel(train,valid,embeddings,kind) for kind in ['fm','body']})
    covariance,noise,kernels=prepared
    predictions={'zero_intended':base[n:]}
    for shrink in [0.,.5,1.]:predictions[f'offset_{shrink:g}']=base[n:]+shrink*np.median(known)
    anchor=float(train.rating_arousal.median());a=np.c_[np.ones(n),base[:n]-anchor]
    coef=np.linalg.solve(a.T@a+np.diag([10.,10.]),a.T@known)
    predictions['affine_ridge']=base[n:]+np.c_[np.ones(len(valid)-n),base[n:]-anchor]@coef
    for shrink in [0.,.5,.9]:
        c=(1-shrink)*covariance+shrink*np.diag(np.diag(covariance))
        for multiplier in [1.,4.]:
            for blend in [.5,1.]:
                name=f'style_s{shrink:g}_noise{multiplier:g}_b{blend:g}'
                predictions[name]=base[n:]+blend*posterior(c,known,n,noise*multiplier)
    for kind,kernel in kernels.items():
        for amplitude in [1.,4.]:
            for multiplier in [1.,4.]:
                c=covariance+amplitude*kernel
                predictions[f'style_{kind}_a{amplitude:g}_noise{multiplier:g}']=base[n:]+posterior(c,known,n,noise*multiplier)
    mask=query_mask(valid,n)
    return {name:np.clip(values,1,9)[mask] for name,values in predictions.items()}


def development():
    frame,embeddings,encoder=fm.load_data();rows=[];predictions=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES,'Source changed during worker lifetime'
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        levels,cov,noise=style_prior(train)
        prepared=(category_covariance(levels,cov,valid),noise,{kind:feature_kernel(train,valid,embeddings,kind) for kind in ['fm','body']})
        for n in BUDGETS:
            query=valid.iloc[n:].loc[query_mask(valid,n)];y=query.rating_arousal.to_numpy()
            assert set(query.video).isdisjoint(valid.video.iloc[:n])
            for name,pred in predict_styles(train,valid,embeddings,n,prepared).items():
                rows.append({'participant_id':pid,'budget':n,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(query)})
                for (_,trial),p in zip(query.iterrows(),pred):
                    predictions.append({'participant_id':pid,'budget':n,'model':name,'start_marker':trial.start_marker,
                                        'target':trial.rating_arousal,'prediction':p})
        print('Rating-style development',pid,flush=True)
    assert hashes()==LOADED_HASHES,'Source changed during validation; discard this run'
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    summary=scores.groupby(['budget','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'development_predictions.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'budgets':BUDGETS,'primary_budget':10,
        'scope':'Development only; first-n chronological ratings, ID/video-disjoint training, no calibration videos among queries',
        'encoder':encoder,'alignment':'Offline label-free held-ID feature batch; training references computed after video exclusions'},indent=2))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
