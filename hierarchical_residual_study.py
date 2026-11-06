"""Learn physiology from residuals after leaving each training rating out of its personal profile."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import breathing_gaze_study as body
import eegfm_study as fm
import hierarchical_style_study as hierarchy
import rating_style_study as style
from marker_context import median_prior
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/hierarchical_residual'


def hashes():
    return {**hierarchy.hashes(),**body.hashes(),
            'hierarchical_residual_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def load_data():
    frame=body.load_data();other,embeddings,encoder=fm.load_data()
    frame=frame.merge(other[['participant_id','start_marker','fm_index']],on=['participant_id','start_marker'],validate='one_to_one')
    assert len(frame)==1914
    return frame,embeddings,encoder


def cavity_target(train,prior):
    """Remove the fitted personal category effect without using that trial to estimate it."""
    residual=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    target=np.empty(len(train));precision=np.linalg.inv(prior['covariance'])
    for owner,n,s,noise in zip(prior['people'],prior['count'],prior['sum'],prior['noise']):
        ix=np.flatnonzero(train.participant_id.eq(owner).to_numpy())
        design=hierarchy.category_design(train.iloc[ix],prior['levels'])
        v=np.linalg.inv(precision+np.diag(n/noise));mean=v@(s/noise)
        fitted=design@mean;leverage=np.sum((design@v)*design,axis=1)/noise
        assert (leverage<1-1e-8).all()
        target[ix]=(residual[ix]-fitted)/(1-leverage)
    return target


def adjustments(train,valid,embeddings,prior):
    old=body.context.previous.GROUPS['all'];new=old+body.NEW+body.QUALITY
    a=fm.normalize(embeddings[train.fm_index.to_numpy()],train.participant_id.to_numpy())
    b=fm.normalize(embeddings[valid.fm_index.to_numpy()],valid.participant_id.to_numpy())
    normalize=lambda table,columns:fm.normalize(table[columns].to_numpy(dtype=float),table.participant_id.to_numpy())
    old_a,old_b=normalize(train,old),normalize(valid,old);new_a,new_b=normalize(train,new),normalize(valid,new)
    groups={'old_body':(old_a,old_b),'new_body':(new_a,new_b),'eeg':(a,b),'fusion':(np.c_[a,new_a],np.c_[b,new_b])}
    r=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    centered=r-pd.Series(r,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    targets={'centered':centered,'cavity':cavity_target(train,prior)}
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    result={}
    for group,(x,z) in groups.items():
        for mode,target in targets.items():
            for kind in ['ridge','hgb']:
                estimator=Ridge(alpha=100 if group.endswith('body') else 1000,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
                    loss='absolute_error',learning_rate=.05,max_iter=100,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
                    l2_regularization=10,early_stopping=False,random_state=20261112)
                model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler(),estimator)
                model.fit(x,target,**({'ridge__sample_weight':weights} if kind=='ridge' else {}))
                delta=model.predict(z);delta[~np.isfinite(z).any(axis=1)]=0.
                result[f'{group}_{mode}_{kind}']=delta
    return result


def predict(train,valid,embeddings):
    n=10;base=median_prior(train,valid,'intended_emotion');mask=style.query_mask(valid,n)
    known=valid.rating_arousal.iloc[:n].to_numpy();prior=hierarchy.fit_prior(train,'latent_0.5')
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    zero={'intended_median':base}
    cal={'category_style':np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise),1,9)[mask],
         'hierarchical_style':np.clip(base[n:]+hierarchy.conditional_adjustment(prior,valid,known-base[:n],True),1,9)[mask]}
    for name,delta in adjustments(train,valid,embeddings,prior).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            cal[key+'_gaussian']=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise),1,9)[mask]
            cal[key+'_hierarchical']=np.clip(p[n:]+hierarchy.conditional_adjustment(prior,valid,known-p[:n],True),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal}


def development():
    frame,embeddings,encoder=load_data();rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[style.query_mask(valid,10)]
        for setting,models in predict(train,valid,embeddings).items():
            table=valid if setting=='zero' else query;y=table.rating_arousal.to_numpy()
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Hierarchical-state development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'encoder':encoder,'development_ids':40,'development_trials':len(frame),
        'primary':'Arousal MAE beyond strongest context/calibration control; cavity residuals versus person-centered targets with matched inputs/readouts',
        'target':'Conditional leave-one-training-rating-out personal-category residual under fixed training-fitted covariance/variance parameters',
        'calibration':'First ten chronological ratings only; category Gaussian or hierarchical variance-averaged inference',
        'scope':'Development only, 1,914 physiological-window trials; offline feature-only alignment; all ID/video guards retained'},indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
