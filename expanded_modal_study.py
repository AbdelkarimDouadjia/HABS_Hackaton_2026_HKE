"""Evaluate the expanded six-signal development pool against strong context controls."""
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
import hierarchical_style_study as hierarchy
import eegfm_study as fm
import rating_style_study as style
from verify_expanded_features import load_added
from fast_alignment import normalize
from improve_models import strict_training
from marker_context import median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/expanded_pool/modal'
SETS={'fusion':body.GROUPS['fusion'],'new':body.NEW+body.QUALITY,
      'quality':body.context.previous.GROUPS['quality']+body.QUALITY}


def hashes():
    return {**hierarchy.hashes(),**body.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
        for n in ['expanded_modal_study.py','verify_expanded_features.py','fast_alignment.py']}}


LOADED_HASHES=hashes()


def load_data():
    old=body.load_data();new,verified=load_added();columns=list(new.columns)
    old=old[columns];frame=pd.concat([old,new],ignore_index=True)
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    assert len(frame)==3244 and set(frame.participant_id)==set(plan['development_ids'])
    assert set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    assert not frame.duplicated(['participant_id','day','start_marker']).any()
    return frame,verified


def adjustments(train,valid):
    r=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    target=r-pd.Series(r,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean();result={}
    for group,columns in SETS.items():
        x=train[columns].to_numpy(dtype=float);z=valid[columns].to_numpy(dtype=float)
        if group!='quality':x=normalize(x,train.participant_id.to_numpy());z=normalize(z,valid.participant_id.to_numpy())
        for kind in ['ridge','hgb']:
            estimator=Ridge(alpha=100,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
                loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
                l2_regularization=10,early_stopping=False,random_state=20261112)
            model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True,add_indicator=True),StandardScaler(),estimator)
            model.fit(x,target,**({'ridge__sample_weight':weights} if kind=='ridge' else {}))
            delta=model.predict(z);delta[~np.isfinite(z).any(axis=1)]=0.;result[group+'_'+kind]=delta
    return result


def predict(train,valid):
    n=10;base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy();mask=style.query_mask(valid,n)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    prior=hierarchy.fit_prior(train,'latent_0.5')
    zero={'intended_median':base};cal={}
    for multiplier in [1.,4.]:cal[f'category_noise{multiplier:g}']=np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise*multiplier),1,9)[mask]
    cal['hierarchical_style']=np.clip(base[n:]+hierarchy.conditional_adjustment(prior,valid,known-base[:n],True),1,9)[mask]
    for name,delta in adjustments(train,valid).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            for multiplier in [1.,4.]:cal[key+f'_noise{multiplier:g}']=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise*multiplier),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal}


def development():
    frame,verified=load_data();frame.to_csv(OUT/'development_features.csv',index=False);rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[style.query_mask(valid,10)]
        for setting,models in predict(train,valid).items():
            table=valid if setting=='zero' else query;y=table.rating_arousal.to_numpy()
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Expanded-modal development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'development_ids':68,'development_trials':len(frame),
        'added_features_verified':verified,'sets':SETS,'scope':'Development only; EEG/EDA/ECG/pupil/respiration/eye-motion features; unchanged participant/video guards',
        'references':'Zero-rating intended-category prior; ten-rating category priors with noise multipliers 1/4 and hierarchical inference; quality-only predictors'},indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(6).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
