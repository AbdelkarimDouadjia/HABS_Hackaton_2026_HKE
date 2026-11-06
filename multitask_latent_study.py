"""Arousal readouts using training-only valence supervision and frozen EEG features."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

import eegfm_study as fm
import context_study as context
import rating_style_study as style
from marker_context import median_prior
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/multitask_latent'
N=10


def hashes():
    return {**style.hashes(),'multitask_latent_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def load_data():
    frame,embeddings,encoder=fm.load_data()
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1),['participant_id','start_marker','rating_valence']].rename(columns={'rating_valence':'aux_valence'})
    frame=frame.merge(labels,on=['participant_id','start_marker'],validate='one_to_one')
    assert len(frame)==1914 and frame.aux_valence.between(1,9).all()
    return frame,embeddings,encoder


def centered_target(train,values):
    table=train[['participant_id','intended_emotion']].copy();table['rating_arousal']=values
    residual=np.asarray(values)-median_prior(table,table,'intended_emotion')
    offset=pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    return residual-offset


def adjustments(train,test,embeddings):
    a=fm.normalize(embeddings[train.fm_index.to_numpy()],train.participant_id.to_numpy())
    b=fm.normalize(embeddings[test.fm_index.to_numpy()],test.participant_id.to_numpy())
    groups={'eeg':(a,b),'fusion':(np.c_[a,context.normalize_body(train)],np.c_[b,context.normalize_body(test)])}
    arousal=centered_target(train,train.rating_arousal.to_numpy())
    valence=train.aux_valence.to_numpy()
    target=np.c_[arousal,centered_target(train,valence),centered_target(train,abs(valence-5))]
    scale=np.maximum(target.std(axis=0),1e-6);target=target/scale
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    result={}
    for group,(x,z) in groups.items():
        transform=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler())
        x=transform.fit_transform(x);z=transform.transform(z)
        for tasks in ['arousal','multitask']:
            y=target[:,:1] if tasks=='arousal' else target
            for components in [4,12]:
                pls=PLSRegression(n_components=min(components,x.shape[1],len(x)-1),scale=False,max_iter=1000)
                pls.fit(x,y);name=f'{group}_{tasks}_{components}'
                result[name+'_linear']=pls.predict(z)[:,0]*scale[0]
                latent=make_pipeline(StandardScaler(),SVR(C=1,epsilon=.1,gamma='scale'))
                latent.fit(pls.transform(x),arousal,svr__sample_weight=weights)
                result[name+'_kernel']=latent.predict(pls.transform(z))
    return result


def predict(train,valid,embeddings):
    base=median_prior(train,valid,'intended_emotion');mask=style.query_mask(valid,N)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid)
    c=.5*c+.5*np.diag(np.diag(c));known=valid.rating_arousal.iloc[:N].to_numpy()
    zero={'intended_median':base}
    calibrated={'category_style':np.clip(base[N:]+style.posterior(c,known-base[:N],N,noise),1,9)[mask]}
    for name,delta in adjustments(train,valid,embeddings).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta
            zero[key]=np.clip(p,1,9)
            calibrated[key]=np.clip(p[N:]+style.posterior(c,known-p[:N],N,noise),1,9)[mask]
    return {'zero':zero,'ten_ratings':calibrated}


def development():
    frame,embeddings,encoder=load_data();rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[N:].loc[style.query_mask(valid,N)]
        for setting,predictions in predict(train,valid,embeddings).items():
            table=valid if setting=='zero' else query;y=table.rating_arousal.to_numpy()
            for name,pred in predictions.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Multitask latent development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    config={'source_hashes':hashes(),'encoder':encoder,'development_ids':40,'development_trials':len(frame),
            'primary':'Arousal MAE; valence and its absolute deviation from midpoint are training-only auxiliary targets',
            'primary_calibration_budget':N,'scope':'Development only, same physiological-window benchmark; offline feature-only alignment',
            'controls':'Single-target PLS with identical components/readouts; zero-rating category median; ten-rating category-style prior'}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
