"""Pretask context baselines and physiological residual models with strict ID/video validation."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import QuantileRegressor,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

import modal_study as previous
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/context'
CONTEXT=['default_emotion_label','expected_emotion_label','video_theme']
CAT=CONTEXT+['gender']
CANDIDATES=['median','default_median','expected_median','theme_median','semantic_quantile','context_quantile',
            'context_hgb','context_quality','context_new','context_all','context_linear_all',
            'residual_quarter','residual_full']


def protocol():return json.loads((ROOT/'context_protocol.json').read_text())


def hashes():
    return {**previous.hashes(),**{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        for name in ['context_study.py','context_protocol.json']}}


LOADED_HASHES=hashes()


def load_development():
    old=json.loads((previous.OUT/'study_plan.json').read_text());assert old['source_hashes']==previous.hashes()
    frame=pd.concat([pd.read_csv(previous.OUT/'train_features.csv'),pd.read_csv(previous.OUT/'test_features.csv')],ignore_index=True)
    assert set(frame.participant_id)==set(protocol()['development_ids']) and frame.cohort.eq(2).all()
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.cohort.eq(2)&labels.day.eq(1)]
    assert labels.expected_emotion_source.dropna().isin(['emotinder','default']).all()
    for col in ['default_emotion_label','video_theme']:
        assert labels.groupby('video')[col].nunique().le(1).all(),'Supposed stimulus context varies by response'
    frame=frame.drop(columns=[c for c in CONTEXT+['gender','age'] if c in frame])
    frame=frame.merge(labels[['participant_id','start_marker']+CONTEXT],on=['participant_id','start_marker'],validate='one_to_one')
    people=pd.read_csv(ROOT/'sample/participants_train.csv',na_values=['TESTSUBJECT'])
    frame=frame.merge(people[['participant_id','age','gender']],on='participant_id',validate='many_to_one')
    for col in CAT:frame[col]=frame[col].fillna('missing').astype(str)
    frame['age']=pd.to_numeric(frame.age,errors='coerce')
    assert len(frame)==1914
    return frame


def design(columns,numeric):
    transforms=[]
    if columns:transforms.append(('context',OneHotEncoder(handle_unknown='ignore',sparse_output=False),columns))
    if numeric:transforms.append(('numeric',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()),numeric))
    return ColumnTransformer(transforms,remainder='drop')


def fit_base(name,train):
    semantic=name=='semantic_quantile';cats=CONTEXT if semantic else CAT
    numeric=[] if semantic else ['age']
    if name=='context_quality':numeric+=previous.GROUPS['quality']
    elif name=='context_new':numeric+=previous.GROUPS['new']
    elif name in ('context_all','context_linear_all'):numeric+=previous.GROUPS['all']
    if name in ('semantic_quantile','context_quantile','context_linear_all'):
        estimator=QuantileRegressor(quantile=.5,alpha=.01,solver='highs')
    else:estimator=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,max_iter=150,
        max_leaf_nodes=7,max_bins=32,min_samples_leaf=30,l2_regularization=10,
        early_stopping=False,random_state=protocol()['seed'])
    model=make_pipeline(design(cats,numeric),estimator)
    model.fit(train,train.rating_arousal)
    return model


def normalize_body(frame):
    columns=previous.GROUPS['all'];x=frame[columns].to_numpy(dtype=float).copy()
    for person in frame.participant_id.unique():
        ix=np.flatnonzero(frame.participant_id.eq(person).to_numpy());v=x[ix]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            center=np.nanmedian(v,axis=0);scale=np.nanquantile(v,.75,axis=0)-np.nanquantile(v,.25,axis=0)
        scale=np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)
        x[ix]=np.clip((v-center)/scale,-5,5)
    return x


def predict(name,train,test,cache=None):
    if name=='median':return np.full(len(test),train.rating_arousal.median())
    if name.endswith('_median'):
        column={'default_median':'default_emotion_label','expected_median':'expected_emotion_label','theme_median':'video_theme'}[name]
        stats=train.groupby(column).rating_arousal.agg(['median','count']);base=train.rating_arousal.median()
        count=test[column].map(stats['count']).fillna(0).to_numpy();value=test[column].map(stats['median']).fillna(base).to_numpy()
        return base+count/(count+5)*(value-base)
    cache={} if cache is None else cache
    if name.startswith('residual_'):
        if 'context_quantile' not in cache:cache['context_quantile']=fit_base('context_quantile',train)
        prior=cache['context_quantile'];residual=train.rating_arousal.to_numpy()-prior.predict(train)
        offset=pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
        target=residual-offset
        model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),
            StandardScaler(),Ridge(alpha=1000,fit_intercept=False))
        model.fit(normalize_body(train),target)
        blend=.25 if name=='residual_quarter' else 1.
        return np.clip(prior.predict(test)+blend*model.predict(normalize_body(test)),1,9)
    if name not in cache:cache[name]=fit_base(name,train)
    return np.clip(cache[name].predict(test),1,9)


def select(frame):
    assert hashes()==LOADED_HASHES,'Source changed before validation; restart'
    rows=[]
    for person in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid);cache={}
        mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy();y=valid.rating_arousal.to_numpy()
        for name in CANDIDATES:
            pred=predict(name,train,valid,cache)
            rows.append({'participant_id':person,'setting':'zero','model':name,'mae':float(np.mean(abs(y-pred))),
                         'train_rows':len(train),'test_rows':len(valid)})
            offset=.5*np.median(y[:10]-pred[:10]);cal=np.clip(pred[10:]+offset,1,9)[mask]
            rows.append({'participant_id':person,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(y[10:][mask]-cal))),
                         'train_rows':len(train),'test_rows':int(mask.sum())})
        print('Context development',person,flush=True)
    assert hashes()==LOADED_HASHES,'Source changed during validation; restart'
    return pd.DataFrame(rows)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        frame=load_development();frame.to_csv(OUT/'development_features.csv',index=False)
        scores=select(frame);scores.to_csv(OUT/'development_cv.csv',index=False)
        summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
        (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'candidates':CANDIDATES,
            'interpretation':'Development only; pretreatment context gains and physiological increments are separate endpoints'},indent=2))
        print(summary.to_string(index=False),flush=True)
