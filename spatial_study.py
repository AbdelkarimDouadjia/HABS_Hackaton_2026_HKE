"""Spatial EEG representations measured against pre-video context baselines."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from threadpoolctl import threadpool_limits

import context_study as context
from improve_models import strict_training
from participant_study import chronological
from spatial_features import signature as covariance_signature
from spatial_models import prepare_covariances,spoc_filters,spoc_features,log_features

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/spatial'
CANDIDATES=['median','default_median','context_hgb','raw_spoc','aligned_spoc','dynamic_spoc',
            'quantile_spoc','log_full','log_change','log_svr','spatial_body_fusion','conditional_spoc','conditional_fusion']


def hashes():
    return {**context.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
        for n in ['spatial_study.py','spatial_models.py','spatial_features.py']}}


LOADED_HASHES=hashes()


def load_data():
    frame=context.load_development();arrays=[];locations=[];offset=0
    for person in sorted(frame.participant_id.unique()):
        meta=json.loads((OUT/'covariances'/f'{person}.json').read_text())
        assert meta['source']==covariance_signature()
        with np.load(OUT/'covariances'/f'{person}.npz',allow_pickle=False) as z:
            arrays.append(z['cov']);table=pd.DataFrame({'participant_id':person,'start_marker':z['marker'],
                'cov_start_s':z['start_s'],'spatial_quality':z['quality'],'cov_index':np.arange(len(z['marker']))+offset})
            assert not table.start_marker.duplicated().any();locations.append(table);offset+=len(table)
    frame=frame.merge(pd.concat(locations,ignore_index=True),on=['participant_id','start_marker'],validate='one_to_one')
    assert len(frame)==1914;np.testing.assert_allclose(frame.start_s,frame.cov_start_s)
    return frame,np.concatenate(arrays)


def person_center(train,residual):
    return residual-pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()


def context_interactions(train,test,arrays):
    levels=sorted(train.default_emotion_label.unique())
    result=[]
    for frame,x in zip([train,test],arrays):
        encoded=np.column_stack([frame.default_emotion_label.eq(level).to_numpy() for level in levels])
        result.append(np.c_[x,np.einsum('nc,nd->ncd',encoded,x).reshape(len(frame),-1)])
    return tuple(result)


def feature_bank(train,test,covs):
    train_cov=covs[train.cov_index.to_numpy()];test_cov=covs[test.cov_index.to_numpy()]
    raw,valid=prepare_covariances(train_cov,train.participant_id.to_numpy(),False)
    raw_test,valid_test=prepare_covariances(test_cov,test.participant_id.to_numpy(),False)
    aligned,_=prepare_covariances(train_cov,train.participant_id.to_numpy(),True)
    aligned_test,_=prepare_covariances(test_cov,test.participant_id.to_numpy(),True)
    baseline=context.predict('default_median',train,test);training_baseline=context.predict('default_median',train,train)
    residual=train.rating_arousal.to_numpy()-training_baseline;centered=person_center(train,residual)
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    bank={}
    for name,a,b,target,dynamic in [('raw_spoc',raw,raw_test,train.rating_arousal.to_numpy(),False),
        ('aligned_spoc',aligned,aligned_test,centered,False),('dynamic_spoc',aligned,aligned_test,centered,True)]:
        filters=spoc_filters(a,target,valid,weights,dynamic=dynamic)
        bank[name]=(spoc_features(a,filters,valid),spoc_features(b,filters,valid_test))
    full,change=log_features(aligned,valid);full_test,change_test=log_features(aligned_test,valid_test)
    bank['log_full']=(full,full_test);bank['log_change']=(change,change_test)
    a,b=bank['aligned_spoc']
    bank['spatial_body_fusion']=(np.c_[a,context.normalize_body(train)],np.c_[b,context.normalize_body(test)])
    bank['conditional_spoc']=context_interactions(train,test,bank['aligned_spoc'])
    bank['conditional_fusion']=context_interactions(train,test,bank['spatial_body_fusion'])
    bank['quantile_spoc']=bank['aligned_spoc'];bank['log_svr']=bank['log_full']
    for name,(a,b) in bank.items():bank[name]=(np.c_[a,train.spatial_quality],np.c_[b,test.spatial_quality])
    return bank,baseline,residual,centered,weights


def fit_predict(name,arrays,target,weights):
    if name=='quantile_spoc':model=QuantileRegressor(quantile=.5,alpha=.03,solver='highs',fit_intercept=False)
    elif name=='log_svr':model=LinearSVR(C=.01,epsilon=.1,fit_intercept=False,dual=True,max_iter=10000,random_state=20261112)
    else:model=Ridge(alpha=3000 if name.startswith('conditional_') else 1000,fit_intercept=False)
    pipeline=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler(),model)
    key=list(pipeline.named_steps)[-1]
    pipeline.fit(arrays[0],target,**{key+'__sample_weight':weights})
    return pipeline.predict(arrays[1])


def development():
    frame,covs=load_data();frame.to_csv(OUT/'development_features.csv',index=False);rows=[]
    for person in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES,'Source changed during worker lifetime; restart'
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid)
        bank,baseline,residual,centered,weights=feature_bank(train,valid,covs)
        predictions={name:context.predict(name,train,valid) for name in ['median','default_median','context_hgb']}
        for name,arrays in bank.items():
            target=residual if name=='raw_spoc' else centered
            adjustment=fit_predict(name,arrays,target,weights)
            predictions[name]=np.clip(baseline+adjustment,1,9)
            predictions[name+'_quarter']=np.clip(baseline+.25*adjustment,1,9)
        y=valid.rating_arousal.to_numpy();mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy()
        for name,prediction in predictions.items():
            rows.append({'participant_id':person,'setting':'zero','model':name,'mae':float(np.mean(abs(y-prediction))),
                         'train_rows':len(train),'test_rows':len(valid)})
            cal=np.clip(prediction[10:]+.5*np.median(y[:10]-prediction[:10]),1,9)[mask]
            rows.append({'participant_id':person,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(y[10:][mask]-cal))),
                         'train_rows':len(train),'test_rows':int(mask.sum())})
        print('Spatial development',person,flush=True)
    assert hashes()==LOADED_HASHES,'Source changed during validation; discard this run'
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'candidate_families':CANDIDATES,
        'scope':'Previously observed cohort-2 IDs only; label-free test alignment uses its complete feature batch, not ratings'},indent=2))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
