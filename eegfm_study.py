"""Strict development evaluation of frozen EEG foundation embeddings and multimodal heads."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR,SVR
from threadpoolctl import threadpool_limits

import context_study as context
from marker_context import intended_context,median_prior
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
FEATURES=ROOT/'out/eegfm/features'
OUT=ROOT/'out/eegfm/marker_context'
HEADS=['raw_ridge','aligned_ridge','aligned_linear','aligned_kernel','conditional_ridge',
       'fusion_ridge','hierarchical_ridge','conditional_hgb']


def hashes():
    return {**context.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
        for n in ['eegfm_study.py','eegfm_features.py','marker_context.py','eegfm_protocol.json']}}


LOADED_HASHES=hashes()


def load_data():
    frame=context.load_development();frame['intended_emotion']=intended_context(frame)
    assert frame.intended_emotion.eq(frame.expected_emotion_label).all(),'Public event lookup changed'
    arrays=[];locations=[];offset=0;model=None
    source=hashlib.sha256((ROOT/'eegfm_features.py').read_bytes()).hexdigest()
    for person in sorted(frame.participant_id.unique()):
        p=FEATURES/f'{person}.npz';meta=json.loads(p.with_suffix('.json').read_text())
        assert meta['source']==source and meta['model']['checkpoint_tensors_verified']==221
        if model is None:model=meta['model']
        else:assert model==meta['model'],'Mixed encoder checkpoints or software environments'
        with np.load(p,allow_pickle=False) as z:
            arrays.append(z['features']);n=len(z['marker'])
            locations.append(pd.DataFrame({'participant_id':person,'start_marker':z['marker'],
                'fm_start_s':z['start_s'],'fm_quality':z['quality'],'fm_index':np.arange(n)+offset}));offset+=n
    frame=frame.merge(pd.concat(locations,ignore_index=True),on=['participant_id','start_marker'],validate='one_to_one')
    assert len(frame)==1914;np.testing.assert_allclose(frame.start_s,frame.fm_start_s)
    return frame,np.concatenate(arrays),model


def normalize(x,persons):
    result=np.asarray(x,dtype=float).copy()
    for person in np.unique(persons):
        ix=np.flatnonzero(persons==person);v=result[ix]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            med=np.nanmedian(v,axis=0);scale=np.nanquantile(v,.75,axis=0)-np.nanquantile(v,.25,axis=0)
        scale=np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)
        result[ix]=np.clip((v-med)/scale,-5,5)
    return result


def head_predictions(train,test,embeddings):
    raw=np.asarray(embeddings[train.fm_index.to_numpy()],dtype=float)
    raw_test=np.asarray(embeddings[test.fm_index.to_numpy()],dtype=float)
    aligned=normalize(raw,train.participant_id.to_numpy());aligned_test=normalize(raw_test,test.participant_id.to_numpy())
    baseline=median_prior(train,test,'intended_emotion')
    residual=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    offsets=pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    centered=residual-offsets
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    base_design=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler())
    x=base_design.fit_transform(aligned);z=base_design.transform(aligned_test)
    pca=PCA(n_components=min(64,len(train)-1,x.shape[1]),svd_solver='randomized',random_state=20261112)
    low=pca.fit_transform(x);low_test=pca.transform(z)
    levels=sorted(train.intended_emotion.unique())
    categories=np.column_stack([train.intended_emotion.eq(c).to_numpy() for c in levels])
    categories_test=np.column_stack([test.intended_emotion.eq(c).to_numpy() for c in levels])
    conditional=np.c_[low,np.einsum('nc,nd->ncd',categories,low).reshape(len(train),-1)]
    conditional_test=np.c_[low_test,np.einsum('nc,nd->ncd',categories_test,low_test).reshape(len(test),-1)]
    designs={'raw_ridge':(raw,raw_test),'aligned_ridge':(aligned,aligned_test),
        'aligned_linear':(aligned,aligned_test),'aligned_kernel':(aligned,aligned_test),
        'conditional_ridge':(conditional,conditional_test),
        'fusion_ridge':(np.c_[aligned,context.normalize_body(train)],np.c_[aligned_test,context.normalize_body(test)]),
        'conditional_hgb':(np.c_[aligned,categories],np.c_[aligned_test,categories_test])}
    predictions={};adjustments={}
    for name,(a,b) in designs.items():
        if name=='aligned_linear':estimator=LinearSVR(C=.01,epsilon=.1,fit_intercept=False,dual=True,max_iter=10000,random_state=20261112)
        elif name=='aligned_kernel':estimator=SVR(C=1,epsilon=.1,gamma='scale')
        elif name=='conditional_hgb':estimator=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,max_iter=100,
            max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=20261112)
        else:estimator=Ridge(alpha=3000 if name=='conditional_ridge' else 1000,fit_intercept=False)
        model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler(),estimator)
        key=list(model.named_steps)[-1];args={} if name=='conditional_hgb' else {key+'__sample_weight':weights}
        model.fit(a,residual if name=='raw_ridge' else centered,**args)
        adjustment=model.predict(b)
        if name!='fusion_ridge':adjustment[~np.isfinite(raw_test).any(axis=1)]=0.
        adjustments[name]=adjustment
    people=[];targets=[]
    for pid in sorted(train.participant_id.unique()):
        ix=np.flatnonzero(train.participant_id.eq(pid).to_numpy())
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);people.append(np.nanmedian(raw[ix],axis=0))
        targets.append(float(np.median(residual[ix])))
    trait=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),StandardScaler(),Ridge(alpha=100))
    trait.fit(np.asarray(people),np.asarray(targets));trait_test=np.zeros(len(test))
    for pid in test.participant_id.unique():
        ix=np.flatnonzero(test.participant_id.eq(pid).to_numpy())
        with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);person=np.nanmedian(raw_test[ix],axis=0)
        if np.isfinite(person).any():trait_test[ix]=trait.predict(person[None,:])[0]
    adjustments['hierarchical_ridge']=adjustments['aligned_ridge']+trait_test
    for name,adjustment in adjustments.items():
        predictions[name]=np.clip(baseline+adjustment,1,9)
        predictions[name+'_quarter']=np.clip(baseline+.25*adjustment,1,9)
    return predictions


def references(train,test):
    return {'median':np.full(len(test),train.rating_arousal.median()),
            'intended_median':median_prior(train,test,'intended_emotion')}


def development():
    frame,embeddings,model=load_data();frame.to_csv(OUT/'development_features.csv',index=False);rows=[]
    for person in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES,'Source changed during worker lifetime; restart'
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid)
        predictions=head_predictions(train,valid,embeddings)
        predictions.update(references(train,valid))
        y=valid.rating_arousal.to_numpy();mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy()
        for name,pred in predictions.items():
            rows.append({'participant_id':person,'setting':'zero','model':name,'mae':float(np.mean(abs(y-pred))),
                         'train_rows':len(train),'test_rows':len(valid)})
            cal=np.clip(pred[10:]+.5*np.median(y[:10]-pred[:10]),1,9)[mask]
            rows.append({'participant_id':person,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(y[10:][mask]-cal))),
                         'train_rows':len(train),'test_rows':int(mask.sum())})
        print('Foundation readout development',person,flush=True)
    assert hashes()==LOADED_HASHES,'Source changed during validation; discard this run'
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'encoder':model,
        'scope':'Previously observed cohort-2 IDs; frozen pretrained encoder, training-only readouts and feature-only batch alignment',
        'context_input':'Intended category from public event lookup only; no masked descriptive label fields are used by predictions'},indent=2))
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
