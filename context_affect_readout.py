"""Training-only visual cue slopes conditioned on known pre-task emotion groups."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
import affect_mean_readout as reference

personal,previous=reference.personal,reference.previous
key_sha,video_keys,STYLES=reference.key_sha,reference.video_keys,reference.STYLES
ALPHAS=reference.reference.ALPHAS
GROUPS=['global','intended','default','intended_offset','default_offset']
MEANS={'semantic':None,**{f'{group}_a{alpha:g}':(group,alpha) for group in GROUPS for alpha in ALPHAS}}


def labels(frame,group):
    if group=='default':return personal.defaults(frame)
    if group=='intended':return frame.intended_emotion.astype('string').str.strip().str.lower().replace('',pd.NA)
    raise ValueError('Only pre-task intended/default groups are supported')


def group_design(values,categories,levels,kind='conditional'):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]!=9 or len(categories)!=len(values) or not levels or len(set(levels))!=len(levels):
        raise ValueError('Aligned nine-coordinate rows and a training-only group vocabulary required')
    indicators=np.column_stack([categories.eq(level).fillna(False).to_numpy(dtype=float) for level in levels])
    if kind=='conditional':
        extra=(values[:,None,:]*indicators[:,:,None]).reshape(len(values),9*len(levels))
    elif kind=='offset':
        extra=3*indicators
    else:raise ValueError('Conditional slopes or matched group-only offsets required')
    # Conditional rows match additive norms; group-only offsets match average variance of nine standardized cues.
    return np.c_[values,extra]/np.sqrt(2)


def weighted_ridge(x,z,target,people):
    x,z,target,people=np.asarray(x,dtype=float),np.asarray(z,dtype=float),np.asarray(target,dtype=float),np.asarray(people)
    if x.ndim!=2 or z.ndim!=2 or x.shape[1]!=z.shape[1] or target.shape!=(len(x),) or people.shape!=(len(x),):
        raise ValueError('Aligned training design, targets and people required')
    if not np.isfinite(x).all() or not np.isfinite(z).all() or not np.isfinite(target).all():
        raise ValueError('Finite selected regression inputs required')
    _,index,count=np.unique(people,return_inverse=True,return_counts=True)
    weight=1/count[index];weight/=weight.mean()
    gram,total=x.T@(weight[:,None]*x),x.T@(weight*target)
    return {alpha:z@cho_solve(cho_factor(gram+alpha*np.eye(x.shape[1]),lower=True),total) for alpha in ALPHAS}


def mean_details(train,hidden,arrays):
    target=train.rating_arousal.to_numpy(dtype=float)
    sem_train=personal.semantic_prediction(train,train,'combined')
    sem_valid=personal.semantic_prediction(train,hidden,'combined')
    tx,vx=train.audio_row.to_numpy(dtype=int),hidden.audio_row.to_numpy(dtype=int)
    people=train.participant_id.to_numpy()
    a,b=np.flatnonzero(arrays['available'][tx]),np.flatnonzero(arrays['available'][vx])
    enough=len(a)>=30 and train.iloc[a].participant_id.nunique()>=3
    raw={'semantic':sem_valid};available={'semantic':np.ones(len(hidden),dtype=bool)}
    fallback={'semantic':np.zeros(len(hidden),dtype=bool)}
    geometry={'image_center':None,'image_scale':None,'groups':{}}
    global_fit=None
    if enough and len(b):
        values=arrays['mean'][tx[a],:9].astype(float);valid=arrays['mean'][vx[b],:9].astype(float)
        if not np.isfinite(values).all() or not np.isfinite(valid).all():raise ValueError('Finite selected available image rows required')
        center,scale=values.mean(axis=0),values.std(axis=0);scale=np.where(scale>1e-10,scale,1.)
        geometry['image_center'],geometry['image_scale']=center.tolist(),scale.tolist()
        x,z=(values-center)/scale,(valid-center)/scale
        global_fit=weighted_ridge(x,z,(target-sem_train)[a],people[a])
    for alpha in ALPHAS:
        name=f'global_a{alpha:g}';value=sem_valid.copy();present=np.zeros(len(hidden),dtype=bool)
        if global_fit is not None:value[b]+=global_fit[alpha];present[b]=True
        raw[name],available[name],fallback[name]=value,present,np.zeros(len(hidden),dtype=bool)
    for group in ['intended','default']:
        fitted=None;offsets=None;known_valid=np.zeros(len(b),dtype=bool)
        record={'levels':[],'fit_rows':0,'fit_ids':0,'performed':False}
        if global_fit is not None:
            training_labels=labels(train,group).iloc[a]
            levels=sorted(training_labels.dropna().unique())
            known_training=training_labels.isin(levels).to_numpy(dtype=bool)
            record.update(levels=list(levels),fit_rows=int(known_training.sum()),fit_ids=len(np.unique(people[a][known_training])))
            valid_labels=labels(hidden,group).iloc[b]
            known_valid=valid_labels.isin(levels).to_numpy(dtype=bool)
            if known_training.sum()>=30 and len(np.unique(people[a][known_training]))>=3 and known_valid.any():
                design=group_design(x[known_training],training_labels.iloc[np.flatnonzero(known_training)],levels)
                query=group_design(z[known_valid],valid_labels.iloc[np.flatnonzero(known_valid)],levels)
                fitted=weighted_ridge(design,query,(target-sem_train)[a][known_training],people[a][known_training])
                offset_design=group_design(x[known_training],training_labels.iloc[np.flatnonzero(known_training)],levels,'offset')
                offset_query=group_design(z[known_valid],valid_labels.iloc[np.flatnonzero(known_valid)],levels,'offset')
                offsets=weighted_ridge(offset_design,offset_query,(target-sem_train)[a][known_training],people[a][known_training])
                record['performed']=True
        geometry['groups'][group]=record
        for kind,fit in [(group,fitted),(group+'_offset',offsets)]:
            for alpha in ALPHAS:
                name=f'{kind}_a{alpha:g}';value=raw[f'global_a{alpha:g}'].copy()
                use=np.ones(len(hidden),dtype=bool)
                if fit is not None:
                    positions=b[known_valid];value[positions]=sem_valid[positions]+fit[alpha];use[positions]=False
                raw[name],available[name],fallback[name]=value,available[f'global_a{alpha:g}'].copy(),use
    assert set(raw)==set(MEANS) and all(np.isfinite(value).all() for value in raw.values())
    return raw,available,fallback,geometry


def fit_means(train,hidden,arrays):
    raw,available,_,_=mean_details(train,hidden,arrays)
    return raw,available


def fit_bank(train,hidden,arrays):
    people=train.participant_id.to_numpy()
    residuals={name:np.full(len(train),np.nan) for name in MEANS};inner=[]
    for pid in sorted(np.unique(people)):
        ix=np.flatnonzero(people==pid);held=train.iloc[ix]
        fit=previous.strict_training(train,held)
        raw,_,_,geometry=mean_details(fit,held.drop(columns='rating_arousal'),arrays)
        for name in MEANS:residuals[name][ix]=held.rating_arousal.to_numpy(dtype=float)-raw[name]
        inner.append({'participant_id':str(pid),'train_rows':len(fit),'train_ids':int(fit.participant_id.nunique()),'training_keys_sha256':key_sha(fit),'feature_geometry':geometry})
    raw,available,fallback,geometry=mean_details(train,hidden,arrays)
    bank,diagnostic={}, {'training_keys_sha256':key_sha(train),'inner_folds':inner,'feature_geometry':geometry,'models':{}}
    for name in MEANS:
        assert np.isfinite(residuals[name]).all()
        prior=personal.old.fit_prior(train,residuals[name],.1,True)
        joint,_=personal.fit_prior(train,residuals[name],prior,.1)
        bank[name]={'raw':raw[name],'available':available[name],'reference':prior,'joint':joint,'fallback_global':fallback[name]}
        diagnostic['models'][name]={'residual_sha256':personal.old.array_sha(residuals[name]),
            'raw_sha256':personal.old.array_sha(raw[name]),'available_rows':int(available[name].sum()),
            'fallback_global_rows':int(fallback[name].sum()),
            'reference_sha256':personal.old.array_sha(np.r_[prior['mean'],prior['covariance'].ravel(),prior['profile'],prior['noise']]),
            'joint_covariance_sha256':personal.old.array_sha(joint['covariance'])}
    return bank,diagnostic


def predictions(ordered,positions,bank):
    known=ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape!=(10,) or not np.isfinite(known).all():raise ValueError('Exactly ten finite own calibration ratings required')
    result={}
    for name,entry in bank.items():
        raw,prior=entry['raw'][positions],entry['reference']
        mean=raw+personal.old.mean_values(prior,ordered);residual=known-mean[:10]
        values={'population':mean[10:],'half':mean[10:]+.5*np.median(residual),
            'intended':mean[10:]+personal.old.conditional_adjustment(prior,ordered,residual),
            'joint':personal.predict(ordered,raw,entry['joint'])}
        for style,value in values.items():result[name+'__'+style]=np.clip(value,1,9)
    for name,spec in MEANS.items():
        if spec is None:continue
        group,alpha=spec
        for style in STYLES:
            if group!='global':
                unknown=bank[name]['fallback_global'][positions][10:]
                result[name+'__'+style][unknown]=result[f'global_a{alpha:g}__{style}'][unknown]
            missing=~bank[name]['available'][positions][10:]
            result[name+'__'+style][missing]=result['semantic__'+style][missing]
    assert len(result)==64 and all(np.isfinite(value).all() for value in result.values())
    return result
