"""Learn within-person arousal differences, anchored by chronological personal ratings."""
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

import modal_study as previous
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/pairwise_study'
MODELS=['new_ridge_raw','new_ridge_iqr','all_ridge_raw','all_ridge_iqr','new_hgb_raw','new_hgb_iqr',
        'time_ridge_raw','time_ridge_iqr','core_knn_local','new_knn_local','all_knn_local']
GROUPS={key:previous.GROUPS[key] for key in ['new','all']}
GROUPS['time']=['start_s']
GROUPS['core']=['heart_rate','heart_rate_change','eda_level','eda_rise','pupil_relative_change','pupil_late_change']


def protocol():return json.loads((ROOT/'pairwise_protocol.json').read_text())


def hashes():
    return {**previous.hashes(),**{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            for name in ['pairwise_study.py','pairwise_protocol.json']}}


LOADED_HASHES=hashes()


def choices():
    p=protocol()
    return [f'prior_s{s}' for s in p['prior_shrinkage']]+[
        f'{model}__s{s}__b{b:g}' for model in MODELS for s in p['prior_shrinkage'] for b in p['blends']]


def decode(name):
    if name.startswith('prior_s'):return None,int(name.removeprefix('prior_s')),0.
    model,s,b=name.split('__')
    return model,int(s[1:]),float(b[1:])


def rating_scale(values):
    return max(float(np.diff(np.quantile(np.asarray(values,dtype=float),[.25,.75]))[0]),1.)


def query_rows(valid,n):
    return valid.iloc[n:].loc[~valid.video.iloc[n:].isin(valid.video.iloc[:n])].copy()


def prior_value(train,known,s):
    population=float(train.rating_arousal.median())
    if s<0:return population
    weight=len(known)/(len(known)+s)
    return population+weight*(float(np.median(known))-population)


def training_pairs(train,columns,mode):
    """Pairs stay within one training ID; reverse pairs enforce symmetric supervision."""
    p=protocol();xs=[];ys=[];owners=[];scales=[]
    for person,g in train.groupby('participant_id',sort=True):
        g=chronological(g);x=g[columns].to_numpy(dtype=float);y=g.rating_arousal.to_numpy(dtype=float)
        i,j=np.triu_indices(len(g),1)
        if not len(i):continue
        seed=p['seed']+sum((index+1)*ord(c) for index,c in enumerate(str(person)))
        use=np.random.default_rng(seed).choice(len(i),min(p['unordered_pairs_per_person'],len(i)),replace=False)
        a,b=i[use],j[use];unit=rating_scale(y);scales.append(unit)
        delta=x[a]-x[b];target=(y[a]-y[b])/(unit if mode=='iqr' else 1.)
        xs.extend([delta,-delta]);ys.extend([target,-target]);owners.extend([person]*(2*len(use)))
    if not xs:raise ValueError('No within-person training pairs')
    return np.concatenate(xs),np.concatenate(ys),np.asarray(owners),float(np.median(scales))


def fit_delta(name,train):
    group,estimator,mode=name.split('_');columns=GROUPS[group]
    x,y,owners,unit=training_pairs(train,columns,mode)
    if estimator=='knn':
        metric=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),
                             StandardScaler(with_mean=False))
        metric.fit(x)
        return metric,columns,mode,unit
    if estimator=='ridge':model=Ridge(alpha=1000,fit_intercept=False)
    else:model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=60,learning_rate=.05,
        max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,l2_regularization=10,
        early_stopping=False,random_state=protocol()['seed'])
    pipeline=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True),
                           StandardScaler(with_mean=False),model)
    fit_args={}
    if estimator=='ridge':
        counts=pd.Series(owners).value_counts();weights=1/pd.Series(owners).map(counts).to_numpy();weights/=weights.mean()
        fit_args['ridge__sample_weight']=weights
    pipeline.fit(x,y,**fit_args)
    return pipeline,columns,mode,unit


def adjustment(fitted,valid,n):
    """Read first-n ratings only; later query ratings never enter prediction."""
    model,columns,mode,unit=fitted
    known=valid.rating_arousal.iloc[:n].to_numpy(dtype=float)
    query=query_rows(valid,n)
    a=query[columns].to_numpy(dtype=float);b=valid[columns].iloc[:n].to_numpy(dtype=float)
    delta=(a[:,None,:]-b[None,:,:]).reshape(-1,len(columns))
    if mode=='local':
        # Exclude unavailable dimensions from distance; zero/missing ties must not select early ratings arbitrarily.
        finite=np.isfinite(delta);distance=np.sum(np.where(finite,model.transform(delta)**2,0),axis=1)/np.maximum(finite.sum(axis=1),1)
        distance[finite.sum(axis=1)<max(2,len(columns)/2)]=np.inf
        distance=distance.reshape(len(query),n);result=np.zeros(len(query))
        for i,d in enumerate(distance):
            available=d[np.isfinite(d)]
            if not len(available):continue
            threshold=np.sort(available)[min(3,len(available))-1]
            result[i]=np.median(known[d<=threshold+1e-12])-np.median(known)
        return result
    prediction=.5*(model.predict(delta)-model.predict(-delta))
    if mode=='iqr':
        weight=n/(n+protocol()['scale_shrinkage'])
        prediction*=weight*rating_scale(known)+(1-weight)*unit
    prediction=np.clip(prediction,-8,8).reshape(len(query),n)
    return np.median(known[None,:]+prediction,axis=1)-np.median(known)


def predict_choice(name,train,valid,n,fitted=None):
    model,s,blend=decode(name);known=valid.rating_arousal.iloc[:n].to_numpy(dtype=float)
    result=np.full(len(query_rows(valid,n)),prior_value(train,known,s))
    if model is not None:result+=blend*adjustment(fitted if fitted is not None else fit_delta(model,train),valid,n)
    return np.clip(result,1,9)


def select(pool,progress=False):
    assert hashes()==LOADED_HASHES,'Source changed during worker lifetime; restart'
    p=protocol();rows=[];candidate_order=choices()
    for person in sorted(pool.participant_id.unique()):
        valid=chronological(pool.loc[pool.participant_id.eq(person)]);train=strict_training(pool,valid)
        fitted={name:fit_delta(name,train) for name in MODELS}
        for n in p['budgets']:
            query=query_rows(valid,n);y=query.rating_arousal.to_numpy();known=valid.rating_arousal.iloc[:n].to_numpy()
            if not len(query):raise ValueError('No independent query trials')
            corrections={name:adjustment(model,valid,n) for name,model in fitted.items()}
            for candidate in candidate_order:
                model,s,blend=decode(candidate);pred=np.full(len(y),prior_value(train,known,s))
                if model is not None:pred+=blend*corrections[model]
                rows.append({'validation_id':person,'budget':n,'candidate':candidate,
                    'mae':float(np.mean(abs(y-np.clip(pred,1,9)))),'training_rows':len(train),
                    'training_ids':train.participant_id.nunique(),'query_rows':len(query)})
        if progress:print('Pairwise development',person,flush=True)
    scores=pd.DataFrame(rows);selected={}
    for n,g in scores.groupby('budget'):
        means=g.groupby('candidate').mae.mean().reindex(candidate_order)
        selected[int(n)]={'selected':means.idxmin(),'prior':means.iloc[:len(p['prior_shrinkage'])].idxmin()}
    assert hashes()==LOADED_HASHES,'Source changed during validation; discard this run and restart'
    return selected,scores


def paired_summary(scores,selected):
    rows=[]
    for n,choice in selected.items():
        wide=scores.loc[scores.budget.eq(n)].pivot(index='validation_id',columns='candidate',values='mae')
        difference=(wide[choice['prior']]-wide[choice['selected']]).to_numpy()
        samples=np.random.default_rng(protocol()['seed']).integers(0,len(wide),size=(10000,len(wide)))
        lo,hi=np.quantile(difference[samples].mean(axis=1),[.025,.975])
        rows.append({'budget':n,**choice,'prior_mae':wide[choice['prior']].mean(),
            'selected_mae':wide[choice['selected']].mean(),'prior_minus_selected':difference.mean(),
            'ci_low':lo,'ci_high':hi,'improved_ids':int((difference>1e-12).sum()),'ids':len(wide),
            'warning':'Development-selected candidates; intervals are descriptive and optimistically selected'})
    return pd.DataFrame(rows)


def development():
    p=protocol();old=json.loads((previous.OUT/'study_plan.json').read_text())
    assert old['source_hashes']==previous.hashes(),'Earlier source changed; preserve its completed experiment'
    assert set(p['development_ids']).isdisjoint(p['fresh_ids'])
    assert all(not (previous.OUT/folder/f'{pid}.csv').exists() for pid in p['fresh_ids'] for folder in ['base','features'])
    frame=previous.load_frame(p['development_ids'],2)
    frame.to_csv(OUT/'development_features.csv',index=False)
    selected,scores=select(frame,progress=True);scores.to_csv(OUT/'development_cv.csv',index=False)
    summary=paired_summary(scores,selected);summary.to_csv(OUT/'development_summary.csv',index=False)
    primary=summary.loc[summary.budget.eq(p['primary_budget'])].iloc[0]
    gate=bool(primary.prior_minus_selected>=p['gate_min_development_gain'] and
              primary.improved_ids/primary.ids>=p['gate_min_improved_fraction'])
    config={'source_hashes':hashes(),'selected':selected,'fresh_gate_passed':gate,
            'development_ids':len(p['development_ids']),'development_trials':len(frame),
            'fresh_signals_unread':True,'interpretation':'Previously observed cohort-2 IDs only; not fresh confirmation'}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.to_string(index=False),flush=True);print('Fresh-data gate:',gate,flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
