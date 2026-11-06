"""Use other development participants' second-day ratings without changing day-one queries."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import hierarchical_style_study as hierarchy
import expanded_context_study as expanded
from marker_context import intended_context,median_prior
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/multiday_context'


def hashes():
    return {**hierarchy.hashes(),'multiday_context_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def video_key(series):return series.map(lambda x:Path(str(x).replace('\\','/')).name.casefold())


def load_data():
    day1,plan=expanded.load_data();day1=day1.copy();day1['video']=video_key(day1.video)
    table=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    extra=table.loc[table.participant_id.isin(plan['development_ids'])&table.day.eq(2),
                    ['participant_id','day','cohort','start_marker','video','rating_arousal']].copy()
    extra.rating_arousal=pd.to_numeric(extra.rating_arousal,errors='coerce')
    assert extra.rating_arousal.notna().all() and extra.rating_arousal.between(1,9).all()
    assert not extra.duplicated(['participant_id','day','start_marker']).any()
    extra['intended_emotion']=intended_context(extra);assert extra.intended_emotion.ne('missing_context').all()
    extra['video']=video_key(extra.video)
    return day1,extra,plan


def training_pool(day1,extra,valid,condition):
    pool=day1 if condition=='day1' else pd.concat([day1,extra],ignore_index=True)
    train=strict_training(pool,valid);train['source_participant_id']=train.participant_id
    if condition=='multiday_session':train['participant_id']=train.participant_id+'_day'+train.day.astype(int).astype(str)
    assert set(train.source_participant_id).isdisjoint(valid.participant_id)
    assert set(train.video).isdisjoint(valid.video)
    return train


def predict(train,valid):
    n=10;style=hierarchy.style;base=median_prior(train,valid,'intended_emotion')
    known=valid.rating_arousal.iloc[:n].to_numpy()-base[:n];mask=style.query_mask(valid,n)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    gaussian=style.posterior(c,known,n,noise*4)
    robust,_=expanded.models.robust_posterior(c,known,n,noise*4,'student',3.)
    prior=hierarchy.fit_prior(train,'latent_0.5');latent=hierarchy.conditional_adjustment(prior,valid,known,True)
    anchor=float(train.rating_arousal.median());a=np.c_[np.ones(n),base[:n]-anchor]
    coef=np.linalg.solve(a.T@a+np.diag([10.,10.]),a.T@known);affine=np.c_[np.ones(len(valid)-n),base[n:]-anchor]@coef
    return {name:np.clip(base[n:]+delta,1,9)[mask] for name,delta in
            [('gaussian',gaussian),('robust',robust),('hierarchical',latent),('affine',affine)]}


def development():
    day1,extra,plan=load_data();rows=[];records=[]
    for pid in sorted(day1.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(day1.loc[day1.participant_id.eq(pid)]);query=valid.iloc[10:].loc[hierarchy.style.query_mask(valid,10)]
        for condition in ['day1','multiday_person','multiday_session']:
            train=training_pool(day1,extra,valid,condition)
            for model,pred in predict(train,valid).items():
                name=condition+'__'+model
                rows.append({'participant_id':pid,'model':name,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                    'train_rows':len(train),'training_source_ids':train.source_participant_id.nunique(),
                    'training_groups':train.participant_id.nunique(),'query_rows':len(query)})
                for (_,trial),value in zip(query.iterrows(),pred):
                    records.append({'participant_id':pid,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Multiday-context development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby('model').mae.mean().sort_values();summary.to_csv(OUT/'development_summary.csv')
    baseline=summary[[x for x in summary.index if x.startswith('day1__')]].idxmin()
    selected=summary[[x for x in summary.index if not x.startswith('day1__')]].idxmin()
    paired=expanded.models.previous.paired(scores,selected,baseline)
    config={'source_hashes':hashes(),'development_ids':68,'evaluation_day1_trials':len(day1),'extra_day2_ratings':len(extra),
        'extra_day2_ids':extra.participant_id.nunique(),'selected':selected,'baseline':baseline,'paired':paired,
        'fresh_gate_passed':paired['gain']>=.01 and paired['improved_ids']/68>=.6,
        'scope':'Development only; unchanged day-one query set and ten-rating budget; every held-out ID and its videos excluded from all training days before any session regrouping',
        'independence':'Session groups are repeated observations of the same 68 release IDs, not additional independent people',
        'training_coverage':'Extra day-two official ratings support context-only models; no claim that these all have usable physiological windows',
        'reserved_test_ids':plan['reserved_test_ids']}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2));print(summary.to_string(),flush=True);print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):development()
