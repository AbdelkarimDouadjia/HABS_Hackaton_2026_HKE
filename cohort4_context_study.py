"""Cohort-4-only rating priors on all complete, officially rated recorded events."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import response_distribution_study as distribution
import robust_style_study as robust
from context_personalization import timing_rows
from improve_models import strict_training
from marker_context import intended_context,median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/context'


def hashes():
    return {**distribution.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
        for n in ['cohort4_context_study.py','cohort4_protocol.json']}}


LOADED_HASHES=hashes()


def load_data():
    plan=json.loads((ROOT/'cohort4_protocol.json').read_text())
    labels=ROOT/'sample/labels_train.csv';assert hashlib.sha256(labels.read_bytes()).hexdigest()==plan['labels_sha256']
    f=pd.read_csv(labels,na_values=['TESTSUBJECT'])
    f=f.loc[f.participant_id.isin(plan['development_ids'])&f.day.eq(1),
            ['participant_id','day','cohort','start_marker','video','rating_arousal']].copy()
    f.rating_arousal=pd.to_numeric(f.rating_arousal,errors='coerce');f=f.loc[f.rating_arousal.between(1,9)]
    tables=[]
    for pid in plan['development_ids']:
        path=ROOT/'data/cohort_metadata/PREPROCESSED'/pid/f'{pid}_day-1_metadata.json'
        raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==plan['metadata_sha256'][pid]
        metadata=json.loads(raw);timing=timing_rows(metadata)
        videos=pd.DataFrame([{'start_marker':e['marker_id'],'metadata_video':e['media_file']}
                            for e in metadata['events'] if e['trial_type']=='emotion_video'])
        timing=timing.merge(videos,on='start_marker',validate='one_to_one')
        table=f.loc[f.participant_id.eq(pid)].merge(timing,on='start_marker',validate='one_to_one')
        assert table.video.eq(table.metadata_video).all() and len(table)>=30
        tables.append(table.drop(columns='metadata_video'))
    frame=pd.concat(tables,ignore_index=True);frame['intended_emotion']=intended_context(frame)
    assert frame.cohort.eq(4).all() and frame.intended_emotion.ne('missing_context').all()
    assert set(frame.participant_id)==set(plan['development_ids']) and set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    return frame,plan


def predict(train,valid):
    n=10;style=distribution.previous.hierarchy.style;hierarchy=distribution.previous.hierarchy
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid)
    controls=style.predict_styles(train,valid,None,n,(c,noise,{}))
    selected=['zero_intended','offset_0.5','affine_ridge','style_s0.5_noise1_b1','style_s0.5_noise4_b1']
    result={name:controls[name] for name in selected}
    query_count=len(result['zero_intended'])
    result['population_median']=np.full(query_count,float(train.rating_arousal.median()))
    result['personal_median']=np.full(query_count,float(valid.rating_arousal.iloc[:n].median()))
    base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy()-base[:n]
    mask=style.query_mask(valid,n);prior=hierarchy.fit_prior(train,'latent_0.5')
    result['hierarchical_style']=np.clip(base[n:]+hierarchy.conditional_adjustment(prior,valid,known,True),1,9)[mask]
    c=.5*c+.5*np.diag(np.diag(c));delta,_=robust.robust_posterior(c,known,n,noise*4,'student',3.)
    result['robust_category']=np.clip(base[n:]+delta,1,9)[mask]
    for components in [2,4]:
        model=distribution.fit_distribution(train,components)
        for temperature in [1.,4.]:
            probabilities,_=distribution.predictive_distribution(model,valid,temperature)
            candidate=distribution.distribution_median(probabilities)[mask]
            for blend in [.25,1.]:
                result[f'distribution_k{components}_t{temperature:g}_b{blend:g}']=(1-blend)*result['hierarchical_style']+blend*candidate
    return result


def development():
    assert hashes()==LOADED_HASHES;OUT.mkdir(parents=True,exist_ok=True)
    frame,protocol=load_data()
    config={'source_hashes':hashes(),'development_ids':len(protocol['development_ids']),'development_trials':len(frame),
        'scope':'Cohort 4 only; all complete recorded events matched to original official day-1 keys. Extra CSV rows outside the recorded event manifest are excluded.',
        'comparison':'Ten chronological official ratings; identical later video-disjoint queries for all controls and candidates; strict participant-ID/video training exclusion',
        'future_physiology_comparison':'Preserve this complete-trial benchmark. Missing or ineligible signal epochs receive a rating-prior fallback; do not drop their labels to improve scores.',
        'models':'Seven fixed population/personal-median/context/offset/affine/Gaussian controls, hierarchical and robust category controls, eight fixed bounded-distribution blends',
        'fit_scope':'All fitted priors and mixtures use cohort-4 training rows only; no cohort-1/2 participant profiles or recordings are pooled',
        'identity_limit':protocol['identity_limit'],'reserved_test_ids':protocol['reserved_test_ids'],'fresh_test_opened':False,
        'fresh_gate':{'minimum_absolute_gain':.01,'minimum_fraction_improved_ids':.6,'require_descriptive_ci_above_zero':True}}
    (OUT/'study_plan.json').write_text(json.dumps(config,indent=2))
    frame.to_csv(OUT/'development_trials.csv',index=False);rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[distribution.previous.hierarchy.style.query_mask(valid,10)]
        assert train.cohort.eq(4).all() and set(query.video).isdisjoint(valid.video.iloc[:10])
        for name,pred in predict(train,valid).items():
            rows.append({'participant_id':pid,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
            for (_,trial),value in zip(query.iterrows(),pred):records.append({'participant_id':pid,'setting':'ten_ratings','model':name,
                'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('Cohort-4 context development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    scores.groupby('model').mae.mean().sort_values().to_csv(OUT/'development_summary.csv')
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(scores.groupby('model').mae.mean().sort_values().to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
