"""Nested fresh-ID test of rating-style calibration, requiring no physiological inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import rating_style_study as style
from improve_models import strict_training
from marker_context import intended_context
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/context_personalization'
N=10
BASELINES=['zero_intended','offset_0.5','offset_1','affine_ridge']


def hashes():
    return {**style.hashes(),'context_personalization.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def timing_rows(metadata):
    segment=metadata['dataset_export']['segments']['emotion-video']
    origin=segment['metadata_time_origin_s'];duration=segment['duration_s'];rows=[]
    for event in metadata['events']:
        if event['trial_type']!='emotion_video':continue
        onset=event['onset_s']-origin;length=event['duration_s']
        if onset>=-1e-6 and length>=9.9 and onset+length<=duration+.001:
            rows.append({'start_marker':event['marker_id'],'start_s':max(onset,0.)})
    table=pd.DataFrame(rows,columns=['start_marker','start_s'])
    assert not table.start_marker.duplicated().any(),'Ambiguous marker timing'
    return table


def load_trials(ids):
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1)&labels.participant_id.isin(ids),
                      ['participant_id','day','cohort','start_marker','video','rating_arousal']].copy()
    labels.rating_arousal=pd.to_numeric(labels.rating_arousal,errors='coerce')
    labels=labels.loc[labels.rating_arousal.between(1,9)]
    assert labels.cohort.eq(2).all()
    tables=[]
    for pid in sorted(ids):
        path=ROOT/'data/cohort_metadata/PREPROCESSED'/pid/f'{pid}_day-1_metadata.json'
        timing=timing_rows(json.loads(path.read_text()))
        table=labels.loc[labels.participant_id.eq(pid)].merge(timing,on='start_marker',validate='one_to_one')
        assert len(table)>N+1,f'Too few rated video trials: {pid}'
        tables.append(table)
    frame=pd.concat(tables,ignore_index=True);frame['intended_emotion']=intended_context(frame)
    assert frame.intended_emotion.ne('missing_context').all()
    return frame


def prepared(train,valid):
    levels,cov,noise=style.style_prior(train)
    return style.category_covariance(levels,cov,valid),noise,{}


def predictions(train,valid):
    # No embeddings, demographics or query outcomes enter this context-only predictor.
    return style.predict_styles(train,valid,None,N,prepared(train,valid))


def select(pool):
    rows=[]
    for pid in sorted(pool.participant_id.unique()):
        valid=chronological(pool.loc[pool.participant_id.eq(pid)])
        query=valid.iloc[N:].loc[style.query_mask(valid,N)]
        if not len(query):continue
        train=strict_training(pool,valid)
        for name,pred in predictions(train,valid).items():
            if name=='offset_0':continue
            rows.append({'participant_id':pid,'model':name,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
    scores=pd.DataFrame(rows);mean=scores.groupby('model').mae.mean()
    choice={'selected':mean[[c for c in mean.index if c.startswith('style_s')]].idxmin(),
            'baseline':mean[BASELINES].idxmin()}
    return choice,scores


def paired(scores,method,baseline):
    wide=scores.pivot(index='participant_id',columns='model',values='mae');d=(wide[baseline]-wide[method]).to_numpy()
    boot=np.random.default_rng(20261112).integers(0,len(d),size=(10000,len(d)))
    lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
    return {'baseline':baseline,'method':method,'baseline_mae':float(wide[baseline].mean()),
            'method_mae':float(wide[method].mean()),'gain':float(d.mean()),'relative_gain':float(d.mean()/wide[baseline].mean()),
            'ci_low':float(lo),'ci_high':float(hi),'improved_ids':int((d>0).sum()),'ids':len(d)}


def development():
    protocol=json.loads((ROOT/'eegfm_protocol.json').read_text());frame=load_trials(protocol['development_ids'])
    choice,scores=select(frame);assert hashes()==LOADED_HASHES
    frame.to_csv(OUT/'development_trials.csv',index=False);scores.to_csv(OUT/'development_cv.csv',index=False)
    report=paired(scores,choice['selected'],choice['baseline'])
    gate=report['gain']>=.01 and report['improved_ids']/report['ids']>=.6
    config={'source_hashes':hashes(),'choice':choice,'gate_passed':gate,'development_trials':len(frame),
            'paired':report,'scope':'Development-selected; metadata-timed context-only benchmark, all complete officially rated video trials including first trial'}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2));print(json.dumps(config,indent=2))


def freeze():
    path=OUT/'study_plan.json'
    if path.exists():
        plan=json.loads(path.read_text());assert plan['source_hashes']==hashes();return plan
    dev=json.loads((OUT/'development_config.json').read_text());assert dev['source_hashes']==hashes() and dev['gate_passed']
    assert not (OUT/'fresh_predictions.csv').exists()
    protocol=json.loads((ROOT/'eegfm_protocol.json').read_text())
    assert set(protocol['fresh_ids']).isdisjoint(protocol['development_ids'])
    plan={'source_hashes':hashes(),'development_ids':protocol['development_ids'],'fresh_ids':protocol['fresh_ids'],
        'repository':protocol['repository'],'revision':protocol['revision'],'calibration_n':N,
        'primary':'Nested-selected category-response-style model versus nested-selected strongest context calibration baseline; paired participant-macro MAE on later video-disjoint queries',
        'secondary':'Zero-rating intended-category prior and fixed half median-residual adjustment on identical queries',
        'selection':'Remove each outer test ID and all its video identities from development before the complete inner leave-ID/video-out selection, training category statistics, covariance estimation and refit',
        'candidates':'12 style covariance/noise/blend settings; four baseline controls, defined in frozen source',
        'coverage':'All official day-1 arousal ratings with complete metadata-timed video event within segment; no two-second physiological-baseline requirement. First ten rated trials in onset order; repeated calibration videos excluded from queries.',
        'important_scope_change':'This context-only benchmark includes additional complete video trials not eligible under the earlier BDF adjacent-marker/physiology window rules. Its errors must not be directly mixed with earlier feature benchmarks.',
        'fresh_access':'Fresh event metadata already downloaded for a schema audit. No fresh signals or outcomes have been used to develop/select the method. This test consumes these IDs for future method selection.',
        'identity_limit':protocol['identity_limit'],'bootstrap_seed':20261112,
        'labels_sha256':hashlib.sha256((ROOT/'sample/labels_train.csv').read_bytes()).hexdigest(),
        'markers_sha256':hashlib.sha256((ROOT/'sample/markers.csv').read_bytes()).hexdigest()}
    path.write_text(json.dumps(plan,indent=2));folder=OUT/'frozen_source';folder.mkdir(exist_ok=True)
    for name in plan['source_hashes']:(folder/name).write_bytes((ROOT/name).read_bytes())
    print('Froze context-only fresh test before loading its outcomes',flush=True);return plan


def fresh():
    plan=freeze();assert hashes()==LOADED_HASHES==plan['source_hashes']
    assert not (OUT/'fresh_predictions.csv').exists(),'Fresh test already scored; use audit instead'
    dev=load_trials(plan['development_ids']);test=load_trials(plan['fresh_ids']);rows=[];records=[];selections=[]
    for pid in sorted(test.participant_id.unique()):
        valid=chronological(test.loc[test.participant_id.eq(pid)]);pool=strict_training(dev,valid)
        choice,inner=select(pool);inner['outer_id']=pid;selections.append(inner)
        pred=predictions(pool,valid);query=valid.iloc[N:].loc[style.query_mask(valid,N)]
        assert set(query.video).isdisjoint(valid.video.iloc[:N])
        for name,key in [('selected',choice['selected']),('baseline',choice['baseline']),
                         ('zero_intended','zero_intended'),('fixed_offset','offset_0.5')]:
            values=pred[key];y=query.rating_arousal.to_numpy()
            rows.append({'participant_id':pid,'model':name,'candidate':key,'mae':float(np.mean(abs(y-values))),
                         'train_rows':len(pool),'query_rows':len(query)})
            for (_,trial),p in zip(query.iterrows(),values):
                records.append({'participant_id':pid,'model':name,'candidate':key,'start_marker':trial.start_marker,
                                'target':trial.rating_arousal,'prediction':p})
        print('Frozen context-only test',pid,flush=True)
    assert hashes()==plan['source_hashes']
    test.to_csv(OUT/'fresh_trials.csv',index=False);pd.concat(selections).to_csv(OUT/'inner_selection.csv',index=False)
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'fresh_scores.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'fresh_predictions.csv',index=False)
    report=paired(scores,'selected','baseline');report['scope']='Fresh cohort-2 release-ID test; personal calibration required; no physiological added-value claim'
    (OUT/'fresh_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def audit():
    plan=json.loads((OUT/'study_plan.json').read_text());assert hashes()==plan['source_hashes']
    for name,key in [('labels_train.csv','labels_sha256'),('markers.csv','markers_sha256')]:
        assert hashlib.sha256((ROOT/'sample'/name).read_bytes()).hexdigest()==plan[key]
    dev=load_trials(plan['development_ids']);test=load_trials(plan['fresh_ids'])
    saved=pd.read_csv(OUT/'fresh_predictions.csv');scores=pd.read_csv(OUT/'fresh_scores.csv');inner=pd.read_csv(OUT/'inner_selection.csv')
    assert not saved.duplicated(['participant_id','model','start_marker']).any()
    for pid in plan['fresh_ids']:
        valid=chronological(test.loc[test.participant_id.eq(pid)]);pool=strict_training(dev,valid)
        choices,replayed_inner=select(pool)
        actual=inner.loc[inner.outer_id.eq(pid)].sort_values(['participant_id','model']).reset_index(drop=True)
        expected=replayed_inner.sort_values(['participant_id','model']).reset_index(drop=True)
        assert actual[['participant_id','model']].equals(expected[['participant_id','model']])
        np.testing.assert_allclose(actual.mae,expected.mae,atol=1e-10)
        prediction=predictions(pool,valid);query=valid.iloc[N:].loc[style.query_mask(valid,N)]
        assert set(pool.video).isdisjoint(valid.video) and set(query.video).isdisjoint(valid.video.iloc[:N])
        blinded=valid.copy();blinded.loc[N:,'rating_arousal']=np.nan
        blind_prediction=predictions(pool,blinded)
        for name,key in [('selected',choices['selected']),('baseline',choices['baseline']),
                         ('zero_intended','zero_intended'),('fixed_offset','offset_0.5')]:
            part=saved.loc[saved.participant_id.eq(pid)&saved.model.eq(name)].set_index('start_marker').loc[query.start_marker]
            assert part.candidate.eq(key).all()
            np.testing.assert_allclose(part.target,query.rating_arousal,atol=1e-10)
            np.testing.assert_allclose(part.prediction,prediction[key],atol=1e-10)
            np.testing.assert_allclose(prediction[key],blind_prediction[key],atol=1e-10)
            row=scores.loc[scores.participant_id.eq(pid)&scores.model.eq(name)].iloc[0]
            np.testing.assert_allclose(row.mae,np.mean(abs(part.target-part.prediction)),atol=1e-10)
            assert row.query_rows==len(query) and row.train_rows==len(pool)
        print('Fresh context replay',pid,flush=True)
    summary=paired(scores,'selected','baseline');saved_summary=json.loads((OUT/'fresh_summary.json').read_text())
    for key,value in summary.items():
        if isinstance(value,(int,float)):np.testing.assert_allclose(value,saved_summary[key],atol=1e-10)
        else:assert value==saved_summary[key]
    verified={'passed':True,'fresh_ids':len(plan['fresh_ids']),'fresh_trials':len(test),
        'query_trials':int(scores.loc[scores.model.eq('selected'),'query_rows'].sum()),'predictions_replayed':len(saved),
        'inner_scores_replayed':len(inner),'source_hashes_unchanged':hashes()==plan['source_hashes'],
        'query_targets_blinded':True,'coverage':'Context-only metadata-timed complete trials; separate from physiological-window benchmark',
        'scope':'Distinct release IDs within cohort 2; global human identity overlap remains unresolved'}
    (OUT/'verification.json').write_text(json.dumps(verified,indent=2));print(json.dumps(verified,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['development','test','audit'],required=True);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):{'development':development,'test':fresh,'audit':audit}[args.stage]()
