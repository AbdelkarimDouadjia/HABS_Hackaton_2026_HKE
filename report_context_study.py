"""Audit pretask-only context comparisons and separate overall from physiological gains."""
import json
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from context_study import ROOT,OUT,CANDIDATES,hashes,predict,protocol
from improve_models import strict_training
from participant_study import chronological


def audit():
    config=json.loads((OUT/'development_config.json').read_text());assert config['source_hashes']==hashes()
    frame=pd.read_csv(OUT/'development_features.csv',float_precision='round_trip')
    scores=pd.read_csv(OUT/'development_cv.csv');rows=[]
    assert len(frame)==1914 and frame.participant_id.nunique()==40 and frame.cohort.eq(2).all()
    assert set(frame.participant_id)==set(protocol()['development_ids'])
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.cohort.eq(2)&labels.day.eq(1),['participant_id','start_marker','rating_arousal','video']]
    joined=frame.merge(labels,on=['participant_id','start_marker'],validate='one_to_one',suffixes=('','_official'))
    assert len(joined)==len(frame) and joined.video.eq(joined.video_official).all()
    np.testing.assert_allclose(joined.rating_arousal,joined.rating_arousal_official)
    assert len(scores)==40*2*len(CANDIDATES) and not scores.duplicated(['participant_id','setting','model']).any()
    for person in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid);cache={}
        assert set(train.video).isdisjoint(valid.video)
        mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy();query=valid.iloc[10:].loc[mask]
        assert set(query.video).isdisjoint(valid.video.iloc[:10])
        y=valid.rating_arousal.to_numpy()
        for name in CANDIDATES:
            pred=predict(name,train,valid,cache)
            cal=np.clip(pred[10:]+.5*np.median(y[:10]-pred[:10]),1,9)[mask]
            for setting,table,values in [('zero',valid,pred),('ten_ratings',query,cal),('zero_query',query,pred[10:][mask])]:
                assert np.isfinite(values).all() and ((values>=1)&(values<=9)).all()
                if setting!='zero_query':
                    saved=scores.loc[scores.participant_id.eq(person)&scores.setting.eq(setting)&scores.model.eq(name)].iloc[0]
                    assert saved.train_rows==len(train) and saved.test_rows==len(table)
                    np.testing.assert_allclose(np.mean(abs(table.rating_arousal.to_numpy()-values)),saved.mae,atol=1e-10)
                for (_,trial),value in zip(table.iterrows(),values):
                    rows.append({'participant_id':person,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                 'target':trial.rating_arousal,'prediction':value})
        print('Context prediction replay',person,flush=True)
    pred=pd.DataFrame(rows);pred['absolute_error']=abs(pred.target-pred.prediction)
    pred.to_csv(OUT/'development_predictions.csv',index=False)
    folds=pred.groupby(['setting','participant_id','model'],as_index=False).absolute_error.mean().rename(columns={'absolute_error':'mae'})
    folds.to_csv(OUT/'development_folds.csv',index=False)
    paired=[]
    for setting,g in folds.groupby('setting'):
        wide=g.pivot(index='participant_id',columns='model',values='mae')
        boot=np.random.default_rng(protocol()['seed']).integers(0,len(wide),size=(10000,len(wide)))
        for baseline,method in [('median','default_median'),('default_median','context_new'),
                                ('default_median','context_all'),('default_median','context_quality'),
                                ('default_median','residual_quarter')]:
            d=(wide[baseline]-wide[method]).to_numpy();lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
            paired.append({'setting':setting,'baseline':baseline,'method':method,'baseline_mae':wide[baseline].mean(),
                'method_mae':wide[method].mean(),'gain':d.mean(),'relative_gain':1-wide[method].mean()/wide[baseline].mean(),
                'ci_low':lo,'ci_high':hi,'improved_ids':int((d>0).sum()),'ids':len(wide)})
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    report={'passed':True,'development_ids':40,'development_trials':1914,'fold_scores_replayed':len(scores),
        'predictions_replayed':len(pred),'strict_participant_video_separation':True,'calibration_query_separation':True,
        'source_hashes_unchanged':config['source_hashes']==hashes(),
        'input_timing':'Only predetermined stimulus categories/themes, questionnaire expectation, enrollment demographics and physiological features; no query outcome annotations',
        'fresh_context_ids_in_development':len(set(frame.participant_id)&set(protocol()['fresh_ids'])),
        'scope':'Previously observed cohort-2 development IDs only; no fresh performance claim'}
    assert report['fresh_context_ids_in_development']==0
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(paired.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        audit()
