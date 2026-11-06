"""Replay neural development predictions and audit target access on real held IDs."""
import argparse
import importlib.metadata
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import neural_readout_study as study
from improve_models import strict_training
from participant_study import chronological
from report_continued_studies import comparisons


def audit(pool):
    out=study.ROOT/'out/neural_readout'/pool
    config=json.loads((out/'development_config.json').read_text());assert config['source_hashes']==study.hashes()
    for name,version in config['environment'].items():assert importlib.metadata.version(name)==version
    frame,arrays,info=study.load_data(pool)
    assert all(config[key]==value for key,value in info.items())
    trial=pd.read_csv(out/'development_trials.csv');keys=['participant_id','day','start_marker']
    matched=frame.merge(trial,on=keys,validate='one_to_one',suffixes=('_raw','_saved'))
    assert len(matched)==len(frame)==len(trial)
    for name in ['start_s','end_s','rating_arousal','neural_index','regional_index']:
        np.testing.assert_allclose(matched[name+'_raw'],matched[name+'_saved'],atol=1e-10)
    assert matched.video_raw.eq(matched.video_saved).all()
    scores=pd.read_csv(out/'development_cv.csv');saved=pd.read_csv(out/'development_predictions.csv');records=[];blind_ids=[]
    people=sorted(frame.participant_id.unique())
    for pid in people:
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        mask=study.style.query_mask(valid,10);query=valid.iloc[10:].loc[mask]
        assert set(query.video).isdisjoint(valid.video.iloc[:10])
        result,_=study.predict(train,valid,arrays)
        if pid in [people[0],people[len(people)//2],people[-1]]:
            blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan;blind.aux_valence=np.nan
            alternate,_=study.predict(train,blind,arrays)
            for setting in result:
                for name in result[setting]:np.testing.assert_array_equal(result[setting][name],alternate[setting][name])
            blind.rating_arousal=np.nan;deltas,_=study.adjustments(train,blind,arrays)
            base=study.median_prior(train,blind,'intended_emotion')
            for name,delta in deltas.items():np.testing.assert_array_equal(result['zero'][name+'_b1'],np.clip(base+delta,1,9))
            blind_ids.append(pid)
        for setting,models in result.items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                row=scores.loc[scores.participant_id.eq(pid)&scores.setting.eq(setting)&scores.model.eq(name)].iloc[0]
                assert row.train_rows==len(train) and row.query_rows==len(table)
                for (_,entry),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':entry.start_marker,'target':entry.rating_arousal,'prediction':value})
        print('Neural replay',pool,pid,flush=True)
    replay=pd.DataFrame(records);keys=['participant_id','setting','model','start_marker']
    assert not saved.duplicated(keys).any()
    m=replay.merge(saved,on=keys,validate='one_to_one',suffixes=('_replay','_saved'));assert len(m)==len(saved)==len(replay)
    np.testing.assert_array_equal(m.target_replay,m.target_saved)
    np.testing.assert_allclose(m.prediction_replay,m.prediction_saved,atol=1e-10,rtol=1e-12)
    assert np.isfinite(replay.prediction).all() and replay.prediction.between(1,9).all()
    replay['error']=abs(replay.target-replay.prediction)
    check=replay.groupby(['participant_id','setting','model']).error.agg(['mean','count']).reset_index().merge(scores,on=['participant_id','setting','model'],validate='one_to_one')
    assert len(check)==len(scores);np.testing.assert_allclose(check['mean'],check.mae,atol=1e-10)
    np.testing.assert_array_equal(check['count'],check.query_rows)
    paired=comparisons(scores,'setting',lambda c:c in ['intended_median','category_noise1','category_noise4','hierarchical_style'])
    paired.to_csv(out/'paired_comparisons.csv',index=False);replay.to_csv(out/'replayed_predictions.csv',index=False)
    plan=json.loads((out/'selection_plan.json').read_text());gate=plan['fresh_gate']
    candidates=paired.loc[paired.setting.eq(plan['setting'])&paired.model.str.startswith(('pooled_','regional_','fusion_'))]
    selected=candidates.sort_values('model_mae').iloc[0]
    selection={'model':selected.model,'reference':selected.baseline,'candidate_mae':selected.model_mae,
        'reference_mae':selected.baseline_mae,'gain':selected.gain,'relative_gain':selected.relative_gain,
        'ci_low':selected.ci_low,'ci_high':selected.ci_high,'improved_ids':int(selected.improved_ids),'ids':int(selected.ids)}
    selection['fresh_gate_passed']=bool(selected.gain>=gate['minimum_absolute_mae_reduction'] and
        selected.improved_ids/selected.ids>=gate['minimum_fraction_improved_ids'] and
        selected.ci_low>gate['descriptive_paired_95_percent_interval_low_must_exceed'])
    selection['large_gain_target_reached_on_development']=bool(selected.relative_gain>=plan['large_gain_target_relative_mae_reduction'])
    selection['fresh_test_opened']=False
    (out/'development_selection.json').write_text(json.dumps(selection,indent=2))
    assert config['source_hashes']==study.hashes()
    result={'passed':True,'development_ids':len(people),'development_trials':len(frame),'scores_replayed':len(scores),
        'predictions_replayed':len(replay),'real_query_target_blinding_ids':blind_ids,'source_hashes_unchanged':True,
        'selection':selection,'fresh_test_opened':False,'scope':'Development only; descriptive selected paired intervals, no confirmatory gain claim'}
    (out/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    print(paired.sort_values(['setting','model_mae']).groupby('setting').head(6).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pool',choices=['original40','expanded68'],default='expanded68');args=parser.parse_args()
    with threadpool_limits(limits=1):audit(args.pool)
