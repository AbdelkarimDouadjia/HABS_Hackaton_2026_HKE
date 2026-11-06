"""Replay the 68-ID development expansion and its fixed-40 training-size contrast."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import expanded_context_study as study
from improve_models import strict_training
from participant_study import chronological


def audit():
    config=json.loads((study.OUT/'development_config.json').read_text());assert config['source_hashes']==study.hashes()
    frame,plan=study.load_data();old=set(plan['existing_development_ids'])
    saved=pd.read_csv(study.OUT/'development_predictions.csv');scores=pd.read_csv(study.OUT/'development_cv.csv')
    keys=['participant_id','pool','model','start_marker'];assert not saved.duplicated(keys).any()
    records=[]
    for pid in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);query=valid.iloc[10:].loc[study.models.previous.style.query_mask(valid,10)]
        assert set(query.video).isdisjoint(valid.video.iloc[:10])
        pools={'expanded68':frame}
        if pid in old:pools['original40']=frame.loc[frame.participant_id.isin(old)]
        for name,pool in pools.items():
            train=strict_training(pool,valid)
            for model,pred in study.models.predict(train,valid).items():
                row=scores.loc[scores.participant_id.eq(pid)&scores.pool.eq(name)&scores.model.eq(model)].iloc[0]
                assert row.train_rows==len(train) and row.train_ids==train.participant_id.nunique() and row.query_rows==len(query)
                for (_,trial),value in zip(query.iterrows(),pred):
                    records.append({'participant_id':pid,'pool':name,'model':model,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Expanded-context replay',pid,flush=True)
    replay=pd.DataFrame(records);match=replay.merge(saved,on=keys,validate='one_to_one',suffixes=('_replay','_saved'))
    assert len(match)==len(saved)==len(replay)
    np.testing.assert_allclose(match.target_replay,match.target_saved,atol=1e-10)
    np.testing.assert_allclose(match.prediction_replay,match.prediction_saved,atol=1e-10)
    replay['error']=abs(replay.target-replay.prediction)
    checks=replay.groupby(['participant_id','pool','model']).error.mean().reset_index().merge(scores,on=['participant_id','pool','model'],validate='one_to_one')
    assert len(checks)==len(scores);np.testing.assert_allclose(checks.error,checks.mae,atol=1e-10)
    original=pd.read_csv(study.ROOT/'out/robust_style/development_cv.csv')
    reference=scores.loc[scores.pool.eq('original40')].merge(original,on=['participant_id','model'],validate='one_to_one',suffixes=('_expanded_study','_original_study'))
    assert len(reference)==len(original);np.testing.assert_allclose(reference.mae_expanded_study,reference.mae_original_study,atol=1e-10)
    matched=pd.read_csv(study.OUT/'matched_training_size.csv')
    for _,row in matched.iterrows():
        w=scores.loc[scores.existing_id&scores.model.eq(row.model)].pivot(index='participant_id',columns='pool',values='mae')
        d=(w.original40-w.expanded68).to_numpy();boot=np.random.default_rng(20261112).integers(0,len(d),size=(10000,len(d)))
        lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
        np.testing.assert_allclose([row.original40_mae,row.expanded68_mae,row.gain,row.ci_low,row.ci_high],
                                  [w.original40.mean(),w.expanded68.mean(),d.mean(),lo,hi],atol=1e-10)
        assert row.improved_ids==(d>1e-12).sum() and row.ids==40
    for pid in plan['reserved_test_ids']:
        assert not (study.ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf').exists()
    assert not (study.ROOT/'out/context_personalization/study_plan.json').exists()
    replay.to_csv(study.OUT/'replayed_predictions.csv',index=False)
    result={'passed':True,'development_ids':68,'development_trials':len(frame),'matched_evaluation_ids':40,
        'scores_replayed':len(scores),'predictions_replayed':len(replay),'matched_contrasts_verified':len(matched),
        'original40_scores_match_previous_study':True,'reserved_test_ids':32,'fresh_test_opened':False,
        'source_hashes_unchanged':config['source_hashes']==study.hashes(),
        'scope':'Development only. Fixed-40 matched rows establish the training-size contrast; all-68 summary has a different case mix.'}
    assert result['source_hashes_unchanged'];(study.OUT/'verification.json').write_text(json.dumps(result,indent=2))
    chosen=['style_s0.5_noise1_b1','student_3_s0.5_noise1','affine_ridge'];table=matched.set_index('model').loc[chosen]
    fig,ax=plt.subplots(figsize=(8,4.5));positions=np.arange(len(chosen))
    ax.barh(positions-.16,table.original40_mae,height=.3,label='40-ID training pool',color='#73818f')
    ax.barh(positions+.16,table.expanded68_mae,height=.3,label='68-ID training pool',color='#167c80')
    ax.set_yticks(positions,[x.replace('_',' ') for x in chosen]);ax.invert_yaxis();ax.legend(loc='lower right')
    ax.set_xlabel('Participant-macro MAE, identical 40 evaluation IDs/query trials')
    ax.set_title('Development only: effect of additional training IDs')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(study.OUT/'matched_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2));print(matched.sort_values('expanded68_mae').head(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):audit()
