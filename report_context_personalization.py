"""Independent development replay for the complete-trial context-only benchmark."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import context_personalization as study
from improve_models import strict_training
from participant_study import chronological


def audit():
    config=json.loads((study.OUT/'development_config.json').read_text());assert config['source_hashes']==study.hashes()
    protocol=json.loads((study.ROOT/'eegfm_protocol.json').read_text());frame=study.load_trials(protocol['development_ids'])
    saved=pd.read_csv(study.OUT/'development_trials.csv');keys=['participant_id','day','start_marker']
    a=frame.sort_values(keys).reset_index(drop=True);b=saved.sort_values(keys).reset_index(drop=True)
    assert a[keys+['video','intended_emotion']].equals(b[keys+['video','intended_emotion']])
    np.testing.assert_allclose(a[['start_s','rating_arousal']],b[['start_s','rating_arousal']],atol=1e-10)
    choice,replayed=study.select(frame);scores=pd.read_csv(study.OUT/'development_cv.csv')
    assert choice==config['choice']
    a=replayed.sort_values(['participant_id','model']).reset_index(drop=True)
    b=scores.sort_values(['participant_id','model']).reset_index(drop=True)
    assert a[['participant_id','model']].equals(b[['participant_id','model']])
    np.testing.assert_allclose(a.mae,b.mae,atol=1e-10)
    np.testing.assert_array_equal(a[['train_rows','query_rows']],b[['train_rows','query_rows']])
    records=[]
    for pid in protocol['development_ids']:
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[study.N:].loc[study.style.query_mask(valid,study.N)]
        assert set(train.video).isdisjoint(valid.video) and set(query.video).isdisjoint(valid.video.iloc[:study.N])
        prediction=study.predictions(train,valid);blinded=valid.copy();blinded.loc[study.N:,'rating_arousal']=np.nan
        blind_prediction=study.predictions(train,blinded)
        for name,pred in prediction.items():
            np.testing.assert_allclose(pred,blind_prediction[name],atol=1e-10)
            if name not in [choice['selected'],choice['baseline'],'zero_intended','offset_0.5']:continue
            for (_,trial),value in zip(query.iterrows(),pred):
                records.append({'participant_id':pid,'start_marker':trial.start_marker,'model':name,
                                'target':trial.rating_arousal,'prediction':value})
    pd.DataFrame(records).to_csv(study.OUT/'replayed_predictions.csv',index=False)
    summary=study.paired(scores,choice['selected'],choice['baseline'])
    for key,value in summary.items():
        if isinstance(value,(int,float)):np.testing.assert_allclose(value,config['paired'][key],atol=1e-10)
        else:assert value==config['paired'][key]
    assert not config['gate_passed'] and not (study.OUT/'study_plan.json').exists()
    assert not (study.OUT/'fresh_scores.csv').exists()
    result={'passed':True,'development_ids':40,'development_trials':len(frame),'scores_replayed':len(scores),
            'predictions_replayed':len(records),'query_targets_blinded':True,'fresh_test_opened':False,
            'source_hashes_unchanged':config['source_hashes']==study.hashes(),
            'coverage':'Complete metadata-timed video trials, including initial trial; no physiological-baseline gate',
            'paired':summary,'interpretation':'Development-selected gain; only 22/40 improve, so prespecified 60% consistency gate fails'}
    (study.OUT/'verification.json').write_text(json.dumps(result,indent=2))
    wide=scores.pivot(index='participant_id',columns='model',values='mae')
    fig,ax=plt.subplots(figsize=(5.6,5.2));ax.scatter(wide[choice['baseline']],wide[choice['selected']],color='#167c80')
    ax.plot([0,3],[0,3],color='#69747e',linestyle='--',linewidth=1)
    ax.set(xlabel='Affine calibration baseline MAE',ylabel='Category response-style MAE',xlim=(0,3),ylim=(0,3),
           title='Development only: 40 observed IDs, ten calibration ratings')
    ax.text(.05,.95,f"Macro MAE {summary['baseline_mae']:.3f} → {summary['method_mae']:.3f}\n{summary['improved_ids']}/40 IDs improve; fresh-data gate fails",transform=ax.transAxes,va='top')
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(study.OUT/'development_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):audit()
