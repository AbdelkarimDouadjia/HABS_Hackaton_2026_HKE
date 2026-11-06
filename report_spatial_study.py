"""Replay selected spatial models, verify covariance provenance and compare matched baselines."""
import json
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import context_study as context
from improve_models import strict_training
from participant_study import chronological
from spatial_study import ROOT,OUT,hashes,load_data,feature_bank,fit_predict


def audit():
    config=json.loads((OUT/'development_config.json').read_text());assert config['source_hashes']==hashes()
    frame,covs=load_data();scores=pd.read_csv(OUT/'development_cv.csv')
    assert len(frame)==1914 and frame.participant_id.nunique()==40
    assert not scores.duplicated(['participant_id','setting','model']).any()
    selected={setting:g.groupby('model').mae.mean().idxmin() for setting,g in scores.groupby('setting')}
    predictions=[]
    for person in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid)
        bank,base,residual,centered,weights=feature_bank(train,valid,covs)
        assert not np.allclose(bank['aligned_spoc'][0],bank['dynamic_spoc'][0],equal_nan=True)
        p={'default_median':base,'median':context.predict('median',train,valid)}
        names=set(selected.values())|{'aligned_spoc_quarter','dynamic_spoc_quarter','spatial_body_fusion_quarter'}
        for name in names:
            if name in p:continue
            if name=='context_hgb':p[name]=context.predict(name,train,valid);continue
            head=name.removesuffix('_quarter');blend=.25 if name.endswith('_quarter') else 1.
            delta=fit_predict(head,bank[head],residual if head=='raw_spoc' else centered,weights)
            p[name]=np.clip(base+blend*delta,1,9)
        mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy();query=valid.iloc[10:].loc[mask]
        assert set(train.video).isdisjoint(valid.video) and set(query.video).isdisjoint(valid.video.iloc[:10])
        y=valid.rating_arousal.to_numpy()
        for name,pred in p.items():
            for setting,table,values in [('zero',valid,pred),('ten_ratings',query,np.clip(pred[10:]+.5*np.median(y[:10]-pred[:10]),1,9)[mask])]:
                row=scores.loc[scores.participant_id.eq(person)&scores.setting.eq(setting)&scores.model.eq(name)].iloc[0]
                assert row.train_rows==len(train) and row.test_rows==len(table)
                np.testing.assert_allclose(np.mean(abs(table.rating_arousal.to_numpy()-values)),row.mae,atol=1e-10)
                for (_,trial),value in zip(table.iterrows(),values):
                    predictions.append({'participant_id':person,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                        'target':trial.rating_arousal,'prediction':value})
        print('Spatial prediction replay',person,flush=True)
    pd.DataFrame(predictions).to_csv(OUT/'replayed_predictions.csv',index=False)
    paired=[]
    for setting,g in scores.groupby('setting'):
        wide=g.pivot(index='participant_id',columns='model',values='mae')
        boot=np.random.default_rng(20261112).integers(0,len(wide),size=(10000,len(wide)))
        for name in wide:
            if name in ('median','default_median'):continue
            d=(wide.default_median-wide[name]).to_numpy();lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
            paired.append({'setting':setting,'model':name,'context_baseline_mae':wide.default_median.mean(),
                'model_mae':wide[name].mean(),'gain_over_context':d.mean(),'ci_low':lo,'ci_high':hi,'improved_ids':int((d>0).sum())})
    paired=pd.DataFrame(paired);paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    report={'passed':True,'development_ids':40,'development_trials':len(frame),'selected':selected,
        'predictions_replayed':len(predictions),'covariance_shape':list(covs.shape),
        'label_free_alignment':'Each training-ID reference uses only permitted training rows; held-out ID uses its unlabeled feature batch',
        'distinct_dynamic_filter_verified':True,'source_hashes_unchanged':config['source_hashes']==hashes(),
        'scope':'Development only; not fresh confirmation; all eligible labelled trials retained'}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(paired.to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        audit()
