"""Test onset-locked voltage responses beyond strong personal-rating controls."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import erp_features as features
import response_distribution_study as distribution
from fast_alignment import normalize

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/erp/study'


def hashes():
    return {**distribution.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['erp_features.py','erp_study.py','fast_alignment.py']}}


LOADED_HASHES=hashes()


def load_data():
    frame,provenance=distribution.previous.load_data();tables=[]
    for pid in sorted(frame.participant_id.unique()):
        cache=features.OUT/f'{pid}.csv';meta=json.loads(cache.with_suffix('.json').read_text())
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{pid}.npz'
        assert meta=={'source':features.signature(),'raw_size':raw.stat().st_size,'raw_mtime':raw.stat().st_mtime_ns,
                      'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        table=pd.read_csv(cache)
        with np.load(parent,allow_pickle=False) as z:
            np.testing.assert_array_equal(table.start_marker,z['marker'])
            np.testing.assert_allclose(table.start_s,z['start_s'],atol=1e-9)
            np.testing.assert_allclose(table.end_s,z['end_s'],atol=1e-9)
        tables.append(table)
    extra=pd.concat(tables,ignore_index=True).rename(columns={'start_s':'erp_start_s','end_s':'erp_end_s'})
    frame=frame.merge(extra,on=['participant_id','day','start_marker'],validate='one_to_one',how='left')
    assert len(frame)==3244 and frame.erp_start_s.notna().all()
    np.testing.assert_allclose(frame.start_s,frame.erp_start_s,atol=1e-9);np.testing.assert_allclose(frame.end_s,frame.erp_end_s,atol=1e-9)
    return frame,provenance


def adjustments(train,valid):
    base=distribution.previous.median_prior(train,train,'intended_emotion')
    r=train.rating_arousal.to_numpy()-base
    target=r-pd.Series(r,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    result={}
    for aligned in [False,True]:
        x=train[features.COLS].to_numpy();z=valid[features.COLS].to_numpy()
        available=np.isfinite(z).any(axis=1)
        if aligned:x=normalize(x,train.participant_id.to_numpy());z=normalize(z,valid.participant_id.to_numpy())
        for kind in ['ridge','hgb']:
            estimator=Ridge(alpha=100,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
                loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
                l2_regularization=10,early_stopping=False,random_state=20261109)
            model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True,add_indicator=True),StandardScaler(),estimator)
            key='ridge' if kind=='ridge' else 'histgradientboostingregressor'
            model.fit(x,target,**{key+'__sample_weight':weights})
            p=model.predict(z);p[~available]=0.;result[('aligned_' if aligned else 'raw_')+kind]=p
    control=Ridge(alpha=100,fit_intercept=False);control.fit(train[['erp_quality']],target,sample_weight=weights)
    result['quality_ridge']=control.predict(valid[['erp_quality']])
    control=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,
        min_samples_leaf=40,l2_regularization=10,early_stopping=False,random_state=20261109)
    control.fit(train[['erp_quality']],target,sample_weight=weights)
    result['quality_hgb']=control.predict(valid[['erp_quality']])
    return result


def predict(train,valid):
    n=10;previous=distribution.previous;style=previous.hierarchy.style
    base=previous.median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy();mask=style.query_mask(valid,n)
    references,_=distribution.predict(train,valid)
    cal={name:references[name] for name in ['hierarchical_style','personal_EEG_weighting']}
    cal['distribution_reference']=references['distribution_k2_t1_b0.25'];zero={'intended_median':base}
    prior=previous.hierarchy.fit_prior(train,'latent_0.5');levels,cov,noise=style.style_prior(train)
    c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    for name,delta in adjustments(train,valid).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            cal[key+'_gaussian']=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise),1,9)[mask]
            cal[key+'_hierarchical']=np.clip(p[n:]+previous.hierarchy.conditional_adjustment(prior,valid,known-p[:n],True),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal}


def development():
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text());last=-1
    while True:
        ready=sum((features.OUT/f'{pid}.csv').exists() and (features.OUT/f'{pid}.json').exists() for pid in plan['development_ids'])
        if ready==68:break
        if ready!=last:print('Waiting for ERP caches',ready,'/68',flush=True);last=ready
        assert hashes()==LOADED_HASHES;time.sleep(5)
    OUT.mkdir(parents=True,exist_ok=True);frame,provenance=load_data();frame.to_csv(OUT/'development_features.csv',index=False)
    config={'source_hashes':hashes(),'development_ids':68,'development_trials':len(frame),'existing_readout_provenance':provenance,
        'scope':'Development only; same official labels, physiological windows, strict ID/video exclusion and ten chronological calibration labels',
        'features':'49 event-related voltage features: low-pass 30 Hz, average reference over usable channels, -200..0 ms baseline, early/sustained ROI means, 400..1000 ms channel means, global-field-power and posterior/frontal differences',
        'interpretation':'ERP-inspired proxies; picture-viewing evidence motivates the windows but does not validate them for these ten-second videos',
        'input_window_s':[-2,10],'quality':float(frame.erp_quality.mean()),'fresh_test_opened':False,
        'fresh_gate':{'minimum_absolute_gain':.01,'minimum_improved_fraction':.6,'require_descriptive_ci_above_zero':True},
        'large_gain_target_relative':.2}
    (OUT/'study_plan.json').write_text(json.dumps(config,indent=2));rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=distribution.previous.chronological(frame.loc[frame.participant_id.eq(pid)]);train=distribution.previous.strict_training(frame,valid)
        query=valid.iloc[10:].loc[distribution.previous.hierarchy.style.query_mask(valid,10)]
        for setting,models in predict(train,valid).items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(table.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('ERP readouts',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(7).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
