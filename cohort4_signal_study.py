"""Cohort-4 multimodal readouts on the frozen complete-trial query benchmark."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import clean_signals
import cohort4_signal_data as data
from fast_alignment import normalize

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/signals_fixed10'
GROUPS={'eeg':clean_signals.E_COLS+['clean_eeg_quality'],
        'eda':clean_signals.G_COLS+['clean_gsr_quality'],
        'cardio_pupil':data.body.context.previous.GROUPS['new'],'fusion':data.FEATURES,
        'metadata':data.TIMING+data.QUALITY+['pupil_missing_fraction','pupil_dropout_proxy']}
QUALITY=set(data.QUALITY+['pupil_missing_fraction','pupil_dropout_proxy'])


def hashes():
    return {**data.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['cohort4_signal_study.py','fast_alignment.py']}}


LOADED_HASHES=hashes()


def adjustments(train,valid):
    base=data.context.median_prior(train,train,'intended_emotion');r=train.rating_arousal.to_numpy()-base
    target=r-pd.Series(r,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    result={};availability={}
    for group,columns in GROUPS.items():
        x=train[columns].to_numpy(dtype=float);z=valid[columns].to_numpy(dtype=float)
        if group=='metadata':a=np.ones(len(train),dtype=bool);b=np.ones(len(valid),dtype=bool)
        else:
            signal=[c for c in columns if c not in QUALITY]
            a=np.isfinite(train[signal].to_numpy()).any(axis=1);b=np.isfinite(valid[signal].to_numpy()).any(axis=1)
            x=normalize(x,train.participant_id.to_numpy());z=normalize(z,valid.participant_id.to_numpy())
        for kind in ['ridge','hgb']:
            name=group+'_'+kind;availability[name]=b
            if a.sum()<30 or train.loc[a,'participant_id'].nunique()<3:
                result[name]=np.zeros(len(valid));continue
            weights=1/train.loc[a,'participant_id'].map(train.loc[a,'participant_id'].value_counts()).to_numpy();weights/=weights.mean()
            estimator=Ridge(alpha=100,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
                loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
                l2_regularization=10,early_stopping=False,random_state=20261109)
            model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True,add_indicator=True),StandardScaler(),estimator)
            key='ridge' if kind=='ridge' else 'histgradientboostingregressor'
            model.fit(x[a],target[a],**{key+'__sample_weight':weights})
            p=model.predict(z);p[~b]=0.;result[name]=p
    return result,availability


def predict(train,valid):
    n=10;context=data.context;hierarchy=context.distribution.previous.hierarchy;style=hierarchy.style
    base=context.median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy()
    mask=style.query_mask(valid,n);cal=context.predict(train,valid)
    zero={'intended_median':base,'population_median':np.full(len(valid),float(train.rating_arousal.median()))}
    prior=hierarchy.fit_prior(train,'latent_0.5');deltas,available=adjustments(train,valid)
    for name,delta in deltas.items():
        present=available[name][n:][mask]
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            half=np.clip(p[n:]+.5*np.median(known-p[:n]),1,9)[mask]
            hierarchical=np.clip(p[n:]+hierarchy.conditional_adjustment(prior,valid,known-p[:n],True),1,9)[mask]
            if not name.startswith('metadata_'):
                half[~present]=cal['offset_0.5'][~present]
                hierarchical[~present]=cal['hierarchical_style'][~present]
            cal[key+'_half_offset']=half;cal[key+'_hierarchical']=hierarchical
    return {'zero':zero,'ten_ratings':cal}


def development():
    assert hashes()==LOADED_HASHES;data.wait_for_caches();frame,verified=data.load_data()
    OUT.mkdir(parents=True,exist_ok=True);frame.to_csv(OUT/'development_features.csv',index=False)
    config={'source_hashes':hashes(),'development_ids':32,'development_trials':len(frame),'feature_verification':verified,
        'scope':'Cohort-4-only fitting/tuning, identical 1427 primary rows and first-ten calibration labels as the complete-trial context benchmark',
        'sets':GROUPS,'preprocessing':'Within-ID offline label-free median/IQR alignment for signal groups; train-only imputation/scaling; unavailable training signal rows do not fit signal estimators',
        'models':'Fixed Ridge alpha100 and participant-balanced absolute-error HGB 150 iterations /7 leaves, blends .25/1, half-offset and hierarchical calibration',
        'fallback':'Every unavailable query signal row exactly returns its corresponding context-only calibration control; no target rows are removed',
        'metadata_control':'Measured BDF video duration, stimulus order, within-emotion-block position and sensor availability; no query responses, descriptors, identity/video indicators or response times',
        'input_boundary':'Fixed-ten-second cached features only where measured BDF offset leaves 50 ms guard; other primary rows retain prior fallback',
        'fresh_test_opened':False,'fresh_gate':{'minimum_absolute_gain':.01,'minimum_fraction_improved_ids':.6,'require_descriptive_ci_above_zero':True},
        'large_gain_target_relative':.2}
    (OUT/'study_plan.json').write_text(json.dumps(config,indent=2));rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=data.context.chronological(frame.loc[frame.participant_id.eq(pid)]);train=data.context.strict_training(frame,valid)
        query=valid.iloc[10:].loc[data.context.distribution.previous.hierarchy.style.query_mask(valid,10)]
        assert train.cohort.eq(4).all()
        for setting,models in predict(train,valid).items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(table.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('Cohort-4 multimodal development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
