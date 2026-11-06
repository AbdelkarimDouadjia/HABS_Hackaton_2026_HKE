"""Strict development evaluation of respiration and eye motion beyond context/calibration."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import breathing_gaze as signals
import context_study as context
import eegfm_study as fm
import rating_style_study as style
from improve_models import strict_training
from marker_context import intended_context,median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/breathing_gaze'
NEW=signals.RESP_COLS+signals.EYE_COLS
QUALITY=['resp_quality','eye_quality']
GROUPS={'resp':signals.RESP_COLS,'eye':signals.EYE_COLS,'new':NEW+QUALITY,
        'fusion':context.previous.GROUPS['all']+NEW+QUALITY,'quality':QUALITY}


def hashes():
    return {**style.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['breathing_gaze.py','breathing_gaze_study.py']}}


LOADED_HASHES=hashes()


def load_data():
    frame=context.load_development();frame['intended_emotion']=intended_context(frame);tables=[]
    for person in sorted(frame.participant_id.unique()):
        cache=signals.OUT/f'{person}.csv';meta=json.loads(cache.with_suffix('.json').read_text())
        raw=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{person}.npz'
        assert meta=={'source':signals.signature(),'size':raw.stat().st_size,'mtime':raw.stat().st_mtime_ns,
                      'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        tables.append(pd.read_csv(cache))
    feature=pd.concat(tables,ignore_index=True)
    frame=frame.merge(feature,on=['participant_id','start_marker'],validate='one_to_one',suffixes=('','_new'))
    assert len(frame)==1914;np.testing.assert_allclose(frame.start_s,frame.start_s_new)
    np.testing.assert_allclose(frame.end_s,frame.end_s_new)
    return frame


def adjustments(train,valid):
    residual=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    target=residual-pd.Series(residual,index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    result={}
    for group,columns in GROUPS.items():
        raw=train[columns].to_numpy(dtype=float);test=valid[columns].to_numpy(dtype=float)
        for mode in ['raw','aligned']:
            a,b=(raw,test) if mode=='raw' else (fm.normalize(raw,train.participant_id.to_numpy()),fm.normalize(test,valid.participant_id.to_numpy()))
            for kind in ['ridge','hgb']:
                estimator=Ridge(alpha=100,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
                    loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
                    l2_regularization=10,early_stopping=False,random_state=20261112)
                model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True,add_indicator=True),StandardScaler(),estimator)
                args={'ridge__sample_weight':weights} if kind=='ridge' else {}
                model.fit(a,target,**args);delta=model.predict(b)
                if group in ['resp','eye','new']:
                    usable=valid[[c for c in columns if c not in QUALITY]].notna().any(axis=1).to_numpy();delta[~usable]=0.
                result[f'{group}_{mode}_{kind}']=delta
    return result


def predict(train,valid):
    n=10;base=median_prior(train,valid,'intended_emotion');mask=style.query_mask(valid,n)
    levels,cov,noise=style.style_prior(train);c=style.category_covariance(levels,cov,valid)
    c=.5*c+.5*np.diag(np.diag(c));known=valid.rating_arousal.iloc[:n].to_numpy()
    zero={'intended_median':base};cal={'category_style':np.clip(base[n:]+style.posterior(c,known-base[:n],n,noise),1,9)[mask]}
    for name,delta in adjustments(train,valid).items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            cal[key]=np.clip(p[n:]+style.posterior(c,known-p[:n],n,noise),1,9)[mask]
    return {'zero':zero,'ten_ratings':cal}


def development():
    frame=load_data();frame.to_csv(OUT/'development_features.csv',index=False);rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[style.query_mask(valid,10)]
        for setting,models in predict(train,valid).items():
            table=valid if setting=='zero' else query;y=table.rating_arousal.to_numpy()
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(y-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Breathing/eye development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps({'source_hashes':hashes(),'development_ids':40,'development_trials':len(frame),
        'groups':GROUPS,'primary':'Arousal MAE versus intended context or ten-rating category-style prior on identical rows',
        'signal_scope':'Ten-second video only; respiration and eye motion are heuristic short-window proxies, not validated clinical measures',
        'quality':frame[QUALITY].mean().to_dict(),'scope':'Development only; strict ID/video exclusions; offline feature-only batch alignment'},indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        development()
