"""Robust calibration and response-profile mixtures on development IDs only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

import context_personalization as previous
from improve_models import strict_training
from marker_context import median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/robust_style'
N=10


def hashes():
    return {**previous.hashes(),'robust_style_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def robust_posterior(covariance,residual,n,noise,kind,parameter):
    """IRLS MAP estimate; this is not an exact Student-t posterior mean."""
    k=covariance[:n,:n];alpha=np.zeros(n);trace=[]
    for _ in range(100):
        error=residual-k@alpha
        if kind=='student':weights=(parameter+1)/(parameter+error**2/noise)
        elif kind=='huber':weights=np.minimum(1,parameter*np.sqrt(noise)/np.maximum(abs(error),1e-12))
        else:raise ValueError(kind)
        new=np.linalg.solve(k+np.diag(noise/weights),residual);error=residual-k@new
        if kind=='student':loss=.5*(parameter+1)*np.log1p(error**2/(parameter*noise)).sum()
        else:
            z=abs(error)/np.sqrt(noise);loss=np.where(z<=parameter,.5*z**2,parameter*(z-.5*parameter)).sum()
        trace.append(float(.5*new@k@new+loss))
        delta=np.max(abs(k@(new-alpha)));alpha=new
        if delta<1e-6:break
    assert np.all(np.diff(trace)<=1e-7),'IRLS objective increased'
    return covariance[n:,:n]@alpha,trace


def response_profiles(train,levels,shrink):
    rows=train[['participant_id','intended_emotion']].copy()
    rows['residual']=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion')
    med=rows.pivot_table(index='participant_id',columns='intended_emotion',values='residual',aggfunc='median').reindex(columns=levels)
    counts=rows.pivot_table(index='participant_id',columns='intended_emotion',values='residual',aggfunc='count').reindex(columns=levels).fillna(0).to_numpy()
    offset=rows.groupby('participant_id').residual.median().reindex(med.index).to_numpy()
    values=np.where(np.isfinite(med.to_numpy()),med.to_numpy(),offset[:,None])
    return offset[:,None]+counts/(counts+shrink)*(values-offset[:,None])


def mixture_adjustment(profiles,levels,valid,residual,n,noise,temperature,likelihood):
    positions={c:i for i,c in enumerate(levels)};indices=valid.intended_emotion.map(positions)
    latent=np.zeros((len(profiles),len(valid)));known=indices.notna().to_numpy()
    latent[:,known]=profiles[:,indices.loc[known].to_numpy(dtype=int)]
    error=residual[None,:]-latent[:,:n]
    cost=(2*np.log1p(error**2/(3*noise))) if likelihood=='student' else (.5*error**2/noise)
    log_weight=-cost.sum(axis=1)/temperature;weight=np.exp(log_weight-log_weight.max());weight/=weight.sum()
    means=latent[:,n:];low=np.full(len(valid)-n,-12.);high=np.full(len(valid)-n,12.)
    # The median of the predictive Gaussian mixture targets absolute error.
    for _ in range(35):
        middle=(low+high)/2;cdf=np.sum(weight[:,None]*ndtr((middle[None,:]-means)/np.sqrt(noise)),axis=0)
        low=np.where(cdf<.5,middle,low);high=np.where(cdf>=.5,middle,high)
    return (low+high)/2


def predict(train,valid):
    predictions=previous.predictions(train,valid)
    base=median_prior(train,valid,'intended_emotion');residual=valid.rating_arousal.iloc[:N].to_numpy()-base[:N]
    levels,cov,noise=previous.style.style_prior(train)
    covariance=previous.style.category_covariance(levels,cov,valid);mask=previous.style.query_mask(valid,N)
    for shrink in [0.,.5]:
        c=(1-shrink)*covariance+shrink*np.diag(np.diag(covariance))
        for multiplier in [1.,4.]:
            for kind,parameter in [('student',3.),('student',7.),('huber',1.5)]:
                delta,_=robust_posterior(c,residual,N,noise*multiplier,kind,parameter)
                name=f'{kind}_{parameter:g}_s{shrink:g}_noise{multiplier:g}'
                predictions[name]=np.clip(base[N:]+delta,1,9)[mask]
    for shrink in [1.,5.]:
        profiles=response_profiles(train,levels,shrink)
        for temperature in [1.,4.]:
            for likelihood in ['student','gaussian']:
                delta=mixture_adjustment(profiles,levels,valid,residual,N,noise,temperature,likelihood)
                name=f'mixture_{likelihood}_s{shrink:g}_t{temperature:g}'
                predictions[name]=np.clip(base[N:]+delta,1,9)[mask]
    for strength in [5.,20.]:
        grid=np.linspace(1,9,17);x=np.r_[base[:N],grid];y=np.r_[valid.rating_arousal.iloc[:N].to_numpy(),grid]
        model=IsotonicRegression(out_of_bounds='clip',y_min=1,y_max=9)
        model.fit(x,y,sample_weight=np.r_[np.ones(N),np.full(len(grid),strength/len(grid))])
        predictions[f'isotonic_{strength:g}']=model.predict(base[N:])[mask]
    return predictions


def development():
    protocol=json.loads((ROOT/'eegfm_protocol.json').read_text());frame=previous.load_trials(protocol['development_ids'])
    rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[N:].loc[previous.style.query_mask(valid,N)];y=query.rating_arousal.to_numpy()
        for name,pred in predict(train,valid).items():
            rows.append({'participant_id':pid,'model':name,'mae':float(np.mean(abs(y-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
            for (_,trial),value in zip(query.iterrows(),pred):
                records.append({'participant_id':pid,'model':name,'start_marker':trial.start_marker,
                                'target':trial.rating_arousal,'prediction':value})
        print('Robust-style development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby('model').mae.mean().sort_values();summary.to_csv(OUT/'development_summary.csv')
    reference=summary[[c for c in summary.index if c.startswith('style_s')]].idxmin()
    new=[c for c in summary.index if c.startswith(('student_','huber_','mixture_','isotonic_'))]
    selected=summary[new].idxmin();comparison=previous.paired(scores,selected,reference)
    config={'source_hashes':hashes(),'primary_budget':N,'development_ids':40,'development_trials':len(frame),
            'selected':selected,'reference':reference,'paired':comparison,
            'fresh_gate_passed':comparison['gain']>=.01 and comparison['improved_ids']>=24,
            'scope':'Previously observed IDs only; compare new robustness methods to the strongest category-style control, not just an affine baseline'}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.to_string(),flush=True);print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):development()
