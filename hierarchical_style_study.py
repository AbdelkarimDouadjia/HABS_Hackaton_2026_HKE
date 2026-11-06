"""Separate latent category preferences from within-category variation in calibration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

import expanded_context_study as expanded
import rating_style_study as style
from improve_models import strict_training
from marker_context import median_prior
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/hierarchical_style'
N=10


def hashes():
    return {**expanded.hashes(),'hierarchical_style_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def sufficient_statistics(train,levels):
    rows=train[['participant_id','intended_emotion']].copy()
    rows['r']=train.rating_arousal.to_numpy()-median_prior(train,train,'intended_emotion');rows['r2']=rows.r**2
    people=sorted(rows.participant_id.unique());index=pd.MultiIndex.from_product([people,levels],names=['participant_id','intended_emotion'])
    grouped=rows.groupby(['participant_id','intended_emotion']).r.agg(['count','sum']).reindex(index).fillna(0)
    squares=rows.groupby(['participant_id','intended_emotion']).r2.sum().reindex(index).fillna(0)
    n=grouped['count'].to_numpy().reshape(len(people),-1);s=grouped['sum'].to_numpy().reshape(n.shape);ss=squares.to_numpy().reshape(n.shape)
    sse=np.sum(ss-np.divide(s**2,n,out=np.zeros_like(s),where=n>0),axis=1)
    dof=n.sum(axis=1)-(n>0).sum(axis=1);variance=np.divide(sse,dof,out=np.ones(len(people)),where=dof>0)
    population=max(float(np.median(variance)),.1)
    subject_noise=np.maximum((sse+10*population)/(dof+10),.1)
    return {'people':people,'count':n,'sum':s,'sumsq':ss,'noise':subject_noise,'population_noise':population}


def fit_prior(train,kind):
    levels,cov,_=style.style_prior(train);stats=sufficient_statistics(train,levels)
    if kind=='median_cov':cov=.5*cov+.5*np.diag(np.diag(cov))
    else:
        shrink=float(kind.removeprefix('latent_'));eye=np.eye(len(levels))
        # Regularized EM-style second moments remove sampling variation in category means.
        for _ in range(40):
            precision=np.linalg.inv(cov);second=[]
            for n,s,noise in zip(stats['count'],stats['sum'],stats['noise']):
                v=np.linalg.inv(precision+np.diag(n/noise));mean=v@(s/noise)
                second.append(v+np.outer(mean,mean))
            new=np.mean(second,axis=0);new=(1-shrink)*new+shrink*np.diag(np.diag(new))+.001*eye
            delta=np.max(abs(new-cov));cov=new
            if delta<1e-5:break
    assert np.linalg.eigvalsh(cov).min()>0
    return {'levels':levels,'covariance':cov,**stats}


def category_design(frame,levels):
    return np.column_stack([frame.intended_emotion.eq(c).to_numpy() for c in levels]).astype(float)


def conditional_adjustment(prior,valid,residual,adaptive):
    if len(residual)!=N or not np.isfinite(residual).all():raise ValueError('Ten finite calibration residuals are required')
    design=category_design(valid,prior['levels']);c=design@prior['covariance']@design.T
    if adaptive:
        log=np.log(prior['noise']);spread=max(float(log.std()),.35);center=float(log.mean())
        grid=np.linspace(center-2.5*spread,center+2.5*spread,21)
        variances=np.clip(np.exp(grid),.05,32.)
        log_prior=-.5*((grid-center)/spread)**2
    else:variances=np.asarray([prior['population_noise']]);log_prior=np.zeros(1)
    means=[];stds=[];evidence=[]
    for noise,lp in zip(variances,log_prior):
        a=c[:N,:N]+noise*np.eye(N);sign,logdet=np.linalg.slogdet(a);assert sign>0
        alpha=np.linalg.solve(a,residual);cross=c[N:,:N]
        means.append(cross@alpha)
        variance=np.diag(c)[N:]-np.sum(cross*np.linalg.solve(a,cross.T).T,axis=1)+noise
        stds.append(np.sqrt(np.maximum(variance,.01)));evidence.append(lp-.5*(logdet+residual@alpha))
    weights=np.exp(np.asarray(evidence)-max(evidence));weights/=weights.sum()
    means=np.asarray(means);stds=np.asarray(stds)
    low=np.full(len(valid)-N,-16.);high=np.full(len(valid)-N,16.)
    for _ in range(40):
        middle=(low+high)/2;cdf=np.sum(weights[:,None]*ndtr((middle[None,:]-means)/stds),axis=0)
        low=np.where(cdf<.5,middle,low);high=np.where(cdf>=.5,middle,high)
    return (low+high)/2


def predict(train,valid):
    base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:N].to_numpy()-base[:N]
    mask=style.query_mask(valid,N);levels,cov,noise=style.style_prior(train)
    c=style.category_covariance(levels,cov,valid);c=.5*c+.5*np.diag(np.diag(c))
    result=style.predict_styles(train,valid,None,N,(style.category_covariance(levels,cov,valid),noise,{}))
    for multiplier in [1.,4.]:
        delta,_=expanded.models.robust_posterior(c,known,N,noise*multiplier,'student',3.)
        result[f'previous_robust_noise{multiplier:g}']=np.clip(base[N:]+delta,1,9)[mask]
    for kind in ['median_cov','latent_0.1','latent_0.5']:
        prior=fit_prior(train,kind)
        for adaptive in [False,True]:
            delta=conditional_adjustment(prior,valid,known,adaptive)
            result[kind+('_adaptive' if adaptive else '_fixed')]=np.clip(base[N:]+delta,1,9)[mask]
    return result


def development():
    frame,plan=expanded.load_data();rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[N:].loc[style.query_mask(valid,N)];y=query.rating_arousal.to_numpy()
        for name,pred in predict(train,valid).items():
            rows.append({'participant_id':pid,'model':name,'mae':float(np.mean(abs(y-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
            for (_,trial),value in zip(query.iterrows(),pred):
                records.append({'participant_id':pid,'model':name,'start_marker':trial.start_marker,
                                'target':trial.rating_arousal,'prediction':value})
        print('Hierarchical-style development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby('model').mae.mean().sort_values();summary.to_csv(OUT/'development_summary.csv')
    controls=[name for name in summary.index if not name.startswith(('median_cov_','latent_'))]
    candidates=[name for name in summary.index if name.startswith(('median_cov_','latent_'))]
    selected=summary[candidates].idxmin();reference=summary[controls].idxmin();comparison=expanded.models.previous.paired(scores,selected,reference)
    config={'source_hashes':hashes(),'development_ids':68,'development_trials':len(frame),'selected':selected,'reference':reference,
        'paired':comparison,'fresh_gate_passed':comparison['gain']>=.01 and comparison['improved_ids']/68>=.6,
        'calibration_budget':N,'scope':'Development only; separates latent category effects from within-category trial variation, which includes stimulus/state variation as well as rating noise',
        'inference':'Regularized EM-style covariance estimation; held-ID noise integrated over a training-estimated log-variance prior using only the ten calibration labels',
        'reserved_test_ids':plan['reserved_test_ids']}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2));print(summary.to_string(),flush=True);print(json.dumps(config,indent=2),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):development()
