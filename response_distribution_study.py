"""Bounded response-distribution mixtures with ten-rating personal adaptation."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import personalized_readout_study as previous

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/response_distribution'
STEP=.25
BINS=34  # Endpoint atoms at 1/9 and 32 uniform-density interior intervals.


def hashes():
    return {**previous.hashes(),'response_distribution_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def rating_bins(values):
    v=np.asarray(values,dtype=float)
    if not np.isfinite(v).all() or ((v<1)|(v>9)).any():raise ValueError('Finite ratings on 1..9 are required')
    b=np.floor((v-1)/STEP).astype(int)+1
    return np.where(v==1,0,np.where(v==9,BINS-1,b))


def distribution_median(probabilities):
    p=np.asarray(probabilities,dtype=float)
    assert p.ndim==2 and p.shape[1]==BINS and np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-10)
    cdf=np.cumsum(p,axis=1);index=np.sum(cdf<.5,axis=1);result=np.empty(len(p))
    for i,b in enumerate(index):
        if b==0:result[i]=1.
        elif b==BINS-1:result[i]=9.
        else:
            assert p[i,b]>0
            result[i]=1+(b-1)*STEP+STEP*(.5-cdf[i,b-1])/p[i,b]
    assert np.isfinite(result).all() and ((result>=1)&(result<=9)).all()
    return result


def fit_distribution(train,components,alpha=20.):
    levels=sorted(train.intended_emotion.unique());people=sorted(train.participant_id.unique())
    person=pd.Categorical(train.participant_id,categories=people).codes
    category=pd.Categorical(train.intended_emotion,categories=levels).codes
    bins=rating_bins(train.rating_arousal.to_numpy());counts=np.zeros((len(people),len(levels),BINS))
    np.add.at(counts,(person,category,bins),1)
    population=counts.sum(axis=0)
    population[:,1:-1]=gaussian_filter1d(population[:,1:-1],sigma=1.,axis=1,mode='nearest')
    population+=.25;population/=population.sum(axis=1,keepdims=True)
    table=train.pivot_table(index='participant_id',columns='intended_emotion',values='rating_arousal',aggfunc='mean').reindex(index=people,columns=levels)
    profile=table.fillna(train.groupby('intended_emotion').rating_arousal.mean()).to_numpy()
    labels=KMeans(n_clusters=components,n_init=5,random_state=20261109).fit_predict(profile)
    responsibility=np.full((len(people),components),.1/components);responsibility[np.arange(len(people)),labels]+=.9
    trace=[]
    for _ in range(150):
        pi=(responsibility.sum(axis=0)+.5)/(len(people)+.5*components)
        theta=np.einsum('pk,pcb->kcb',responsibility,counts)+alpha*population[None,:,:]
        theta/=theta.sum(axis=2,keepdims=True)
        log_joint=np.log(pi)[None,:]+np.einsum('pcb,kcb->pk',counts,np.log(theta))
        evidence=logsumexp(log_joint,axis=1)
        objective=evidence.sum()+alpha*np.sum(population[None,:,:]*np.log(theta))+.5*np.log(pi).sum()
        trace.append(float(objective))
        if len(trace)>1:
            assert trace[-1]>=trace[-2]-1e-7,'Penalized mixture objective decreased'
            if abs(trace[-1]-trace[-2])<1e-7:break
        responsibility=np.exp(log_joint-evidence[:,None])
    assert np.isfinite(theta).all() and (theta>0).all()
    return {'levels':levels,'pi':pi,'theta':theta,'trace':trace,'population':population}


def predictive_distribution(model,valid,temperature):
    lookup={c:i for i,c in enumerate(model['levels'])};category=valid.intended_emotion.map(lookup)
    theta=model['theta'];n=10;known=rating_bins(valid.rating_arousal.iloc[:n].to_numpy())
    log_weight=np.log(model['pi']).copy()
    for c,b in zip(category.iloc[:n],known):
        likelihood=theta[:,int(c),b] if pd.notna(c) else theta[:,:,b].mean(axis=1)
        log_weight+=np.log(likelihood)/temperature
    weight=np.exp(log_weight-logsumexp(log_weight));probs=[]
    for c in category.iloc[n:]:
        table=theta[:,int(c),:] if pd.notna(c) else theta.mean(axis=1)
        probs.append(weight@table)
    return np.asarray(probs),weight


def predict(train,valid):
    n=10;mask=previous.hierarchy.style.query_mask(valid,n)
    references=previous.predict(train,valid)
    result={'hierarchical_style':references['hierarchical_style'],'personal_EEG_weighting':references['eeg_variance0.25']}
    base=previous.median_prior(train,valid,'intended_emotion');result['zero_intended']=base[n:][mask]
    diagnostics={}
    for components in [2,4]:
        model=fit_distribution(train,components);diagnostics[str(components)]={'iterations':len(model['trace']),
            'first_objective':model['trace'][0],'last_objective':model['trace'][-1],'mixture_weights':model['pi'].tolist()}
        for temperature in [1.,4.]:
            p,weight=predictive_distribution(model,valid,temperature);candidate=distribution_median(p)[mask]
            for blend in [.25,1.]:
                key=f'distribution_k{components}_t{temperature:g}_b{blend:g}'
                result[key]=(1-blend)*result['hierarchical_style']+blend*candidate
            diagnostics[str(components)][f'posterior_t{temperature:g}']=weight.tolist()
    return result,diagnostics


def development():
    OUT.mkdir(parents=True,exist_ok=True);assert hashes()==LOADED_HASHES
    frame,provenance=previous.load_data();rows=[];records=[];diagnostics={}
    plan={'source_hashes':hashes(),'development_ids':68,'development_trials':len(frame),'readout_provenance':provenance,
        'scope':'Same 3244-window official-arousal benchmark and first-ten chronological calibration as the physiological studies; no new participant outcomes',
        'model':'Latent-class distribution over intended category and numeric response: endpoint atoms and quarter-point uniform-density bins; train-only MAP-EM, K=2/4, prior count 20; posterior temperature 1/4',
        'target':'Score original continuous official arousal without rounding; bins are a density representation, not a replacement target',
        'references':'Hierarchical category calibration and current personal-EEG weighting on identical queries; zero-rating context control',
        'blends':[.25,1.],'minimum_fresh_gain':.01,'minimum_fraction_improved_ids':.6,'fresh_test_opened':False}
    (OUT/'study_plan.json').write_text(json.dumps(plan,indent=2))
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=previous.chronological(frame.loc[frame.participant_id.eq(pid)]);train=previous.strict_training(frame,valid)
        query=valid.iloc[10:].loc[previous.hierarchy.style.query_mask(valid,10)]
        models,diagnostics[pid]=predict(train,valid)
        for name,pred in models.items():
            rows.append({'participant_id':pid,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
            for (_,trial),value in zip(query.iterrows(),pred):records.append({'participant_id':pid,'setting':'ten_ratings','model':name,
                'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('Response-distribution development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    scores.groupby('model').mae.mean().sort_values().to_csv(OUT/'development_summary.csv')
    (OUT/'development_config.json').write_text(json.dumps(plan,indent=2));(OUT/'training_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print(scores.groupby('model').mae.mean().sort_values().to_string(),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
