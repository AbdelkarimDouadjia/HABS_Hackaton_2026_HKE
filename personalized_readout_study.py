"""Use ten ratings to learn personal weights on strictly out-of-fold signal readouts."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
import expanded_modal_study as body
import hierarchical_style_study as hierarchy
import regional_eegfm_study as regional
from improve_models import strict_training
from marker_context import median_prior
from participant_study import chronological
from report_continued_studies import comparisons
from report_regional_eegfm import cached_data

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/personalized_readout'
READOUTS={'eeg_global':('regional_eegfm/cpu/expanded68','pooled_kernel_b1'),
          'eeg_regional':('regional_eegfm/cpu/expanded68','combined_kernel_b1'),
          'body_linear':('expanded_pool/modal','fusion_ridge_b1_noise1'),
          'body_tree':('expanded_pool/modal','fusion_hgb_b1_noise1')}
# Zero-rating prediction names do not have the calibrated noise suffix.
READOUTS={k:(folder,name.removesuffix('_noise1')) for k,(folder,name) in READOUTS.items()}
GROUPS={'eeg':['eeg_global','eeg_regional'],'body':['body_linear','body_tree'],'fusion':list(READOUTS)}


def hashes():
    return {**regional.hashes(),**body.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
        for n in ['personalized_readout_study.py','report_regional_eegfm.py']}}


LOADED_HASHES=hashes()


def load_data():
    frame,_,_=cached_data('expanded68','cpu');keys=['participant_id','start_marker'];provenance={}
    for name,(folder,model) in READOUTS.items():
        out=ROOT/'out'/folder;verification=json.loads((out/'verification.json').read_text())
        config=json.loads((out/'development_config.json').read_text())
        assert verification['passed'] and not verification['fresh_test_opened']
        assert config['source_hashes']==(regional.hashes() if folder.startswith('regional') else body.hashes())
        predictions=pd.read_csv(out/'development_predictions.csv')
        rows=predictions.loc[predictions.setting.eq('zero')&predictions.model.eq(model),keys+['target','prediction']]
        assert len(rows)==len(frame) and not rows.duplicated(keys).any()
        joined=frame[keys+['rating_arousal']].merge(rows,on=keys,validate='one_to_one')
        np.testing.assert_allclose(joined.rating_arousal,joined.target)
        frame=frame.merge(rows[keys+['prediction']].rename(columns={'prediction':name}),on=keys,validate='one_to_one')
        provenance[name]={'folder':folder,'model':model,'predictions_sha256':hashlib.sha256((out/'development_predictions.csv').read_bytes()).hexdigest()}
    assert len(frame)==3244 and frame.participant_id.nunique()==68
    return frame,provenance


def conditional(c,prior,residual):
    n=10;log=np.log(prior['noise']);spread=max(float(log.std()),.35);center=float(log.mean())
    grid=np.linspace(center-2.5*spread,center+2.5*spread,21);variances=np.clip(np.exp(grid),.05,32.)
    means=[];stds=[];evidence=[]
    for noise,lp in zip(variances,-.5*((grid-center)/spread)**2):
        a=c[:n,:n]+noise*np.eye(n);sign,logdet=np.linalg.slogdet(a);assert sign>0
        cross=c[n:,:n];alpha=np.linalg.solve(a,residual);means.append(cross@alpha)
        variance=np.diag(c)[n:]-np.sum(cross*np.linalg.solve(a,cross.T).T,axis=1)+noise
        stds.append(np.sqrt(np.maximum(variance,.01)));evidence.append(lp-.5*(logdet+residual@alpha))
    weights=np.exp(np.asarray(evidence)-max(evidence));weights/=weights.sum();means=np.asarray(means);stds=np.asarray(stds)
    low=np.full(len(c)-n,-16.);high=np.full(len(c)-n,16.)
    for _ in range(40):
        middle=(low+high)/2;cdf=np.sum(weights[:,None]*ndtr((middle[None,:]-means)/stds),axis=0)
        low=np.where(cdf<.5,middle,low);high=np.where(cdf>=.5,middle,high)
    return (low+high)/2


def predict(train,valid):
    n=10;base=median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy()-base[:n]
    assert np.isfinite(known).all();mask=hierarchy.style.query_mask(valid,n)
    prior=hierarchy.fit_prior(train,'latent_0.5');design=hierarchy.category_design(valid,prior['levels'])
    c=design@prior['covariance']@design.T
    result={'hierarchical_style':np.clip(base[n:]+conditional(c,prior,known),1,9)[mask]}
    for group,names in GROUPS.items():
        features=valid[names].to_numpy()-base[:,None];features/=np.sqrt(len(names))
        assert np.isfinite(features).all()
        # Fixed zero-mean weight prior; no other person's OOF readout trains this outer fold.
        for variance in [.25,1.,4.]:
            covariance=c+variance*features@features.T
            result[f'{group}_variance{variance:g}']=np.clip(base[n:]+conditional(covariance,prior,known),1,9)[mask]
    return result


def development():
    OUT.mkdir(parents=True,exist_ok=True)
    for folder in sorted({folder for folder,_ in READOUTS.values()}):
        while not (ROOT/'out'/folder/'verification.json').exists():
            assert hashes()==LOADED_HASHES;time.sleep(5)
    frame,provenance=load_data();rows=[];records=[]
    plan={'source_hashes':hashes(),'input_provenance':provenance,'development_ids':68,'development_trials':len(frame),
        'scope':'Development only; a low-rank supervised-readout covariance adds individual sensor weights to category styles',
        'inputs':'Four fixed global/regional EEG and linear/tree body readouts from strict ID/video-excluded zero-rating folds; no post-calibration ratings as inputs',
        'prior':'Zero-mean personal sensor weights; fixed variance 0.25/1/4; 1/sqrt(number of readouts) feature scaling; adaptive noise inference identical to hierarchical control',
        'leakage_guard':'Other IDs OOF readouts are never used for fitting this fold, since their base models may contain the held ID; only its own properly excluded readouts are used',
        'fresh_test_opened':False}
    (OUT/'study_plan.json').write_text(json.dumps(plan,indent=2))
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[hierarchy.style.query_mask(valid,10)]
        for name,pred in predict(train,valid).items():
            rows.append({'participant_id':pid,'setting':'ten_ratings','model':name,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                         'train_rows':len(train),'query_rows':len(query)})
            for (_,trial),value in zip(query.iterrows(),pred):records.append({'participant_id':pid,'setting':'ten_ratings','model':name,
                'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('Personalized signal readouts',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby('model').mae.mean().sort_values();summary.to_csv(OUT/'development_summary.csv')
    (OUT/'development_config.json').write_text(json.dumps(plan,indent=2))
    paired=comparisons(scores,'setting',lambda c:c=='hierarchical_style');paired.to_csv(OUT/'paired_comparisons.csv',index=False)
    print(summary.to_string(),flush=True);print(paired.to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
