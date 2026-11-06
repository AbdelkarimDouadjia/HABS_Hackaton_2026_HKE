"""Describe within-person signal association after ten-rating context calibration."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import personalized_readout_study as study


def diagnose():
    frame,provenance=study.load_data();rows=[]
    saved=pd.read_csv(study.ROOT/'out/expanded_pool/modal/development_predictions.csv')
    saved=saved.loc[saved.setting.eq('ten_ratings')&saved.model.eq('hierarchical_style')]
    for pid in sorted(frame.participant_id.unique()):
        valid=study.chronological(frame.loc[frame.participant_id.eq(pid)]);train=study.strict_training(frame,valid)
        base=study.median_prior(train,valid,'intended_emotion');mask=study.hierarchy.style.query_mask(valid,10)
        prior=study.hierarchy.fit_prior(train,'latent_0.5')
        adjustment=study.hierarchy.conditional_adjustment(prior,valid,valid.rating_arousal.iloc[:10].to_numpy()-base[:10],True)
        ref=np.clip(base[10:]+adjustment,1,9)[mask];query=valid.iloc[10:].loc[mask]
        check=query[['participant_id','start_marker']].merge(saved,on=['participant_id','start_marker'],validate='one_to_one')
        assert len(check)==len(query);np.testing.assert_allclose(ref,check.prediction,atol=1e-10)
        target=query.rating_arousal.to_numpy()-ref
        for name in study.READOUTS:
            signal=(valid[name].to_numpy()-base)[10:][mask]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');rho=float(spearmanr(signal,target).statistic)
            rows.append({'participant_id':pid,'readout':name,'n':len(query),'rho':rho,
                         'target':'Official arousal minus ten-rating hierarchical prediction',
                         'signal':'Strictly out-of-fold zero-rating readout minus intended-category prior'})
    table=pd.DataFrame(rows);assert len(table)==68*len(study.READOUTS)
    out=study.ROOT/'out/readout_signal_diagnostic';out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'within_id_association.csv',index=False);summary=[]
    for name,g in table.groupby('readout'):
        r=g.rho.dropna().to_numpy();assert len(r)>0
        boot=np.random.default_rng(20261112).integers(0,len(r),size=(10000,len(r)))
        lo,hi=np.quantile(r[boot].mean(axis=1),[.025,.975])
        summary.append({'readout':name,'mean_spearman':r.mean(),'median_spearman':np.median(r),
            'ci_low':lo,'ci_high':hi,'valid_ids':len(r),'positive_ids':int((r>0).sum())})
    result={'scope':'Descriptive development diagnostic only. Query targets are used for scoring this association and never for constructing predictions.',
        'fresh_test_opened':False,'input_provenance':provenance,'summary':summary}
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):diagnose()
