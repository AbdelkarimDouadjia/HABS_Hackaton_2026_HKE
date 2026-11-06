"""Replay development predictions and test whether tiny gains survive label-shuffle controls."""
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import modal_study as previous
from improve_models import strict_training
from participant_study import chronological
from pairwise_study import OUT,ROOT,protocol,hashes,choices,decode,query_rows,fit_delta,predict_choice


def audit_and_controls():
    p=protocol();config=json.loads((OUT/'development_config.json').read_text())
    assert config['source_hashes']==hashes()
    old=json.loads((previous.OUT/'study_plan.json').read_text());assert old['source_hashes']==previous.hashes()
    frame=pd.read_csv(OUT/'development_features.csv');scores=pd.read_csv(OUT/'development_cv.csv')
    selected={int(n):v for n,v in config['selected'].items()}
    assert set(frame.participant_id)==set(p['development_ids']) and frame.cohort.eq(2).all()
    assert frame.participant_id.nunique()==40 and len(frame)==1914
    assert frame.timing_error_s.le(.05).all() and frame.video.eq(frame.metadata_video).all()
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1)&labels.cohort.eq(2),['participant_id','start_marker','rating_arousal','video']]
    joined=frame.merge(labels,on=['participant_id','start_marker'],validate='one_to_one',suffixes=('','_official'))
    assert len(joined)==len(frame) and joined.video.eq(joined.video_official).all()
    np.testing.assert_allclose(joined.rating_arousal,joined.rating_arousal_official)
    assert len(scores)==len(p['development_ids'])*len(p['budgets'])*len(choices())
    assert not scores.duplicated(['validation_id','budget','candidate']).any()
    for n,g in scores.groupby('budget'):
        means=g.groupby('candidate').mae.mean().reindex(choices())
        assert means.idxmin()==selected[n]['selected']
        assert means.iloc[:len(p['prior_shrinkage'])].idxmin()==selected[n]['prior']
    predictions=[];controls=[];rank=[]
    for person in p['development_ids']:
        valid=chronological(frame.loc[frame.participant_id.eq(person)]);train=strict_training(frame,valid)
        assert train.cohort.eq(2).all() and set(train.video).isdisjoint(valid.video)
        saved=scores.loc[scores.validation_id.eq(person)]
        assert saved.training_rows.eq(len(train)).all() and saved.training_ids.eq(train.participant_id.nunique()).all()
        fitted={}
        for n in p['budgets']:
            query=query_rows(valid,n);y=query.rating_arousal.to_numpy();choice=selected[n]
            assert set(query.video).isdisjoint(valid.video.iloc[:n])
            assert saved.loc[saved.budget.eq(n),'query_rows'].eq(len(query)).all()
            name=decode(choice['selected'])[0]
            if name is not None and name not in fitted:fitted[name]=fit_delta(name,train)
            actual=predict_choice(choice['selected'],train,valid,n,fitted.get(name))
            prior=predict_choice(choice['prior'],train,valid,n)
            for model,values in [('selected',actual),('prior',prior)]:
                assert np.isfinite(values).all() and ((values>=1)&(values<=9)).all()
                expected=saved.loc[saved.budget.eq(n)&saved.candidate.eq(choice[model]),'mae'].iloc[0]
                np.testing.assert_allclose(np.mean(abs(y-values)),expected,atol=1e-10)
                for (_,row),value in zip(query.iterrows(),values):
                    predictions.append({'participant_id':person,'budget':n,'model':model,'start_marker':row.start_marker,
                                        'target':row.rating_arousal,'prediction':value})
            rho=float(spearmanr(actual,y).statistic) if np.std(actual)>1e-12 and np.std(y)>1e-12 else np.nan
            rank.append({'participant_id':person,'budget':n,'query_spearman':rho})
            for repetition in range(5):
                rng=np.random.default_rng(p['seed']+1000*repetition+sum(ord(c) for c in person))
                if name is None:
                    null=prior;kind='no signal model selected'
                elif name.endswith('_local'):
                    changed=valid.copy()
                    changed.iloc[:n,changed.columns.get_loc('rating_arousal')]=rng.permutation(valid.rating_arousal.iloc[:n].to_numpy())
                    null=predict_choice(choice['selected'],train,changed,n,fitted[name]);kind='calibration anchor labels shuffled'
                    np.testing.assert_allclose(predict_choice(choice['prior'],train,changed,n),prior)
                else:
                    changed=train.copy()
                    for pid,g in train.groupby('participant_id'):
                        changed.loc[g.index,'rating_arousal']=rng.permutation(g.rating_arousal.to_numpy())
                    null=predict_choice(choice['selected'],changed,valid,n);kind='training labels shuffled within ID'
                    np.testing.assert_allclose(predict_choice(choice['prior'],changed,valid,n),prior)
                controls.append({'participant_id':person,'budget':n,'repetition':repetition,'control':kind,
                    'prior_mae':float(np.mean(abs(y-prior))),'observed_mae':float(np.mean(abs(y-actual))),
                    'null_mae':float(np.mean(abs(y-null)))})
        print('Pairwise replay and null controls',person,flush=True)
    pred=pd.DataFrame(predictions);pred.to_csv(OUT/'development_predictions.csv',index=False)
    common=pred.pivot(index=['participant_id','start_marker','model','target'],columns='budget',values='prediction').dropna()
    budget_rows=[]
    for model,g in common.reset_index().groupby('model'):
        errors=g.assign(error_5=abs(g.target-g[5]),error_10=abs(g.target-g[10])).groupby('participant_id')[['error_5','error_10']].mean()
        gain=(errors.error_5-errors.error_10).to_numpy();boot=np.random.default_rng(p['seed']).integers(0,len(errors),size=(10000,len(errors)))
        lo,hi=np.quantile(gain[boot].mean(axis=1),[.025,.975])
        budget_rows.append({'model':model,'common_query_trials':len(g),'ids':len(errors),'five_rating_mae':errors.error_5.mean(),
                            'ten_rating_mae':errors.error_10.mean(),'five_minus_ten_gain':gain.mean(),'ci_low':lo,'ci_high':hi})
    pd.DataFrame(budget_rows).to_csv(OUT/'common_query_budget.csv',index=False)
    control=pd.DataFrame(controls);control.to_csv(OUT/'shuffle_controls.csv',index=False)
    null=control.groupby(['budget','repetition'],as_index=False)[['prior_mae','observed_mae','null_mae']].mean()
    null['observed_gain']=null.prior_mae-null.observed_mae;null['shuffled_gain']=null.prior_mae-null.null_mae
    null.to_csv(OUT/'shuffle_summary.csv',index=False);pd.DataFrame(rank).to_csv(OUT/'development_rank_correlations.csv',index=False)
    family=scores.copy();family['family']=family.candidate.map(lambda v:decode(v)[0] or 'rating_prior')
    family=family.groupby(['budget','family','candidate'],as_index=False).mae.mean().sort_values('mae')
    family=family.drop_duplicates(['budget','family']).sort_values(['budget','mae'])
    family.to_csv(OUT/'development_family_summary.csv',index=False)
    summary=pd.read_csv(OUT/'development_summary.csv');primary=summary.loc[summary.budget.eq(p['primary_budget'])].iloc[0]
    gate=bool(primary.prior_minus_selected>=p['gate_min_development_gain'] and primary.improved_ids/primary.ids>=p['gate_min_improved_fraction'])
    assert gate==config['fresh_gate_passed']
    unread=all(not (previous.OUT/folder/f'{pid}.csv').exists() for pid in p['fresh_ids'] for folder in ['base','features'])
    assert unread
    report={'passed':True,'development_ids':40,'development_trials':len(frame),'fold_scores_checked':len(scores),
        'predictions_replayed':len(pred),'null_control_fits_or_predictions':len(control),
        'official_targets_verified':True,'participant_and_video_disjoint':True,'calibration_query_video_disjoint':True,
        'frozen_earlier_study_unchanged':True,'current_source_unchanged':config['source_hashes']==hashes(),
        'fresh_gate_passed':gate,'fresh_signal_caches_absent':unread,'reserved_fresh_ids':len(p['fresh_ids']),
        'fresh_bdf_files_present':sum((ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf').exists() for pid in p['fresh_ids']),
        'limitation':'All development IDs were observed previously. Selected development gains and bootstrap intervals are optimistic; five shuffle repetitions are diagnostic, not a calibrated permutation test.'}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(null.to_string(index=False))


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=pd.read_csv(OUT/'development_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x=np.arange(len(s))
    axes[0].plot(x-.06,s.prior_mae,'o',label='Selected rating prior',color='#6b6b6b')
    axes[0].plot(x+.06,s.selected_mae,'o',label='Selected new procedure',color='#176c81')
    for i,row in s.iterrows():
        axes[0].annotate(f'{row.selected_mae:.3f}',(i+.06,row.selected_mae),xytext=(-8,-16) if i else (5,-16),
                         ha='right' if i else 'left',textcoords='offset points',fontsize=9)
    axes[0].set_ylim(min(s.selected_mae.min(),s.prior_mae.min())-.15,max(s.selected_mae.max(),s.prior_mae.max())+.15)
    axes[0].set_xticks(x,[str(n) for n in s.budget]);axes[0].set_xlabel('Known chronological ratings')
    axes[0].set_ylabel('Participant-macro MAE');axes[0].set_title('Matched queries within each rating budget');axes[0].legend(fontsize=8)
    axes[1].errorbar(s.prior_minus_selected,x,xerr=np.vstack([s.prior_minus_selected-s.ci_low,s.ci_high-s.prior_minus_selected]),fmt='o',capsize=4,color='#176c81')
    axes[1].axvline(0,color='#777777',lw=1);axes[1].set_yticks(x,[f'{n} ratings' for n in s.budget])
    axes[1].set_xlabel('Prior MAE − procedure MAE (positive = gain)');axes[1].set_title('Paired gains, 95% participant bootstrap')
    fig.suptitle('Development only · 40 previously observed cohort-2 IDs\nCandidate selection shares these folds; fresh confirmation is required',fontsize=12)
    fig.savefig(OUT/'development_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        audit_and_controls();figure()
