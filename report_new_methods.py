"""Replay robust calibration and auxiliary-task EEG experiments against strong controls."""
import argparse
import importlib.metadata
import json
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import robust_style_study as robust
import multitask_latent_study as latent
import breathing_gaze_study as breathing
import hierarchical_style_study as hierarchy
import hierarchical_residual_study as residual
import multiday_context_study as multiday
import expanded_modal_study as expanded_modal
import personalized_readout_study as personalized
import response_distribution_study as distribution
import erp_study as erp
import cohort4_context_study as cohort4
import cohort4_signal_study as cohort4_signals
import cohort4_duration_study as cohort4_duration
import cohort4_scr_study as cohort4_scr
import cohort4_prestimulus_study as cohort4_prestimulus
import cohort2_prestimulus_study as cohort2_prestimulus
from improve_models import strict_training
from participant_study import chronological
from report_continued_studies import comparisons,verify_encoder_caches


def audit(which):
    study={'robust':robust,'latent':latent,'breathing':breathing,'hierarchy':hierarchy,'residual':residual,'multiday':multiday,'expanded_modal':expanded_modal,'personalized':personalized,'distribution':distribution,'erp':erp,'cohort4_context':cohort4,'cohort4_signals':cohort4_signals,'cohort4_duration':cohort4_duration,'cohort4_scr':cohort4_scr,'cohort4_prestimulus':cohort4_prestimulus,'cohort2_prestimulus':cohort2_prestimulus}[which];out=study.OUT
    config=json.loads((out/'development_config.json').read_text());assert config['source_hashes']==study.hashes()
    if which=='robust':
        protocol=json.loads((study.ROOT/'eegfm_protocol.json').read_text())
        frame=robust.previous.load_trials(protocol['development_ids']);embeddings=None
    elif which=='latent':
        frame,embeddings,_=latent.load_data();verify_encoder_caches(frame)
    elif which=='hierarchy':frame,_=hierarchy.expanded.load_data();embeddings=None
    elif which=='residual':frame,embeddings,_=residual.load_data();verify_encoder_caches(frame)
    elif which=='multiday':frame,extra,_=multiday.load_data();embeddings=None
    elif which=='expanded_modal':frame,_=expanded_modal.load_data();embeddings=None
    elif which=='personalized':frame,_=personalized.load_data();embeddings=None
    elif which=='distribution':frame,_=personalized.load_data();embeddings=None
    elif which=='erp':frame,_=erp.load_data();embeddings=None
    elif which=='cohort4_context':frame,_=cohort4.load_data();embeddings=None
    elif which=='cohort4_signals':frame,_=cohort4_signals.data.load_data();embeddings=None
    elif which=='cohort4_scr':frame,_=cohort4_scr.data.load_data();embeddings=None
    elif which=='cohort4_prestimulus':frame,_=cohort4_prestimulus.load_data();embeddings=None
    elif which=='cohort2_prestimulus':frame,_=cohort2_prestimulus.load_data();embeddings=None
    elif which=='cohort4_duration':
        frame,_,_=cohort4_duration.data.load_data();embeddings=None
        old,_=cohort4_signals.data.load_data();keys=['participant_id','day','start_marker']
        matched=frame.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_old'));assert len(matched)==len(frame)==len(old)
        np.testing.assert_array_equal(matched.rating_arousal_new,matched.rating_arousal_old)
        reference=matched.fixed10_safe_old&matched.used_duration_s.eq(10)&matched.feature_start_s_old.notna()
        cols=cohort4_signals.data.FEATURES
        a=matched.loc[reference,[c+'_new' for c in cols]].to_numpy();b=matched.loc[reference,[c+'_old' for c in cols]].to_numpy()
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7,equal_nan=True)
        (out/'ten_second_parity.json').write_text(json.dumps({'passed':True,'windows':int(reference.sum()),'features':len(cols),
            'max_abs_difference':float(np.nanmax(abs(a-b))),'scope':'Every common safe ten-second primary-trial feature vector matches the previous extractor; targets unchanged'},indent=2))
    else:frame=breathing.load_data();embeddings=None
    scores=pd.read_csv(out/'development_cv.csv');saved=pd.read_csv(out/'development_predictions.csv')
    if which in ['robust','hierarchy','multiday']:scores['setting']='ten_ratings';saved['setting']='ten_ratings'
    keys=['participant_id','setting','model','start_marker'];assert not saved.duplicated(keys).any()
    records=[]
    for pid in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        if which!='multiday':assert scores.loc[scores.participant_id.eq(pid),'train_rows'].eq(len(train)).all()
        mask=robust.previous.style.query_mask(valid,10);query=valid.iloc[10:].loc[mask]
        assert set(train.video).isdisjoint(valid.video) and set(train.participant_id).isdisjoint(valid.participant_id)
        assert set(query.video).isdisjoint(valid.video.iloc[:10])
        if which=='robust':p={'ten_ratings':robust.predict(train,valid)}
        elif which=='latent':p=latent.predict(train,valid,embeddings)
        elif which=='hierarchy':p={'ten_ratings':hierarchy.predict(train,valid)}
        elif which=='residual':p=residual.predict(train,valid,embeddings)
        elif which=='multiday':
            models={}
            for condition in ['day1','multiday_person','multiday_session']:
                pooled=multiday.training_pool(frame,extra,valid,condition)
                for name,prediction in multiday.predict(pooled,valid).items():
                    key=condition+'__'+name;models[key]=prediction
                    row=scores.loc[scores.participant_id.eq(pid)&scores.model.eq(key)].iloc[0]
                    assert row.train_rows==len(pooled) and row.training_source_ids==pooled.source_participant_id.nunique()
                    assert row.training_groups==pooled.participant_id.nunique()
            p={'ten_ratings':models}
        elif which=='expanded_modal':p=expanded_modal.predict(train,valid)
        elif which=='personalized':
            p={'ten_ratings':personalized.predict(train,valid)}
            people=sorted(frame.participant_id.unique())
            if pid in [people[0],people[len(people)//2],people[-1]]:
                blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
                alternate=personalized.predict(train,blind)
                for name in alternate:np.testing.assert_array_equal(p['ten_ratings'][name],alternate[name])
        elif which=='distribution':
            models,_=distribution.predict(train,valid);p={'ten_ratings':models}
            people=sorted(frame.participant_id.unique())
            if pid in [people[0],people[len(people)//2],people[-1]]:
                blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
                alternate,_=distribution.predict(train,blind)
                for name in alternate:np.testing.assert_array_equal(models[name],alternate[name])
        elif which=='erp':
            p=erp.predict(train,valid);people=sorted(frame.participant_id.unique())
            if pid in [people[0],people[len(people)//2],people[-1]]:
                blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
                alternate=erp.predict(train,blind)
                for setting in p:
                    for name in p[setting]:np.testing.assert_array_equal(p[setting][name],alternate[setting][name])
        elif which=='cohort4_context':
            p={'ten_ratings':cohort4.predict(train,valid)};people=sorted(frame.participant_id.unique())
            if pid in [people[0],people[len(people)//2],people[-1]]:
                blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
                alternate=cohort4.predict(train,blind)
                for name in alternate:np.testing.assert_array_equal(p['ten_ratings'][name],alternate[name])
        elif which in ['cohort4_signals','cohort4_duration','cohort4_scr','cohort4_prestimulus','cohort2_prestimulus']:
            p=study.predict(train,valid);people=sorted(frame.participant_id.unique())
            if pid in [people[0],people[len(people)//2],people[-1]]:
                blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
                alternate=study.predict(train,blind)
                for setting in p:
                    for name in p[setting]:np.testing.assert_array_equal(p[setting][name],alternate[setting][name])
                if which in ['cohort4_scr','cohort4_prestimulus','cohort2_prestimulus']:
                    blind.rating_arousal=10-valid.rating_arousal.to_numpy()
                    alternate=study.predict(train,blind)
                    for name in p['zero']:np.testing.assert_array_equal(p['zero'][name],alternate['zero'][name])
        else:p=breathing.predict(train,valid)
        for setting,models in p.items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                for (_,trial),value in zip(table.iterrows(),pred):
                    records.append({'participant_id':pid,'setting':setting,'model':name,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('New-method prediction replay',which,pid,flush=True)
    replay=pd.DataFrame(records);matched=replay.merge(saved,on=keys,validate='one_to_one',suffixes=('_replay','_saved'))
    assert len(matched)==len(saved)==len(replay)
    np.testing.assert_allclose(matched.target_replay,matched.target_saved,atol=1e-10)
    np.testing.assert_allclose(matched.prediction_replay,matched.prediction_saved,atol=1e-10)
    assert np.isfinite(replay.prediction).all() and replay.prediction.between(1,9).all()
    replay['absolute_error']=abs(replay.target-replay.prediction)
    checks=replay.groupby(['participant_id','setting','model']).absolute_error.agg(['mean','count']).reset_index()
    checks=checks.merge(scores,on=['participant_id','setting','model'],validate='one_to_one');assert len(checks)==len(scores)
    np.testing.assert_allclose(checks['mean'],checks.mae,atol=1e-10);np.testing.assert_array_equal(checks['count'],checks.query_rows)
    replay.to_csv(out/'replayed_predictions.csv',index=False)
    if which=='robust':controls=lambda c:c.startswith('style_s')
    elif which=='hierarchy':controls=lambda c:not c.startswith(('median_cov_','latent_'))
    elif which=='multiday':controls=lambda c:c.startswith('day1__')
    elif which=='expanded_modal':controls=lambda c:c in ['intended_median','category_noise1','category_noise4','hierarchical_style'] or c.startswith('quality_')
    elif which=='distribution':controls=lambda c:not c.startswith('distribution_')
    elif which=='erp':controls=lambda c:c in ['intended_median','hierarchical_style','personal_EEG_weighting','distribution_reference'] or c.startswith('quality_')
    elif which=='cohort4_context':controls=lambda c:not c.startswith('distribution_')
    elif which in ['cohort4_signals','cohort4_duration']:controls=lambda c:not c.startswith(('eeg_','eda_','cardio_pupil_','fusion_'))
    elif which=='cohort4_scr':controls=lambda c:not c.startswith(('scr_relative_','scr_phasic_','scr_fusion_'))
    elif which in ['cohort4_prestimulus','cohort2_prestimulus']:controls=lambda c:not c.startswith('pre_')
    else:controls=lambda c:c in ['intended_median','category_style','hierarchical_style']
    comparison_scores=scores
    if which in ['cohort4_scr','cohort4_prestimulus']:
        from report_cohort4_eegnet import matched_controls
        comparison_scores=matched_controls(scores,saved,extra_sources=[('previous_scr',cohort4_scr)] if which=='cohort4_prestimulus' else [])
    elif which=='cohort2_prestimulus':comparison_scores=study.historical_controls(scores,saved)
    paired=comparisons(comparison_scores,'setting',controls);paired.to_csv(out/'paired_comparisons.csv',index=False)
    if which in ['erp','cohort4_signals','cohort4_duration','cohort4_scr','cohort4_prestimulus','cohort2_prestimulus']:
        prefixes=('raw_','aligned_') if which=='erp' else (('pre_',) if which in ['cohort4_prestimulus','cohort2_prestimulus'] else (('scr_relative_','scr_phasic_','scr_fusion_') if which=='cohort4_scr' else ('eeg_','eda_','cardio_pupil_','fusion_')))
        candidates=paired.loc[paired.setting.eq('ten_ratings')&paired.model.str.startswith(prefixes)]
        selected=candidates.sort_values('model_mae').iloc[0];gate=config['fresh_gate']
        fraction=gate['minimum_improved_fraction'] if which=='erp' else gate['minimum_fraction_improved_ids']
        choice={'candidate':selected.model,'reference':selected.baseline,'candidate_mae':selected.model_mae,
            'reference_mae':selected.baseline_mae,'gain':selected.gain,'relative_gain':selected.relative_gain,
            'ci_low':selected.ci_low,'ci_high':selected.ci_high,'improved_ids':int(selected.improved_ids),'ids':int(selected.ids),
            'fresh_gate_passed':bool(selected.gain>=gate['minimum_absolute_gain'] and selected.improved_ids/selected.ids>=fraction and selected.ci_low>0),
            'large_gain_target_reached_on_development':bool(selected.relative_gain>=config['large_gain_target_relative']),
            'fresh_test_opened':False}
        (out/'development_selection.json').write_text(json.dumps(choice,indent=2))
    if which=='cohort4_duration':
        old=pd.read_csv(cohort4_signals.OUT/'development_cv.csv')
        m=scores.merge(old,on=['participant_id','setting','model'],validate='one_to_one',suffixes=('_new','_old'))
        assert len(m)==len(scores)==len(old) and m.query_rows_new.eq(m.query_rows_old).all() and m.train_rows_new.eq(m.train_rows_old).all()
        contrast=[]
        for (setting,name),g in m.groupby(['setting','model']):
            d=(g.mae_old-g.mae_new).to_numpy();boot=np.random.default_rng(20261112).integers(0,len(d),size=(10000,len(d)))
            lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
            contrast.append({'setting':setting,'model':name,'old_mae':g.mae_old.mean(),'new_mae':g.mae_new.mean(),
                'gain':d.mean(),'ci_low':lo,'ci_high':hi,'improved_ids':int((d>1e-12).sum())})
            if not name.startswith(('eeg_','eda_','cardio_pupil_','fusion_','metadata_')):np.testing.assert_allclose(g.mae_new,g.mae_old,atol=1e-10)
        pd.DataFrame(contrast).to_csv(out/'preprocessing_contrasts.csv',index=False)
    if which=='residual':
        ablations=[]
        for setting,g in scores.groupby('setting'):
            wide=g.pivot(index='participant_id',columns='model',values='mae')
            boot=np.random.default_rng(20261112).integers(0,len(wide),size=(10000,len(wide)))
            for name in wide:
                if '_cavity_' not in name:continue
                control=name.replace('_cavity_','_centered_');d=(wide[control]-wide[name]).to_numpy()
                lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
                ablations.append({'setting':setting,'model':name,'control':control,'gain':d.mean(),
                                  'ci_low':lo,'ci_high':hi,'improved_ids':int((d>1e-12).sum())})
        pd.DataFrame(ablations).to_csv(out/'target_ablation.csv',index=False)
    best={str(k):g.groupby('model').mae.mean().idxmin() for k,g in scores.groupby('setting')}
    result={'passed':True,'development_ids':frame.participant_id.nunique(),'development_trials':len(frame),'scores_replayed':len(scores),
        'predictions_replayed':len(replay),'best_overall':best,'source_hashes_unchanged':config['source_hashes']==study.hashes(),
        'query_target_access':'Zero-rating heads use no query targets; calibrated heads read only first ten chronological arousal ratings. Auxiliary valence is training-only in the latent study.',
        'fresh_test_opened':False,'scope':'Development-selected results only; no independent gain claim',
        'readout_environment':{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','scikit-learn']}}
    assert result['source_hashes_unchanged']
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,len(best),figsize=(7*len(best),4.8),squeeze=False)
    for ax,(setting,g) in zip(axes[0],paired.groupby('setting')):
        candidates=g.loc[~g.model.map(controls)].nsmallest(4,'model_mae')
        labels=candidates.model.str.replace('_',' ');means=candidates.gain.to_numpy()
        errors=np.vstack([means-candidates.ci_low.to_numpy(),candidates.ci_high.to_numpy()-means])
        ax.errorbar(means,np.arange(len(means)),xerr=errors,fmt='o',color='#167c80',capsize=3)
        ax.set_yticks(np.arange(len(means)),labels);ax.invert_yaxis();ax.axvline(0,color='#707b84',linewidth=1)
        ax.set_xlabel('MAE reduction versus strongest matched context control');ax.set_title(setting.replace('_',' '))
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Development only: selected candidates, descriptive paired 95% intervals',fontsize=11)
    fig.tight_layout();fig.savefig(out/'development_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2));print(paired.sort_values(['setting','model_mae']).groupby('setting').head(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',choices=['robust','latent','breathing','hierarchy','residual','multiday','expanded_modal','personalized','distribution','erp','cohort4_context','cohort4_signals','cohort4_duration','cohort4_scr','cohort4_prestimulus','cohort2_prestimulus'],required=True);args=parser.parse_args()
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        audit(args.study)
