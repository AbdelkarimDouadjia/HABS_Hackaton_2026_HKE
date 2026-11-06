"""Independent feature geometry, weighted least squares and held-ID result audit."""
from collections import Counter
import json
import numpy as np
import pandas as pd


def labels_oracle(frame,group):
    column='pre_default' if group=='default' else 'intended_emotion'
    values=[None if pd.isna(value) or str(value).strip()=='' else str(value).strip().lower() for value in frame[column]]
    return pd.Series(values,index=frame.index,dtype='string')


def solve_oracle(x,z,y,people,alphas):
    count=Counter(people)
    weight=np.asarray([1/count[pid] for pid in people],dtype=float)
    weight*=len(weight)/weight.sum()
    root=np.sqrt(weight)
    weighted=x*root[:,None]
    gram=weighted.T@weighted;total=weighted.T@(root*y)
    return {alpha:z@np.linalg.solve(gram+alpha*np.eye(x.shape[1]),total) for alpha in alphas}


def design_oracle(values,category,levels,offset=False):
    onehot=np.asarray([[value==level for level in levels] for value in category],dtype=float)
    if offset:extra=onehot*3
    else:extra=np.column_stack([values*onehot[:,i,None] for i in range(len(levels))])
    return np.column_stack([values,extra])/np.sqrt(2)


def means_oracle(train,hidden,arrays,model):
    sem_fit=model.personal.semantic_prediction(train,train,'combined')
    sem_hidden=model.personal.semantic_prediction(train,hidden,'combined')
    y=train.rating_arousal.to_numpy(dtype=float)-sem_fit
    tx,vx=train.audio_row.to_numpy(dtype=int),hidden.audio_row.to_numpy(dtype=int)
    people=train.participant_id.to_numpy()
    a=np.flatnonzero(arrays['available'][tx]);b=np.flatnonzero(arrays['available'][vx])
    active=len(a)>=30 and len(set(people[a]))>=3 and len(b)>0
    geometry={'image_center':None,'image_scale':None,'groups':{}}
    raw={'semantic':sem_hidden};availability={'semantic':np.ones(len(hidden),dtype=bool)}
    fallback={'semantic':np.zeros(len(hidden),dtype=bool)}
    fitted=None
    if active:
        selected=arrays['mean'][tx[a],:9].astype(float)
        center=selected.sum(axis=0)/len(selected)
        scale=np.sqrt(((selected-center)**2).sum(axis=0)/len(selected))
        scale[scale<=1e-10]=1.
        geometry.update(image_center=center.tolist(),image_scale=scale.tolist())
        x=(selected-center)/scale
        z=(arrays['mean'][vx[b],:9]-center)/scale
        fitted=solve_oracle(x,z,y[a],people[a],model.ALPHAS)
    for alpha in model.ALPHAS:
        value=sem_hidden.copy();present=np.zeros(len(hidden),dtype=bool)
        if fitted is not None:value[b]+=fitted[alpha];present[b]=True
        name=f'global_a{alpha:g}';raw[name]=value;availability[name]=present;fallback[name]=np.zeros(len(hidden),dtype=bool)
    for group in ['intended','default']:
        detail={'levels':[],'fit_rows':0,'fit_ids':0,'performed':False}
        predictions=None;offsets=None
        if active:
            training=labels_oracle(train,group).iloc[a]
            levels=sorted({str(value) for value in training.dropna()})
            known=np.asarray([not pd.isna(value) and str(value) in levels for value in training],dtype=bool)
            valid=labels_oracle(hidden,group).iloc[b]
            known_query=np.asarray([not pd.isna(value) and str(value) in levels for value in valid],dtype=bool)
            detail.update(levels=levels,fit_rows=int(known.sum()),fit_ids=len(set(people[a][known])))
            if known.sum()>=30 and len(set(people[a][known]))>=3 and known_query.any():
                labels=training.iloc[np.flatnonzero(known)].tolist();held=valid.iloc[np.flatnonzero(known_query)].tolist()
                predictions=solve_oracle(design_oracle(x[known],labels,levels),
                    design_oracle(z[known_query],held,levels),y[a][known],people[a][known],model.ALPHAS)
                offsets=solve_oracle(design_oracle(x[known],labels,levels,True),
                    design_oracle(z[known_query],held,levels,True),y[a][known],people[a][known],model.ALPHAS)
                detail['performed']=True
        geometry['groups'][group]=detail
        for kind,prediction in [(group,predictions),(group+'_offset',offsets)]:
            for alpha in model.ALPHAS:
                value=raw[f'global_a{alpha:g}'].copy();missing_group=np.ones(len(hidden),dtype=bool)
                if prediction is not None:
                    positions=b[known_query];value[positions]=sem_hidden[positions]+prediction[alpha];missing_group[positions]=False
                name=f'{kind}_a{alpha:g}';raw[name]=value;availability[name]=availability[f'global_a{alpha:g}'].copy();fallback[name]=missing_group
    assert set(raw)==set(model.MEANS)
    return raw,availability,fallback,geometry


def check_geometry(actual,expected):
    assert actual['groups']==expected['groups']
    for field in ['image_center','image_scale']:
        if expected[field] is None:assert actual[field] is None
        else:np.testing.assert_allclose(actual[field],expected[field],rtol=0,atol=1e-12)


def check_details(train,hidden,arrays,model,stored_geometry):
    expected,available,fallback,geometry=means_oracle(train,hidden,arrays,model)
    actual,production_available,production_fallback,production_geometry=model.mean_details(train,hidden,arrays)
    check_geometry(production_geometry,geometry);check_geometry(stored_geometry,geometry)
    difference=0.
    for name in model.MEANS:
        np.testing.assert_allclose(actual[name],expected[name],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(production_available[name],available[name])
        np.testing.assert_array_equal(production_fallback[name],fallback[name])
        difference=max(difference,float(np.max(abs(actual[name]-expected[name]))))
    return actual,available,fallback,difference


def check_fold(run,train,valid,arrays,record):
    model=run.model
    raw,available,fallback,maximum=check_details(train,valid.drop(columns='rating_arousal'),arrays,model,record['feature_geometry'])
    for name in model.MEANS:
        assert model.personal.old.array_sha(raw[name])==record['models'][name]['raw_sha256']
        assert int(available[name].sum())==record['models'][name]['available_rows']
        assert int(fallback[name].sum())==record['models'][name]['fallback_global_rows']
    people=train.participant_id.to_numpy();residuals={name:np.full(len(train),np.nan) for name in model.MEANS}
    inner_records={item['participant_id']:item for item in record['inner_folds']}
    for pid in sorted(np.unique(people)):
        ix=np.flatnonzero(people==pid);held=train.iloc[ix]
        fit=train.loc[~train.participant_id.eq(pid)&~np.isin(model.video_keys(train.video),model.video_keys(held.video))]
        expected,_,_,difference=check_details(fit,held.drop(columns='rating_arousal'),arrays,model,inner_records[pid]['feature_geometry'])
        maximum=max(maximum,difference)
        for name in model.MEANS:residuals[name][ix]=held.rating_arousal.to_numpy(dtype=float)-expected[name]
    for name in model.MEANS:
        assert np.isfinite(residuals[name]).all()
        assert model.personal.old.array_sha(residuals[name])==record['models'][name]['residual_sha256']
    return available,fallback,maximum


def verify_predictions(run):
    config=json.loads((run.OUT/'development_config.json').read_text())
    assert config['source_hashes']==run.hashes() and config['environment']==run.policy_data.environment()
    assert run.sha(run.OUT/'preflight.json')==config['full_preflight_sha256']
    assert json.loads((run.OUT/'verification.json').read_text())['passed']
    artifacts=run.prediction_ledger()
    frame,arrays,manifest,transfer=run.load()
    records=json.loads((run.OUT/'development_diagnostics.json').read_text())
    historic=json.loads((run.parent.OUT/'development_diagnostics.json').read_text())
    predictions=pd.read_csv(run.OUT/'development_predictions.csv')
    assert len(predictions)==run.NEW_ROWS and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id)==set(frame.participant_id) and len(records)==68
    assert predictions.prediction.between(1,9).all() and np.isfinite(predictions.prediction).all()
    targets=predictions.merge(frame[['participant_id','start_marker','rating_arousal']],
        on=['participant_id','start_marker'],validate='many_to_one')
    assert len(targets)==run.NEW_ROWS
    np.testing.assert_allclose(targets.target,targets.rating_arousal,rtol=0,atol=1e-12)
    maximum=0.;vk=run.model.video_keys
    for pid,person in frame.groupby('participant_id'):
        record,allocation=records[pid],manifest[pid]
        assert record['allocation']==allocation==transfer[pid]['allocation']
        train=frame.loc[~frame.participant_id.eq(pid)&~np.isin(vk(frame.video),vk(person.video))]
        assert run.model.key_sha(train)==record['training_keys_sha256']==allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']}==set(train.participant_id)
        for item in record['inner_folds']:
            held=train.loc[train.participant_id.eq(item['participant_id'])]
            fit=train.loc[~train.participant_id.eq(item['participant_id'])&~np.isin(vk(train.video),vk(held.video))]
            assert len(fit)==item['train_rows'] and fit.participant_id.nunique()==item['train_ids']
            assert run.model.key_sha(fit)==item['training_keys_sha256']
        assert set(record['models'])==set(run.model.MEANS)
        for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
            assert record['models']['semantic'][key]==historic[pid]['models']['semantic'][key]
        ordered=person.sort_values(['start_s','start_marker']).reset_index(drop=True)
        available,fallback,difference=check_fold(run,train,ordered,arrays,record)
        maximum=max(maximum,difference)
        video=vk(ordered.video)
        full=set(ordered.start_marker.iloc[np.arange(10,len(ordered))[~np.isin(video[10:],video[:10])]])
        common=set(allocation['query_markers']);group=predictions.loc[predictions.participant_id.eq(pid)]
        assert group.model.nunique()==320
        for (setting,name),head in group.groupby(['setting','model']):
            query=full if setting==run.FULL else common
            assert setting in [run.FULL,run.SHARED] and len(head)==len(query) and set(head.start_marker)==query
            assert name.startswith(run.PREFIX)
            strategy,mean,style=name[len(run.PREFIX):].split('__')
            assert strategy in run.STRATEGIES and mean in run.model.MEANS and style in run.model.STYLES
            assert strategy=='chronological' or setting==run.SHARED
            chosen=transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy]==chosen and len(chosen)==len(set(chosen))==10
            lookup=ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen,'video'])).isdisjoint(vk(lookup.loc[list(query),'video']))
            if mean=='semantic':continue
            index={int(marker):i for i,marker in enumerate(ordered.start_marker)}
            positions=[index[int(marker)] for marker in sorted(query)]
            current=head.set_index('start_marker').loc[sorted(query),'prediction']
            spec=run.model.MEANS[mean];kind,alpha=spec
            if kind!='global':
                take=np.asarray(fallback[mean])[positions]
                reference=group.loc[group.setting.eq(setting)&group.model.eq(run.PREFIX+strategy+f'__global_a{alpha:g}__'+style)].set_index('start_marker')
                if take.any():np.testing.assert_array_equal(current.to_numpy()[take],reference.loc[sorted(query),'prediction'].to_numpy()[take])
            missing=~np.asarray(available[mean])[positions]
            reference=group.loc[group.setting.eq(setting)&group.model.eq(run.PREFIX+strategy+'__semantic__'+style)].set_index('start_marker')
            if missing.any():np.testing.assert_array_equal(current.to_numpy()[missing],reference.loc[sorted(query),'prediction'].to_numpy()[missing])
        print('Independent conditional cue',pid,'max_raw_difference',maximum,flush=True)
    semantic=predictions.loc[predictions.model.str.contains('__semantic__')].copy()
    semantic['model']=[run.parent_name(name[len(run.PREFIX):].split('__')[0],name.rsplit('__',1)[1]) for name in semantic.model]
    reference=run.parent_predictions()
    match=semantic.merge(reference,on=run.KEYS,validate='one_to_one',suffixes=('_new','_old'))
    assert len(match)==len(semantic)==len(reference)==60328
    for name in ['target','prediction']:np.testing.assert_allclose(match[name+'_new'],match[name+'_old'],rtol=0,atol=1e-12)
    scores=predictions.assign(error=abs(predictions.target-predictions.prediction)).groupby(run.KEYS[:-1],as_index=False).error.mean().rename(columns={'error':'mae'})
    saved=pd.read_csv(run.OUT/'development_cv.csv')
    match=scores.merge(saved,on=run.KEYS[:-1],validate='one_to_one',suffixes=('_new','_saved'))
    assert len(match)==len(scores)==len(saved)==run.SCORE_ROWS
    np.testing.assert_allclose(match.mae_new,match.mae_saved,rtol=0,atol=1e-12)
    assert config['source_hashes']==run.hashes() and artifacts==run.prediction_ledger()
    assert run.sha(run.OUT/'preflight.json')==config['full_preflight_sha256']
    return {'passed':True,'official_targets_verified':run.NEW_ROWS,'scores_independently_recomputed':run.SCORE_ROWS,
        'all68outer_inner_geometry_vocabulary_and_weighted_regressions_independently_verified':True,
        'maximum_independent_raw_mean_difference':maximum,'all_nested_fullmean_residual_hashes_reconstructed':True,
        'all_outer_inner_ID_everyvideo_keys_5own10budgets_querysets_verified':True,
        'all3507trials_retained_exact_unknown_and_missing_fallbacks_verified':True,
        'SEM4signatures_and60328parentSEMpredictions_match':True,
        'source_environment_unchanged':True,'closed_or_reserved_ids_scored':False,
        'immutable_prediction_artifacts_sha256':artifacts,'final_control_comparison_pending':True}
