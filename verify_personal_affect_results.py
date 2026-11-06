"""Independent LU/determinant, EM, evidence, exclusion and prediction audit."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def independent_log_evidence(covariance,residual,profile,noise,weights):
    terms=[]
    for variance,weight in zip(noise,weights):
        matrix=covariance+np.diag(variance*profile)
        sign,determinant=np.linalg.slogdet(matrix)
        assert sign>0
        terms.append(np.log(weight)-.5*(len(residual)*np.log(2*np.pi)+determinant+
            residual@np.linalg.solve(matrix,residual)))
    return float(logsumexp(terms))


def statistics_oracle(cases,model):
    expected=[]
    for case in cases:
        x,y=case['x'],case['residual'];components=[]
        for noise,weight in zip(case['noise'],case['weights']):
            matrix=case['base']+np.diag(noise*case['profile'])
            sign,determinant=np.linalg.slogdet(matrix);assert sign>0
            solved=np.linalg.solve(matrix,np.column_stack([x,y]))
            components.append({'gram':x.T@solved[:,:-1],'total':x.T@solved[:,-1],
                'constant':float(np.log(weight)-.5*(determinant+y@solved[:,-1]+len(y)*np.log(2*np.pi)))})
        expected.append({'n':len(y),'components':components})
    actual=model.sufficient_statistics(cases)
    assert len(actual)==len(expected)
    for a,b in zip(actual,expected):
        assert a['n']==b['n'] and len(a['components'])==len(b['components'])
        for aa,bb in zip(a['components'],b['components']):
            for name in ['gram','total','constant']:
                np.testing.assert_allclose(aa[name],bb[name],rtol=1e-9,atol=1e-8)
    return expected


def metric_oracle(cases,model):
    records=statistics_oracle(cases,model)
    dimension=cases[0]['x'].shape[1];eye=np.eye(dimension)
    covariance=.25*eye;trace=[]
    weight=np.asarray([1/record['n'] for record in records]);weight/=weight.sum()
    for _ in range(model.ITERATIONS):
        precision=np.linalg.solve(covariance,eye)
        sign,determinant=np.linalg.slogdet(covariance);assert sign>0
        moments=[]
        for record in records:
            terms=[];second=[]
            for component in record['components']:
                matrix=precision+component['gram']
                sign,post_det=np.linalg.slogdet(matrix);assert sign>0
                variance=np.linalg.solve(matrix,eye)
                mean=np.linalg.solve(matrix,component['total'])
                terms.append(component['constant']-.5*(determinant+post_det-component['total']@mean))
                second.append(variance+np.outer(mean,mean))
            probability=np.exp(np.asarray(terms)-logsumexp(terms))
            moments.append(sum(p*s for p,s in zip(probability,second)))
        moment=sum(p*s for p,s in zip(weight,moments))
        updated=(1-model.SHRINK)*moment+model.SHRINK*np.diag(np.diag(moment))+1e-6*eye
        updated=(updated+updated.T)/2
        trace.append(float(np.max(abs(updated-covariance))));covariance=updated
    assert np.linalg.eigvalsh(covariance).min()>0
    return covariance,trace


def geometry_oracle(train,valid,arrays,model):
    tx,vx=train.audio_row.to_numpy(dtype=int),valid.audio_row.to_numpy(dtype=int)
    values=arrays['mean'][:,:9].astype(float)
    a,b=arrays['available'][tx].copy(),arrays['available'][vx].copy()
    x,z=np.zeros((len(tx),9)),np.zeros((len(vx),9))
    center,scale=np.zeros(9),np.ones(9)
    if a.any():
        selected=values[tx[a]]
        center=selected.sum(axis=0)/int(a.sum())
        scale=np.sqrt(((selected-center)**2).sum(axis=0)/int(a.sum()))
        scale[scale<=1e-10]=1.
        x[a]=np.maximum(-5,np.minimum(5,(selected-center)/scale))/3
        z[b]=np.maximum(-5,np.minimum(5,(values[vx[b]]-center)/scale))/3
    actual=model.coordinates(arrays['mean'],tx,vx,arrays['available'])
    for aa,bb in zip(actual,(x,z,a,b,center,scale)):
        if aa.dtype==bool:np.testing.assert_array_equal(aa,bb)
        else:np.testing.assert_allclose(aa,bb,rtol=0,atol=1e-12)
    enough=int(a.sum())>=30 and train.loc[a].participant_id.nunique()>=3
    actual_x,actual_z=actual[:2]
    if not enough:
        x[:],z[:],a[:],b[:]=0,0,False,False
        actual_x,actual_z=np.zeros_like(x),np.zeros_like(z)
    return {'x':x,'z':z,'a':a,'b':b,'center':center,'scale':scale,
        'actual_x':actual_x,'actual_z':actual_z,'enough':enough}


def check_fold(run,train,valid,arrays,record):
    model=run.model;people=train.participant_id.to_numpy()
    geo=geometry_oracle(train,valid,arrays,model)
    np.testing.assert_allclose(geo['center'],record['center'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(geo['scale'],record['scale'],rtol=0,atol=1e-12)
    assert record['available_rows']==int(geo['b'].sum())
    groups=[np.flatnonzero(people==pid) for pid in sorted(np.unique(people))]
    residual=np.full(len(train),np.nan)
    for ix in groups:
        held=train.iloc[ix]
        fit=train.loc[~train.participant_id.isin(held.participant_id)&
            ~np.isin(model.content.video_keys(train.video),model.content.video_keys(held.video))]
        residual[ix]=held.rating_arousal.to_numpy(dtype=float)-model.personal.semantic_prediction(fit,held.drop(columns='rating_arousal'),'combined')
    assert np.isfinite(residual).all() and model.personal.old.array_sha(residual)==record['residual_sha256']
    raw=model.personal.semantic_prediction(train,valid.drop(columns='rating_arousal'),'combined')
    assert model.personal.old.array_sha(raw)==record['raw_sha256']
    reference=model.personal.old.fit_prior(train,residual,.1,True)
    joint,_=model.personal.fit_prior(train,residual,reference,.1)
    reference_values=np.r_[reference['mean'],reference['covariance'].ravel(),reference['profile'],reference['noise']]
    assert model.personal.old.array_sha(reference_values)==record['reference_sha256']
    assert model.personal.old.array_sha(joint['covariance'])==record['joint_covariance_sha256']
    noise,weights=model.noise_prior(reference)
    design=model.personal.design(joint,train)
    centered=residual-model.personal.old.mean_values(reference,train)
    cases=[{'x':geo['x'][ix],'base':design[ix]@joint['covariance']@design[ix].T,'residual':centered[ix],
        'profile':model.personal.profile_values(reference,train.iloc[ix]),'noise':noise,'weights':weights} for ix in groups]
    covariance,trace=metric_oracle(cases,model) if geo['enough'] else (np.zeros((9,9)),[])
    stored=np.asarray(record['metric'],dtype=float)
    np.testing.assert_allclose(covariance,stored,rtol=0,atol=1e-9)
    np.testing.assert_allclose(trace,record['em_trace'],rtol=0,atol=1e-9)
    assert set(record['signals'])=={'isotropic','learned','constant_offset'}
    max_difference=0.;kernel_difference=0.
    for name,entry in record['signals'].items():
        metric=np.eye(9) if name=='isotropic' else covariance
        kernels=[np.outer(geo['a'][ix],geo['a'][ix]).astype(float) if name=='constant_offset'
            else case['x']@metric@case['x'].T for ix,case in zip(groups,cases)]
        actual_metric=np.eye(9) if name=='isotropic' else stored
        actual_kernel=np.outer(geo['b'],geo['b']).astype(float) if name=='constant_offset' else geo['actual_z']@actual_metric@geo['actual_z'].T
        expected=np.outer(geo['b'],geo['b']).astype(float) if name=='constant_offset' else geo['z']@metric@geo['z'].T
        assert model.personal.old.array_sha(actual_kernel)==entry['validation_kernel_sha256']
        np.testing.assert_allclose(actual_kernel,expected,rtol=0,atol=1e-8)
        kernel_difference=max(kernel_difference,float(np.max(abs(actual_kernel-expected))))
        evidence=[float(np.mean([independent_log_evidence(case['base']+strength*kernel,case['residual'],
            case['profile'],case['noise'],case['weights'])/len(ix) for ix,case,kernel in zip(groups,cases,kernels)]))
            for strength in model.signal.STRENGTHS]
        max_difference=max(max_difference,float(np.max(abs(np.asarray(evidence)-entry['evidence']))))
        np.testing.assert_allclose(evidence,entry['evidence'],rtol=0,atol=1e-8)
        assert entry['strength']==model.signal.STRENGTHS[int(np.argmax(entry['evidence']))]
        index=model.signal.STRENGTHS.index(entry['strength'])
        assert evidence[index]>=max(evidence)-2e-8
    return {'max_metric_absolute_difference':float(np.max(abs(covariance-stored))),
        'max_kernel_absolute_difference':kernel_difference,'max_pertrial_evidence_absolute_difference':max_difference}


def verify_predictions(run):
    config=json.loads((run.OUT/'development_config.json').read_text())
    assert config['source_hashes']==run.hashes() and config['environment']==run.linear.policy_data.environment()
    assert run.sha(run.OUT/'preflight.json')==config['full_preflight_sha256']
    assert json.loads((run.OUT/'verification.json').read_text())['passed']
    artifacts=run.prediction_ledger()
    frame,arrays,manifest,transfer=run.load()
    records=json.loads((run.OUT/'development_diagnostics.json').read_text())
    inherited=json.loads((run.parent.OUT/'development_diagnostics.json').read_text())
    predictions=pd.read_csv(run.OUT/'development_predictions.csv')
    assert len(predictions)==11152 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id)==set(frame.participant_id) and len(records)==32
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1,9).all()
    checked=predictions.merge(frame[['participant_id','start_marker','rating_arousal']],
        on=['participant_id','start_marker'],validate='many_to_one')
    assert len(checked)==11152
    np.testing.assert_allclose(checked.target,checked.rating_arousal,rtol=0,atol=1e-12)
    references=run.parent_predictions();vk=run.model.content.video_keys
    maxima={'max_metric_absolute_difference':0.,'max_kernel_absolute_difference':0.,'max_pertrial_evidence_absolute_difference':0.}
    for pid,person in frame.groupby('participant_id'):
        record=records[pid];allocation=manifest[pid]
        assert record['allocation']==allocation
        train=frame.loc[~frame.participant_id.eq(pid)&~np.isin(vk(frame.video),vk(person.video))]
        assert run.model.content.key_sha(train)==record['training_keys_sha256']==allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']}==set(train.participant_id)
        for item in record['inner_folds']:
            held=train.loc[train.participant_id.eq(item['participant_id'])]
            inner=train.loc[~train.participant_id.eq(item['participant_id'])&~np.isin(vk(train.video),vk(held.video))]
            assert len(inner)==item['train_rows'] and inner.participant_id.nunique()==item['train_ids']
            assert run.model.content.key_sha(inner)==item['training_keys_sha256']
        for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
            assert record[key]==inherited[pid]['models']['semantic'][key]
        ordered=person.sort_values(['start_s','start_marker']).reset_index(drop=True)
        numeric=check_fold(run,train,ordered,arrays,record)
        for name,value in numeric.items():maxima[name]=max(maxima[name],value)
        video=vk(ordered.video)
        full=set(ordered.start_marker.iloc[np.arange(10,len(ordered))[~np.isin(video[10:],video[:10])]])
        common=set(allocation['query_markers'])
        sufficient=int(arrays['available'][train.audio_row.to_numpy(dtype=int)].sum())>=30
        sufficient=sufficient and train.loc[arrays['available'][train.audio_row.to_numpy(dtype=int)]].participant_id.nunique()>=3
        available=arrays['available'][ordered.audio_row.to_numpy(dtype=int)]&sufficient
        supported=run.model.personal.defaults(ordered).isin(run.model.personal.defaults(train).dropna().unique()).to_numpy()
        unsupported=set(ordered.start_marker.loc[~available|~supported])
        group=predictions.loc[predictions.participant_id.eq(pid)]
        assert group.model.nunique()==8
        for (setting,name),head in group.groupby(['setting','model']):
            query=full if setting==run.FULL else common
            assert setting in [run.FULL,run.SHARED] and set(head.start_marker)==query and len(head)==len(query)
            assert name.startswith(run.PREFIX)
            strategy,kind=name[len(run.PREFIX):].split('__')
            assert strategy in ['chronological','mse'] and kind in run.model.HEADS
            assert strategy=='chronological' or setting==run.SHARED
            chosen=transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy]==chosen and len(chosen)==len(set(chosen))==10
            lookup=ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen,'video'])).isdisjoint(vk(lookup.loc[list(query),'video']))
            if kind=='joint':
                parent=references.loc[references.participant_id.eq(pid)&references.setting.eq(setting)&references.model.eq(run.parent_name(strategy))].set_index('start_marker')
                assert len(parent)==len(head)
                np.testing.assert_allclose(head.set_index('start_marker').loc[sorted(query),'prediction'],parent.loc[sorted(query),'prediction'],rtol=0,atol=1e-12)
            else:
                ref=group.loc[group.setting.eq(setting)&group.model.eq(run.PREFIX+strategy+'__joint')].set_index('start_marker')
                fallback=query if record['signals'][kind]['strength']==0 else query&unsupported
                if fallback:
                    np.testing.assert_array_equal(head.set_index('start_marker').loc[sorted(fallback),'prediction'],ref.loc[sorted(fallback),'prediction'])
        print('Independent personal affect',pid,flush=True)
    scores=predictions.assign(error=abs(predictions.target-predictions.prediction)).groupby(run.KEYS[:-1],as_index=False).error.mean().rename(columns={'error':'mae'})
    saved=pd.read_csv(run.OUT/'development_cv.csv')
    match=scores.merge(saved,on=run.KEYS[:-1],validate='one_to_one',suffixes=('_new','_saved'))
    assert len(match)==len(scores)==len(saved)==384
    np.testing.assert_allclose(match.mae_new,match.mae_saved,rtol=0,atol=1e-12)
    assert config['source_hashes']==run.hashes() and artifacts==run.prediction_ledger()
    assert run.sha(run.OUT/'preflight.json')==config['full_preflight_sha256']
    return {'passed':True,'official_targets_verified':11152,'new_scores_recomputed':384,
        'all_outer_inner_ID_everyvideo_keys_and_own10_query_budgets_verified':True,
        'all_semantic_parent_signatures_and_joint_predictions_verified':True,
        'TRAINgeometry_and_all20weighted_noise_mixture_EM_updates_independently_recomputed':True,
        'all_training_sufficient_statistics_and_all_strength_evidence_verified':True,
        'numerical_maxima':maxima,'all_zero_missing_unsupported_fallbacks_exact':True,
        'immutable_prediction_artifacts_sha256':artifacts,'source_environment_unchanged':True,
        'closed_or_reserved_ids_scored':False,'final_control_comparison_pending':True}
