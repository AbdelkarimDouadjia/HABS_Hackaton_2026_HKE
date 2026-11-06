"""Cohort-2-only fitting/tuning for ECG/pupil additions; human cross-cohort links unknown."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from cardio_pupil import ECG_COLS,PUPIL_COLS,REL_PUPIL_COLS
from audit_labels import reconcile,analysis_labels
from improve_models import strict_training,compare
from participant_study import chronological,query_mask,calibrated
from signal_study import GROUPS as BASE_GROUPS

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/new_modalities'
GROUPS={'base':BASE_GROUPS['fusion'],'ecg':ECG_COLS+['ecg_quality'],
        'pupil':PUPIL_COLS+['pupil_quality'],'relative':REL_PUPIL_COLS+['pupil_quality']}
GROUPS['new']=GROUPS['ecg']+GROUPS['pupil']
GROUPS['all']=GROUPS['base']+GROUPS['new']
GROUPS['quality']=['clean_eeg_quality','clean_gsr_quality','ecg_quality','pupil_quality']
CANDIDATES=['training_mean','training_median','base_1000','ecg_100','ecg_1000','pupil_100','pupil_1000',
            'relative_1000','new_100','new_1000','all_100','all_1000','new_svr','late','quality_1000','base_hgb','new_hgb','all_hgb']
BASELINES=['training_mean','training_median','base_1000','ecg_1000','pupil_1000','relative_1000','new_1000','all_1000','quality_1000','base_hgb','new_hgb','all_hgb']
CAL_BASELINES=['base_1000','ecg_1000','pupil_1000','new_1000','all_1000','quality_1000','base_hgb','new_hgb','all_hgb']


def hashes():
    names=['modal_study.py','cardio_pupil.py','clean_signals.py','cohort_audit.py','signal_study.py',
           'participant_study.py','improve_models.py','process.py','enhanced_features.py','audit_labels.py','modalities_protocol.json']
    return {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}


def reservation():return json.loads((ROOT/'modalities_protocol.json').read_text())


def download():
    from huggingface_hub import snapshot_download
    p=reservation();paths=['markers.csv','labels_train.csv','participants_train.csv']
    for person in p['cohort2_train_ids']+p['cohort2_test_ids']:
        prefix=f'PREPROCESSED/{person}/{person}_day-1'
        paths.extend([prefix+'_metadata.json',prefix+'_task-emotion-video_multimodal.bdf',prefix+'_task-emotion-video_multimodal.record_map'])
    snapshot_download(p['repository'],repo_type='dataset',revision=p['revision'],local_dir=ROOT/'sample',allow_patterns=paths,max_workers=3)


def extract_stage(test=False):
    from clean_signals import extract_clean
    from cardio_pupil import extract
    p=reservation()
    if test:
        plan=json.loads((OUT/'study_plan.json').read_text());assert plan['source_hashes']==hashes()
    for person in p['cohort2_test_ids' if test else 'cohort2_train_ids']:
        extract_clean(ROOT/'sample',[person],OUT/'base')
        extract(ROOT/'sample',[person],OUT/'features')


def load_frame(ids,cohort):
    base_dir=ROOT/'out/signal_audit/features' if cohort==1 else OUT/'base'
    extra_sig=hashlib.sha256((ROOT/'cardio_pupil.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    base_sig=hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['clean_signals.py','process.py','enhanced_features.py'])).hexdigest()
    base=[];extra=[]
    for person in ids:
        assert json.loads((OUT/'features'/f'{person}.json').read_text())['source']==extra_sig, 'Stale ECG/pupil feature cache'
        assert json.loads((base_dir/f'{person}.json').read_text())['source_hash']==base_sig, 'Stale base feature cache'
        base.append(pd.read_csv(base_dir/f'{person}.csv'));extra.append(pd.read_csv(OUT/'features'/f'{person}.csv'))
    base=pd.concat(base,ignore_index=True);extra=pd.concat(extra,ignore_index=True)
    keys=['participant_id','day','start_marker']
    audited=reconcile(base,ROOT/'sample')
    result=analysis_labels(audited,'official_csv').copy()
    assert result.cohort.eq(cohort).all() and result.timing_error_s.le(.05).all()
    assert result.metadata_video.notna().all()
    before=len(result)
    extra=extra.rename(columns={'start_s':'extra_start_s','end_s':'extra_end_s'})
    result=result.merge(extra[keys+['extra_start_s','extra_end_s']+GROUPS['new']],on=keys,how='left',validate='one_to_one',indicator=True)
    assert result._merge.eq('both').all() and len(result)==before
    np.testing.assert_allclose(result.start_s,result.extra_start_s,atol=1e-8)
    np.testing.assert_allclose(result.end_s,result.extra_end_s,atol=1e-8)
    result=result.drop(columns='_merge')
    assert set(result.participant_id)==set(ids) and result.cohort.eq(cohort).all()
    return result


def predict(name,train,test):
    if name=='training_mean':return np.full(len(test),train.rating_arousal.mean())
    if name=='training_median':return np.full(len(test),train.rating_arousal.median())
    if name=='late':return .5*predict('base_1000',train,test)+.5*predict('new_1000',train,test)
    group,parameter=name.split('_');columns=GROUPS[group]
    if parameter=='hgb':
        estimator=HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,max_iter=100,
            max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=10,max_bins=32,early_stopping=False,random_state=20261110)
    else:estimator=SVR(C=1.,epsilon=.2,gamma='scale') if parameter=='svr' else Ridge(alpha=float(parameter))
    model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),estimator)
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean()
    step=list(model.named_steps)[-1]
    # Histogram trees use trial weighting; weighted absolute-error histograms were prohibitively slow.
    fit_args={} if parameter=='hgb' else {step+'__sample_weight':weights}
    model.fit(train[columns].to_numpy(),train.rating_arousal.to_numpy(),**fit_args)
    return np.clip(model.predict(test[columns].to_numpy()),1,9)


def select(pool):
    rows=[]
    for person in sorted(pool.participant_id.unique()):
        valid=chronological(pool.loc[pool.participant_id==person]);train=strict_training(pool,valid)
        y=valid.rating_arousal.to_numpy();q=query_mask(valid)
        for name in CANDIDATES:
            pred=predict(name,train,valid)
            rows.append({'validation_id':person,'candidate':name,'setting':'zero','mae':np.mean(abs(y-pred)),
                         'train_rows':len(train),'validation_rows':len(valid)})
            if q.any():
                cp=calibrated(pred,y[:5],5)[q]
                rows.append({'validation_id':person,'candidate':name,'setting':'calibrated','mae':np.mean(abs(y[5:][q]-cp)),
                             'train_rows':len(train),'validation_rows':int(q.sum())})
    scores=pd.DataFrame(rows)
    winners={s:g.groupby('candidate').mae.mean().reindex(CANDIDATES).idxmin() for s,g in scores.groupby('setting')}
    return winners,scores


def freeze():
    p=reservation();config=json.loads((OUT/'cohort2_development_config.json').read_text())
    assert config['source_hashes']==hashes()
    identity=json.loads((OUT/'identity_audit.json').read_text())
    assert identity['train_test_id_overlap']==0 and identity['fit_tune_cohort']==2
    plan={**p,'source_hashes':hashes(),'candidates':CANDIDATES,'baselines':BASELINES,
          'primary':'Zero-rating selected procedure compared with training mean, training median and fixed EEG/EDA baseline; a gain over EEG/EDA alone is not evidence of added physiology if either constant predictor explains it.',
          'secondary':'Five known chronological ratings, fixed k=5; exclude calibration video IDs from query set; compare with calibration-only mean and median priors on identical queries.',
          'selection':'Only cohort-2 training IDs enter fitting, imputation, scaling and LOPO tuning; for each test ID remove all its video IDs from training pool before inner selection; inner validation videos also excluded.',
          'pupil_timing':'Estimated uniform reconstruction from record-map effective sampling rate/onset/TotalSamples, matching organizer approach; missing native tail samples are not stretched/interpolated.',
          'identity_limit':identity['interpretation'],'cohort1_parameter_rows':0,
          'caution':'Different global release IDs do not prove distinct humans across cohorts; earlier cohort-1 engineering data may contain returning cohort-2 test people. No biometric matching or demographic identity inference performed.'}
    path=OUT/'study_plan.json'
    if path.exists():assert json.loads(path.read_text())==plan,'Frozen procedure changed'
    else:
        assert all(not (OUT/'features'/f'{p}.csv').exists() and not (OUT/'base'/f'{p}.csv').exists() for p in plan['cohort2_test_ids'])
        path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
        folder=OUT/'frozen_source';folder.mkdir(exist_ok=True)
        for name in plan['source_hashes']:(folder/name).write_bytes((ROOT/name).read_bytes())
    print('Cohort-2 procedure frozen before test signal extraction/scoring',flush=True)


def final():
    plan=json.loads((OUT/'study_plan.json').read_text());assert plan['source_hashes']==hashes()
    train=load_frame(plan['cohort2_train_ids'],2);test=load_frame(plan['cohort2_test_ids'],2)
    train.to_csv(OUT/'train_features.csv',index=False);test.to_csv(OUT/'test_features.csv',index=False)
    assert set(train.participant_id).isdisjoint(test.participant_id) and train.cohort.eq(2).all()
    rows=[];choices=[];splits=[]
    def record(setting,person,table,model,prediction):
        for (_,trial),v in zip(table.iterrows(),prediction):
            rows.append({'setting':setting,'participant_id':person,'start_marker':trial.start_marker,'model':model,
                         'target':trial.rating_arousal,'prediction':float(v),'missing_gsr_fraction':0})
    for person in plan['cohort2_test_ids']:
        valid=chronological(test.loc[test.participant_id==person]);pool=strict_training(train,valid)
        assert pool.cohort.eq(2).all()
        winners,scores=select(pool);scores.to_csv(OUT/f'inner_{person}.csv',index=False)
        choices.append({'participant_id':person,**winners,'train_rows':len(pool),'test_rows':len(valid)})
        q=query_mask(valid);queries=valid.iloc[5:].loc[q]
        splits.append({'test_id':person,'train_ids':sorted(pool.participant_id.unique().tolist()),'train_videos':sorted(pool.video.unique().tolist()),
                       'test_videos':sorted(valid.video.unique().tolist()),'calibration_markers':valid.start_marker.iloc[:5].tolist()})
        pred={name:predict(name,pool,valid) for name in set(BASELINES+list(winners.values()))}
        for name in BASELINES:record('zero',person,valid,name,pred[name])
        record('zero',person,valid,'selected',pred[winners['zero']])
        targets=valid.rating_arousal.iloc[:5].to_numpy()
        cp={'selected':calibrated(pred[winners['calibrated']],targets,5)[q],
            'calibration_shrunk_mean':calibrated(pred['training_mean'],targets,5)[q],
            'calibration_shrunk_median':calibrated(pred['training_median'],targets,5)[q],
            'training_mean':pred['training_mean'][5:][q],'zero_selected':pred[winners['zero']][5:][q]}
        for name in CAL_BASELINES:
            cp[name]=calibrated(pred[name],targets,5)[q]
        for name,v in cp.items():record('calibrated',person,queries,name,v)
        print('Cohort2 final',person,winners,'trials',len(valid),'queries',len(queries),flush=True)
    predictions=pd.DataFrame(rows);predictions.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(OUT/'selections.csv',index=False)
    (OUT/'split_audit.json').write_text(json.dumps(splits,indent=2),encoding='utf-8')
    for setting,group in predictions.groupby('setting'):
        _,folds,summary,paired=compare(group)
        for name,frame in [('folds',folds),('summary',summary),('paired',paired)]:frame.to_csv(OUT/f'{setting}_{name}.csv',index=False)
        print(setting,summary[['model','participant_macro_mae']].to_string(index=False),flush=True)
    (OUT/'run_config.json').write_text(json.dumps({'plan':plan,'source_hashes':hashes(),'train_trials':len(train),'test_trials':len(test),
        'query_trials':int(((predictions.setting=='calibrated')&(predictions.model=='selected')).sum())},indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['download','extract-train','engineering','train','freeze','extract-test','final'],default='engineering')
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        OUT.mkdir(parents=True,exist_ok=True)
        p=reservation()
        if a.stage in ('engineering','train'):
            ids=p['engineering_ids'] if a.stage=='engineering' else p['cohort2_train_ids'];cohort=1 if a.stage=='engineering' else 2
            frame=load_frame(ids,cohort);prefix='cohort1_engineering' if cohort==1 else 'cohort2_development'
            frame.to_csv(OUT/(prefix+'_features.csv'),index=False)
            winners,scores=select(frame);scores.to_csv(OUT/(prefix+'_cv.csv'),index=False)
            (OUT/(prefix+'_config.json')).write_text(json.dumps({'winners':winners,'source_hashes':hashes(),'cohort':cohort},indent=2))
            print(prefix,winners,flush=True);print(scores.groupby(['setting','candidate']).mae.mean().to_string(),flush=True)
        elif a.stage=='freeze':freeze()
        elif a.stage=='download':download()
        elif a.stage.startswith('extract-'):extract_stage(test=a.stage=='extract-test')
        else:final()
