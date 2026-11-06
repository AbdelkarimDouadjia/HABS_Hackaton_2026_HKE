"""Replay the cohort-2 evaluation and plot development signal diagnostics."""
import argparse
import hashlib
import json
import itertools

import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits

from cardio_pupil import ecg_features
from modal_study import OUT,ROOT,BASELINES,CAL_BASELINES,CANDIDATES,hashes,predict
from improve_models import strict_training,compare,SEED
from participant_study import chronological,query_mask,calibrated
from process import paired_intervals


def audit():
    config=json.loads((OUT/'run_config.json').read_text());plan=config['plan']
    assert config['source_hashes']==plan['source_hashes']==hashes()
    for name,digest in plan['source_hashes'].items():
        assert hashlib.sha256((OUT/'frozen_source'/name).read_bytes()).hexdigest()==digest
    frozen_at=(OUT/'study_plan.json').stat().st_mtime_ns
    assert all((OUT/folder/f'{pid}.csv').stat().st_mtime_ns>=frozen_at
               for pid in plan['cohort2_test_ids'] for folder in ['base','features'])
    train=pd.read_csv(OUT/'train_features.csv');test=pd.read_csv(OUT/'test_features.csv')
    assert set(train.participant_id)==set(plan['cohort2_train_ids']) and train.participant_id.nunique()==24
    assert set(test.participant_id)==set(plan['cohort2_test_ids']) and test.participant_id.nunique()==16
    assert train.cohort.eq(2).all() and test.cohort.eq(2).all()
    assert set(train.participant_id).isdisjoint(test.participant_id)
    pred=pd.read_csv(OUT/'predictions.csv');choices=pd.read_csv(OUT/'selections.csv').set_index('participant_id')
    assert pred.prediction.between(1,9).all() and np.isfinite(pred.prediction).all()
    assert not pred.duplicated(['setting','participant_id','start_marker','model']).any()
    assert set(pred.participant_id)==set(plan['cohort2_test_ids'])
    official=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    official=official.loc[official.day.eq(1)&official.cohort.eq(2),['participant_id','start_marker','rating_arousal','video']]
    for frame in [train,test]:
        joined=frame.merge(official,on=['participant_id','start_marker'],validate='one_to_one',suffixes=('','_official'))
        assert len(joined)==len(frame)
        np.testing.assert_allclose(joined.rating_arousal,joined.rating_arousal_official)
        assert joined.video.eq(joined.video_official).all() and joined.timing_error_s.le(.05).all()
    coverage=[];exclusions=[]
    markers=pd.read_csv(ROOT/'sample/markers.csv');markers=markers.loc[markers['Start Marker']>=10100]
    ends=dict(zip(markers['Start Marker'],markers['End Marker']))
    for person in plan['cohort2_train_ids']+plan['cohort2_test_ids']:
        features=pd.read_csv(OUT/'base'/f'{person}.csv')
        rated=official.loc[official.participant_id.eq(person)&official.rating_arousal.between(1,9)]
        matched=set(features.start_marker)&set(rated.start_marker)
        frame=train if person in plan['cohort2_train_ids'] else test
        assert set(frame.loc[frame.participant_id.eq(person),'start_marker'])==matched
        coverage.append({'participant_id':person,'partition':'train' if person in plan['cohort2_train_ids'] else 'test',
                         'eligible_windows':len(features),'valid_official_rows':len(rated),'evaluated_trials':len(matched),
                         'eligible_windows_without_official_rating':len(set(features.start_marker)-set(rated.start_marker)),
                         'official_markers_without_eligible_window':';'.join(map(str,sorted(set(rated.start_marker)-set(features.start_marker))))})
        path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        mapping=json.loads(path.with_suffix('.record_map').read_text())['stream_map']['0']['eeg']
        first=mapping['channel_indices'][0] if 'channel_indices' in mapping else mapping['channel_ranges'][0]
        with pyedflib.EdfReader(str(path)) as r:
            on,_,codes=r.readAnnotations();intervals={m:(s,e) for s,e,m in paired_intervals(on,codes,ends)}
            g=r.getSignalLabels().index('GSR')
            duration=min(r.getNSamples()[first]/r.getSampleFrequency(first),r.getNSamples()[g]/r.getSampleFrequency(g))
        for marker in set(rated.start_marker)-set(features.start_marker):
            reason='no paired video marker'
            if marker in intervals:
                s,e=intervals[marker]
                reason='; '.join(msg for bad,msg in [(s<2,'less than 2 s pre-video baseline'),(e-s<9.9,'paired interval shorter than 9.9 s'),(s+10>duration,'incomplete 10 s signal window')] if bad)
                assert reason,'An official rated window was dropped without a documented eligibility reason'
            exclusions.append({'participant_id':person,'start_marker':marker,'reason':reason})
    pd.DataFrame(coverage).to_csv(OUT/'label_coverage.csv',index=False)
    pd.DataFrame(exclusions,columns=['participant_id','start_marker','reason']).to_csv(OUT/'window_exclusions.csv',index=False)
    for label,frame in [('train',train),('test',test)]:
        frame.groupby('participant_id')[['clean_eeg_quality','clean_gsr_quality','ecg_quality','pupil_quality']].mean().to_csv(OUT/f'{label}_sensor_quality.csv')
    joined=pred.merge(test[['participant_id','start_marker','rating_arousal']],on=['participant_id','start_marker'],how='left',validate='many_to_one')
    np.testing.assert_allclose(joined.target,joined.rating_arousal)
    for split in json.loads((OUT/'split_audit.json').read_text()):
        person=split['test_id'];v=chronological(test.loc[test.participant_id==person]);t=strict_training(train,v)
        assert t.cohort.eq(2).all() and person not in set(t.participant_id)
        assert set(t.participant_id)==set(split['train_ids']) and set(t.video)==set(split['train_videos'])
        assert set(t.video).isdisjoint(v.video) and set(v.video)==set(split['test_videos'])
        assert v.start_marker.iloc[:5].tolist()==split['calibration_markers']
        q=query_mask(v);queries=v.iloc[5:].loc[q]
        assert set(queries.video).isdisjoint(v.video.iloc[:5])
        scores=pd.read_csv(OUT/f'inner_{person}.csv')
        assert set(scores.validation_id)==set(t.participant_id)
        assert not scores.duplicated(['validation_id','setting','candidate']).any()
        for pid,g in scores.groupby('validation_id'):
            inner_v=chronological(t.loc[t.participant_id==pid]);inner_t=strict_training(t,inner_v)
            assert inner_t.cohort.eq(2).all() and set(inner_t.video).isdisjoint(v.video)
            assert g.train_rows.eq(len(inner_t)).all()
            for setting,gg in g.groupby('setting'):
                assert set(gg.candidate)==set(CANDIDATES)
                assert gg.validation_rows.eq(len(inner_v) if setting=='zero' else int(query_mask(inner_v).sum())).all()
        for setting,g in scores.groupby('setting'):
            assert g.groupby('candidate').mae.mean().reindex(CANDIDATES).idxmin()==choices.loc[person,setting]
        names=set(BASELINES+choices.loc[person,['zero','calibrated']].tolist())
        predictions={name:predict(name,t,v) for name in names}
        zero={name:predictions[name] for name in BASELINES}
        zero['selected']=predictions[choices.loc[person,'zero']]
        cal={'selected':calibrated(predictions[choices.loc[person,'calibrated']],v.rating_arousal.iloc[:5].to_numpy(),5)[q],
             'calibration_shrunk_mean':calibrated(predictions['training_mean'],v.rating_arousal.iloc[:5].to_numpy(),5)[q],
             'calibration_shrunk_median':calibrated(predictions['training_median'],v.rating_arousal.iloc[:5].to_numpy(),5)[q],
             'training_mean':predictions['training_mean'][5:][q],'zero_selected':zero['selected'][5:][q]}
        for name in CAL_BASELINES:
            cal[name]=calibrated(predictions[name],v.rating_arousal.iloc[:5].to_numpy(),5)[q]
        for setting,expected,table in [('zero',zero,v),('calibrated',cal,queries)]:
            saved=pred.loc[pred.participant_id.eq(person)&pred.setting.eq(setting)]
            assert set(saved.model)==set(expected)
            for name,values in expected.items():
                rows=saved.loc[saved.model.eq(name)]
                np.testing.assert_array_equal(rows.start_marker,table.start_marker)
                np.testing.assert_allclose(rows.prediction,values,atol=1e-10)
    for setting,g in pred.groupby('setting'):
        _,folds,summary,paired=compare(g)
        for name,recomputed in [('folds',folds),('summary',summary),('paired',paired)]:
            pd.testing.assert_frame_equal(pd.read_csv(OUT/f'{setting}_{name}.csv'),recomputed.reset_index(drop=True),check_dtype=False)
    report={'passed':True,'train_participants':24,'test_participants':16,'train_trials':len(train),'test_trials':len(test),
            'query_trials':config['query_trials'],'predictions_replayed':len(pred),'official_targets_verified':True,
            'all_fits_and_inner_tuning_cohort2_only':True,'participant_and_video_separation':True,
            'calibration_query_video_separation':True,'source_hashes_frozen':True,'test_features_postdate_freeze':True,
            'global_human_overlap_verified':False,'identity_limit':plan['identity_limit']}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def diagnostics():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ids=['P001','P028','P084','P113','P150','P175']
    fig,axes=plt.subplots(3,2,figsize=(13,8),layout='constrained');rows=[]
    for ax,pid in zip(axes.flat,ids):
        if not (OUT/'features'/f'{pid}.csv').exists():
            ax.set_axis_off();continue
        f=pd.read_csv(OUT/'features'/f'{pid}.csv');row=f.iloc[len(f)//2]
        path=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        with pyedflib.EdfReader(str(path)) as r:
            labels=r.getSignalLabels()
            if 'ECG' in labels:
                i=labels.index('ECG');fs=r.getSampleFrequency(i)
                x=r.readSignal(i,round(row.start_s*fs),round(10*fs))
                values,q,peaks,filtered=ecg_features(x,fs)
                if len(filtered):
                    ax.plot(np.arange(len(filtered))/250,filtered,lw=.7,color='#176c81')
                    ax.scatter(peaks/250,filtered[peaks],s=18,color='#bd4c36',label='Detected QRS')
                else:ax.plot(np.arange(len(x))/fs,x,lw=.7,color='#176c81')
                note=f'{values[0]:.1f} bpm' if q else 'Unavailable / quality rejected'
            else:q=0.;note='ECG channel absent'
        rows.append({'participant_id':pid,'start_marker':int(row.start_marker),'quality':q,'note':note})
        ax.set_title(f'{pid}, marker {int(row.start_marker)}: {note}',fontsize=10)
        ax.set_xlabel('Seconds in video');ax.set_ylabel('5–20 Hz ECG (stored physical units)')
    fig.suptitle('Development ECG detector audit · ten-second windows\nHeuristic rate/RR summaries; no clinical HRV or emotion-specific interpretation',fontsize=12)
    fig.savefig(OUT/'development_ecg_audit.png',dpi=160);plt.close(fig)
    (OUT/'development_ecg_examples.json').write_text(json.dumps(rows,indent=2))
    plan=json.loads((OUT/'reservation.json').read_text())
    for name,ids in [('cohort1',plan['engineering_ids']),('cohort2_train',plan['cohort2_train_ids'])]:
        paths=[OUT/'features'/f'{pid}.csv' for pid in ids]
        if not all(p.exists() for p in paths):continue
        f=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        f.groupby('participant_id')[['ecg_quality','pupil_quality']].mean().to_csv(OUT/f'{name}_sensor_quality.csv')


def results_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'selected':'Validation-selected procedure','training_mean':'Training mean','training_median':'Training median',
           'base_1000':'EEG + EDA','ecg_1000':'ECG','pupil_1000':'Pupil','relative_1000':'Relative pupil',
           'new_1000':'ECG + pupil','all_1000':'All four modalities','quality_1000':'Quality flags only',
           'calibration_shrunk_mean':'Calibration-only shrunk mean','calibration_shrunk_median':'Calibration-only median prior',
           'zero_selected':'Zero-rating procedure on queries'}
    names.update({'base_hgb':'EEG + EDA, MAE trees','new_hgb':'ECG + pupil, MAE trees','all_hgb':'Four modalities, MAE trees'})
    fig,axes=plt.subplots(1,2,figsize=(14,7),layout='constrained')
    for ax,setting,title in zip(axes,['zero','calibrated'],['Zero personal ratings','Five ratings; separate query videos']):
        s=pd.read_csv(OUT/f'{setting}_summary.csv').sort_values('participant_macro_mae');y=np.arange(len(s))
        ax.errorbar(s.participant_macro_mae,y,xerr=np.vstack([s.participant_macro_mae-s.ci_low,s.ci_high-s.participant_macro_mae]),fmt='o',capsize=3,color='#176c81')
        ax.set_yticks(y,[names[n] for n in s.model]);ax.invert_yaxis();ax.set_title(title)
        ax.set_xlabel('Participant-macro MAE (lower is better)')
    fig.suptitle('Cohort 2 · 24 training IDs / 16 held-out IDs · video-disjoint fits\n95% participant-bootstrap intervals; cross-cohort human identity overlap remains unresolved',fontsize=12)
    fig.savefig(OUT/'cohort2_comparison.png',dpi=160);plt.close(fig)


def paired_ablation():
    rows=[]
    pairs={'zero':[('training_median','selected'),('training_median','base_hgb'),('training_median','new_hgb'),
                   ('training_median','all_hgb'),('base_hgb','all_hgb'),('base_1000','all_1000')],
           'calibrated':[('calibration_shrunk_median','selected'),('calibration_shrunk_mean','selected'),
                         ('zero_selected','selected'),('base_hgb','all_hgb')]}
    for setting,comparisons in pairs.items():
        wide=pd.read_csv(OUT/f'{setting}_folds.csv').pivot(index='participant_id',columns='model',values='mae')
        assert len(wide)==16 and wide.notna().all().all()
        boot=np.random.default_rng(SEED).integers(0,len(wide),size=(10000,len(wide)))
        flips=np.array(list(itertools.product([-1,1],repeat=len(wide))))
        for baseline,method in comparisons:
            d=(wide[baseline]-wide[method]).to_numpy();lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
            rows.append({'setting':setting,'baseline':baseline,'method':method,'baseline_minus_method':d.mean(),
                         'ci_low':lo,'ci_high':hi,'signflip_p':float(np.mean(abs((flips*d).mean(axis=1))>=abs(d.mean())-1e-12)),
                         'participants':len(wide),'interpretation':'Descriptive prespecified-model ablation; positive gain favors method, no multiplicity adjustment'})
    result=pd.DataFrame(rows);result.to_csv(OUT/'paired_ablation.csv',index=False)
    print(result.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--development-only',action='store_true');a=parser.parse_args()
    with threadpool_limits(limits=1):
        diagnostics()
        if not a.development_only:audit();paired_ablation();results_figure()
