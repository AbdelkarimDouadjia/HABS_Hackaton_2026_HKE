"""Independent audit, development diagnostics, and final preprocessing figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyedflib

from clean_signals import CALIBRATION_V, conductance
from improve_models import strict_training
from participant_study import calibrated, chronological, query_mask
from signal_study import OUT, ROOT, CANDIDATES, ZERO_BASELINES, hashes, predict


def audit():
    config = json.loads((OUT / 'run_config.json').read_text()); plan=config['plan']
    assert config['source_hashes']==plan['source_hashes']==hashes()
    dev=pd.read_csv(OUT/'development_features.csv'); fresh=pd.read_csv(OUT/'fresh_features.csv')
    pred=pd.read_csv(OUT/'predictions.csv'); choices=pd.read_csv(OUT/'selections.csv').set_index('participant_id')
    assert len(dev)==1344 and dev.participant_id.nunique()==52
    assert set(fresh.participant_id)==set(plan['fresh_ids']) and fresh.participant_id.nunique()==9
    assert set(dev.participant_id).isdisjoint(fresh.participant_id)
    assert pred.prediction.between(1,9).all()
    assert not pred.duplicated(['setting','participant_id','start_marker','model']).any()
    joined=pred.merge(fresh[['participant_id','start_marker','rating_arousal']],on=['participant_id','start_marker'],how='left',validate='many_to_one')
    np.testing.assert_array_equal(joined.target,joined.rating_arousal)
    zero_names=set(ZERO_BASELINES+['selected'])
    cal_names={'selected','calibration_shrunk_mean','zero_selected','training_mean','old_raw','cal_10','eda_1000','eeg_1000','fusion_1000'}
    for split in json.loads((OUT/'split_audit.json').read_text()):
        person=split['test_id']; test=chronological(fresh.loc[fresh.participant_id==person]); train=strict_training(dev,test)
        assert set(train.participant_id)==set(split['train_ids']) and set(train.video)==set(split['train_videos'])
        assert set(train.video).isdisjoint(split['test_videos'])
        assert test.start_marker.iloc[:5].tolist()==split['calibration_markers']
        mask=query_mask(test); queries=test.iloc[5:].loc[mask]
        assert set(queries.video).isdisjoint(test.video.iloc[:5])
        scores=pd.read_csv(OUT/f'inner_{person}.csv')
        assert not scores.duplicated(['validation_id','setting','candidate']).any()
        for setting,g in scores.groupby('setting'):
            assert set(g.candidate)==set(CANDIDATES)
            winner=g.groupby('candidate').mae.mean().reindex(CANDIDATES).idxmin()
            assert winner==choices.loc[person,setting]
        for validation_id,g in scores.groupby('validation_id'):
            v=chronological(train.loc[train.participant_id==validation_id]); t=strict_training(train,v)
            assert set(t.video).isdisjoint(test.video)
            assert g.train_rows.eq(len(t)).all()
            for setting,gg in g.groupby('setting'):
                assert gg.validation_rows.eq(len(v) if setting=='zero' else int(query_mask(v).sum())).all()
        for setting,expected,names in [('zero',test,zero_names),('calibrated',queries,cal_names)]:
            p=pred.loc[(pred.participant_id==person)&(pred.setting==setting)]
            assert set(p.model)==names
            assert p.groupby('model').size().eq(len(expected)).all()
            assert set(p.start_marker)==set(expected.start_marker)
        # Replay both selected procedures using only the permitted training/calibration labels.
        zero=predict(choices.loc[person,'zero'],train,test)
        z=pred.loc[(pred.participant_id==person)&(pred.setting=='zero')&(pred.model=='selected')]
        np.testing.assert_allclose(z.prediction,zero)
        cp=calibrated(predict(choices.loc[person,'calibrated'],train,test),test.rating_arousal.iloc[:5].to_numpy(),5)[mask]
        p=pred.loc[(pred.participant_id==person)&(pred.setting=='calibrated')&(pred.model=='selected')]
        np.testing.assert_allclose(p.prediction,cp)
        constant=calibrated(np.full(len(test),train.rating_arousal.mean()),test.rating_arousal.iloc[:5].to_numpy(),5)[mask]
        p=pred.loc[(pred.participant_id==person)&(pred.setting=='calibrated')&(pred.model=='calibration_shrunk_mean')]
        np.testing.assert_allclose(p.prediction,constant)
    report={'passed':True,'development_participants':52,'development_trials':len(dev),'fresh_participants':9,
            'fresh_trials':len(fresh),'query_trials':config['queries'],'predictions_checked':len(pred),
            'source_hashes_unchanged':True,'selected_predictions_replayed':True,'query_video_disjoint':True,
            'primary':'calibrated selected versus fixed calibration-only shrunk mean'}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


def source_comparison():
    """Two development examples test whether preprocessing erased GSR's DC level."""
    markers=pd.read_csv(ROOT/'sample/markers.csv'); starts=set(markers.loc[markers['Start Marker']>=10100,'Start Marker'].astype(str))
    rows=[]
    for person in ['P001','P084']:
        recordings=[]
        for folder in ['data/audit_curated/CURATED','sample/PREPROCESSED']:
            path=ROOT/folder/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
            with pyedflib.EdfReader(str(path)) as r:
                names=r.getSignalLabels();i=names.index('GSR');x=r.readSignal(i);fs=r.getSampleFrequency(i)
                on,_,codes=r.readAnnotations(); times={str(c):float(t) for c,t in zip(codes,on) if str(c) in starts}
            recordings.append((x,fs,times))
        a,b=recordings; common=set(a[2])&set(b[2]); code=min(common,key=lambda c:a[2][c])
        aligned=[]
        for x,fs,times in recordings:
            y=x[round(times[code]*fs):round(times[code]*fs)+round(10*fs)]
            aligned.append(np.interp(np.linspace(0,1,1000),np.linspace(0,1,len(y)),y))
        rows.append({'participant_id':person,'matched_marker':code,'curated_median_uv':float(np.median(a[0])),
                     'preprocessed_median_uv':float(np.median(b[0])),
                     'aligned_trial_correlation':float(np.corrcoef(*aligned)[0,1])})
    (OUT/'curated_preprocessed_comparison.json').write_text(json.dumps(rows,indent=2))


def figures(final=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev=pd.read_csv(OUT/'development_features.csv')
    quality=dev.groupby('participant_id')[['eeg_quality','clean_eeg_quality','gsr_quality','clean_gsr_quality','eda_outside_fraction']].mean()
    quality.to_csv(OUT/'development_quality_summary.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for row,person in enumerate(['P001','P005']):
        path=ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        with pyedflib.EdfReader(str(path)) as r:
            i=r.getSignalLabels().index('GSR');fs=r.getSampleFrequency(i);x=r.readSignal(i)
        step=max(1,round(fs/10)); y=x[::step];t=np.arange(len(y))*step/fs
        axes[row,0].plot(t,y/1e6,lw=.7,color='#176c81')
        axes[row,0].axhline(CALIBRATION_V[0],color='#b75c48',ls='--',label='Calibration lower bound')
        axes[row,0].set_ylabel('Stored voltage (V)');axes[row,0].set_title(f'Development example {row+1}: voltage')
        outside=(y/1e6<CALIBRATION_V[0])|(y/1e6>CALIBRATION_V[-1])
        axes[row,1].plot(t,conductance(y),lw=.7,color='#176c81')
        axes[row,1].scatter(t[outside],conductance(y[outside]),s=2,color='#b75c48',label='Outside calibration range')
        axes[row,1].set_ylabel('Organizer-converted conductance (µS)');axes[row,1].set_title(f'Development example {row+1}: converted GSR')
        for ax in axes[row]: ax.set_xlabel('Recording time (s)')
    axes[0,0].legend(fontsize=8);axes[1,1].legend(fontsize=8)
    fig.suptitle('Signal audit: nonlinear GSR conversion and out-of-range/flat segments\nExamples explain quality flags; they are not validated emotion responses',fontsize=13)
    fig.savefig(OUT/'development_gsr_audit.png',dpi=160);plt.close(fig)
    if not final: return
    names={'selected':'Validation-selected approach','training_mean':'Training mean','old_gsr':'Original voltage GSR',
           'old_raw':'Original expanded fusion','cal_10':'Converted GSR, old features','eda_1000':'New EDA dynamics',
           'eeg_1000':'New EEG features','fusion_1000':'New fusion features','zero_selected':'Zero-rating approach on queries',
           'calibration_shrunk_mean':'Calibration-only shrunk mean'}
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,setting,title in zip(axes,['zero','calibrated'],['Zero ratings · all rated trials','Five ratings · separate video-disjoint queries']):
        s=pd.read_csv(OUT/f'{setting}_summary.csv').sort_values('participant_macro_mae'); y=np.arange(len(s))
        ax.errorbar(s.participant_macro_mae,y,xerr=np.vstack([s.participant_macro_mae-s.ci_low,s.ci_high-s.participant_macro_mae]),fmt='o',capsize=3,color='#176c81')
        ax.set_yticks(y,[names[n] for n in s.model]);ax.invert_yaxis();ax.set_title(title,fontsize=12)
        ax.set_xlabel('Participant-macro MAE (lower is better)')
    fig.suptitle('Final nine-person test · preprocessing fixed after development\n95% participant-bootstrap intervals; compare methods within each setting',fontsize=13)
    fig.savefig(OUT/'final_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--development-only',action='store_true');a=p.parse_args()
    if not a.development_only: audit()
    source_comparison();figures(final=not a.development_only)
