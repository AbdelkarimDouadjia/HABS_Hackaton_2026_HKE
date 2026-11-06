"""Replay frozen-encoder and response-style studies and report matched comparisons."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import eegfm_study as fm
import rating_style_study as style
from improve_models import strict_training
from participant_study import chronological


def comparisons(scores,group,baseline_names):
    rows=[]
    for setting,g in scores.groupby(group):
        wide=g.pivot(index='participant_id',columns='model',values='mae')
        control=wide[[c for c in wide if baseline_names(c)]].mean().idxmin()
        boot=np.random.default_rng(20261112).integers(0,len(wide),size=(10000,len(wide)))
        for name in wide:
            d=(wide[control]-wide[name]).to_numpy();lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
            rows.append({group:setting,'baseline':control,'model':name,'baseline_mae':wide[control].mean(),
                'model_mae':wide[name].mean(),'gain':d.mean(),'relative_gain':d.mean()/wide[control].mean(),
                'ci_low':lo,'ci_high':hi,'improved_ids':int((d>1e-12).sum()),'ids':len(wide),
                'interpretation':'Development-selected comparisons; intervals are descriptive, not independent confirmation'})
    return pd.DataFrame(rows)


def verify_encoder_caches(frame):
    protocol=json.loads((fm.ROOT/'eegfm_protocol.json').read_text())
    assert set(frame.participant_id)==set(protocol['development_ids'])
    for person in frame.participant_id.unique():
        cache=fm.FEATURES/f'{person}.npz';stamp=json.loads(cache.with_suffix('.json').read_text())
        raw=fm.ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf'
        parent=fm.ROOT/'out/spatial/covariances'/f'{person}.npz'
        assert stamp['raw_size']==raw.stat().st_size and stamp['raw_mtime']==raw.stat().st_mtime_ns
        assert stamp['trial_manifest_sha256']==hashlib.sha256(parent.read_bytes()).hexdigest()
        for key in ['repository','revision','weights_sha256']:assert stamp['model'][key]==protocol['encoder'][key]
    for key in ['eegfm_protocol.json','pairwise_protocol.json']:
        for person in json.loads((fm.ROOT/key).read_text())['fresh_ids']:
            assert not (fm.FEATURES/f'{person}.npz').exists()
            assert not (fm.ROOT/'sample/PREPROCESSED'/person/f'{person}_day-1_task-emotion-video_multimodal.bdf').exists()


def record_rows(rows,pid,setting,model,table,pred,group):
    for (_,trial),value in zip(table.iterrows(),pred):
        rows.append({'participant_id':pid,group:setting,'model':model,'start_marker':trial.start_marker,
                     'target':trial.rating_arousal,'prediction':value})


def audit(which):
    study=fm if which=='fm' else style;out=study.OUT;group='setting' if which=='fm' else 'budget'
    config=json.loads((out/'development_config.json').read_text());assert config['source_hashes']==study.hashes()
    frame,embeddings,encoder=fm.load_data();verify_encoder_caches(frame)
    scores=pd.read_csv(out/'development_cv.csv');assert not scores.duplicated(['participant_id',group,'model']).any()
    predictions=[]
    for pid in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        assert set(train.video).isdisjoint(valid.video) and set(train.participant_id).isdisjoint(valid.participant_id)
        if which=='fm':
            p=fm.head_predictions(train,valid,embeddings);p.update(fm.references(train,valid))
            y=valid.rating_arousal.to_numpy();mask=~valid.video.iloc[10:].isin(valid.video.iloc[:10]).to_numpy()
            for name,pred in p.items():
                record_rows(predictions,pid,'zero',name,valid,pred,group)
                query=valid.iloc[10:].loc[mask];assert set(query.video).isdisjoint(valid.video.iloc[:10])
                record_rows(predictions,pid,'ten_ratings',name,query,np.clip(pred[10:]+.5*np.median(y[:10]-pred[:10]),1,9)[mask],group)
        else:
            levels,cov,noise=style.style_prior(train)
            prepared=(style.category_covariance(levels,cov,valid),noise,
                      {kind:style.feature_kernel(train,valid,embeddings,kind) for kind in ['fm','body']})
            for n in config['budgets']:
                query=valid.iloc[n:].loc[style.query_mask(valid,n)];assert set(query.video).isdisjoint(valid.video.iloc[:n])
                for name,pred in style.predict_styles(train,valid,embeddings,n,prepared).items():
                    record_rows(predictions,pid,n,name,query,pred,group)
        print('Prediction replay',which,pid,flush=True)
    replay=pd.DataFrame(predictions)
    assert np.isfinite(replay.prediction).all() and replay.prediction.between(1,9).all()
    replay['absolute_error']=abs(replay.target-replay.prediction)
    audit=replay.groupby(['participant_id',group,'model']).absolute_error.agg(['mean','count']).reset_index()
    audit=audit.merge(scores,on=['participant_id',group,'model'],validate='one_to_one')
    assert len(audit)==len(scores)
    np.testing.assert_allclose(audit['mean'],audit.mae,atol=1e-10)
    np.testing.assert_array_equal(audit['count'],audit.test_rows if which=='fm' else audit.query_rows)
    if which=='style':
        saved=pd.read_csv(out/'development_predictions.csv')
        keys=['participant_id',group,'model','start_marker']
        assert not saved.duplicated(keys).any()
        matched=replay.merge(saved,on=keys,validate='one_to_one',suffixes=('_replayed','_saved'))
        assert len(matched)==len(saved)==len(replay)
        np.testing.assert_allclose(matched.prediction_replayed,matched.prediction_saved,atol=1e-10)
        np.testing.assert_allclose(matched.target_replayed,matched.target_saved,atol=1e-10)
    replay.to_csv(out/'replayed_predictions.csv',index=False)
    controls=(lambda c:c in ['median','intended_median']) if which=='fm' else (lambda c:not c.startswith(('style_fm_','style_body_')))
    paired=comparisons(scores,group,controls);paired.to_csv(out/'paired_comparisons.csv',index=False)
    selected={str(k):g.groupby('model').mae.mean().idxmin() for k,g in scores.groupby(group)}
    result={'passed':True,'development_ids':40,'development_trials':len(frame),'scores_replayed':len(audit),
        'predictions_replayed':len(replay),'selected':selected,'encoder':encoder,
        'source_hashes_unchanged':config['source_hashes']==study.hashes(),'fresh_ids_unread':True,
        'split_checks':'Training IDs/videos disjoint from validation; calibration videos excluded from queries',
        'scope':'Previously observed release IDs only. No verified global pretraining/person disjointness; no independent improvement established.'}
    result['readout_environment']={'python':platform.python_version(),**{
        name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','pandas']}}
    assert result['source_hashes_unchanged']
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,len(selected),figsize=(6*len(selected),4.6),squeeze=False)
    for ax,(setting,g) in zip(axes[0],scores.groupby(group)):
        means=g.groupby('model').mae.mean();best=means.idxmin();ref=paired.loc[paired[group].eq(setting),'baseline'].iloc[0]
        names=list(dict.fromkeys((['median','intended_median',best] if which=='fm' else ['zero_intended','offset_0.5',ref,best])))
        ax.barh(range(len(names)),means[names],color=['#6d7c8a' if name!=best else '#167c80' for name in names])
        ax.set_yticks(range(len(names)),[n.replace('_',' ') for n in names]);ax.invert_yaxis()
        ax.set_xlabel('Participant-macro MAE (lower is better)');ax.set_title(str(setting).replace('_',' '))
        for i,value in enumerate(means[names]):ax.text(value+.015,i,f'{value:.3f}',va='center')
        ax.set_xlim(0,max(means[names])*1.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Development results — 40 previously observed IDs; selection is optimistic',fontsize=11)
    fig.tight_layout();fig.savefig(out/'development_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2));print(paired.sort_values([group,'model_mae']).groupby(group).head(4).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',choices=['fm','style'],required=True);args=parser.parse_args()
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.simplefilter('ignore',pd.errors.PerformanceWarning)
        audit(args.study)
