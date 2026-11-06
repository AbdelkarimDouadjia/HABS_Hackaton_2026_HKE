"""Independently check cached timing/labels and replay regional/global EEG comparisons."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import regional_eegfm_study as study
from improve_models import strict_training
from participant_study import chronological
from marker_context import intended_context
from report_continued_studies import comparisons


def cached_data(pool,backend):
    plan=json.loads((study.ROOT/'expanded_pool_protocol.json').read_text())
    ids=plan['existing_development_ids'] if pool=='original40' else plan['development_ids']
    feature_root,signature,tolerance=study.feature_source(backend);tables=[];regions=[];legacy=[];offset=0
    for pid in sorted(ids):
        cache=feature_root/f'{pid}.npz';meta=json.loads(cache.with_suffix('.json').read_text())
        raw=study.ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        parent=study.ROOT/'out/spatial/covariances'/f'{pid}.npz'
        assert meta['source']==signature() and meta['raw_size']==raw.stat().st_size and meta['raw_mtime']==raw.stat().st_mtime_ns
        assert meta['manifest_sha256']==hashlib.sha256(parent.read_bytes()).hexdigest()
        with np.load(cache,allow_pickle=False) as z:
            regions.append(z['features']);legacy.append(z['legacy_features']);n=len(z['marker'])
            table=pd.DataFrame({'participant_id':pid,'day':1,'start_marker':z['marker'],'start_s':z['start_s'],
                                'end_s':z['end_s'],'regional_index':np.arange(n)+offset,'regional_quality':z['quality']})
            if pid in plan['existing_development_ids']:
                with np.load(study.ROOT/'out/eegfm/features'/f'{pid}.npz',allow_pickle=False) as original:
                    np.testing.assert_array_equal(z['marker'],original['marker'])
                    np.testing.assert_allclose(z['legacy_features'],original['features'],atol=tolerance,equal_nan=True)
        metadata=json.loads((raw.parent/f'{pid}_day-1_metadata.json').read_text())
        origin=metadata['dataset_export']['segments']['emotion-video']['metadata_time_origin_s']
        events=[e for e in metadata['events'] if e['trial_type']=='emotion_video']
        assert len({e['marker_id'] for e in events})==len(events)
        lookup=pd.DataFrame({'start_marker':[e['marker_id'] for e in events],
            'metadata_start_s':[e['onset_s']-origin for e in events],'metadata_video':[e['media_file'] for e in events]})
        table=table.merge(lookup,on='start_marker',validate='one_to_one')
        assert len(table)==n and abs(table.start_s-table.metadata_start_s).le(.05).all()
        tables.append(table);offset+=n
    labels=pd.read_csv(study.ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1),['participant_id','day','start_marker','video','rating_arousal','cohort']]
    frame=pd.concat(tables,ignore_index=True).merge(labels,on=['participant_id','day','start_marker'],how='left',validate='one_to_one')
    assert frame.loc[frame.video.notna(),'video'].eq(frame.loc[frame.video.notna(),'metadata_video']).all()
    frame=frame.loc[frame.rating_arousal.between(1,9)&frame.video.notna()].copy();frame['intended_emotion']=intended_context(frame)
    assert frame.cohort.eq(2).all() and set(frame.participant_id)==set(ids)
    assert set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    return frame,np.concatenate(regions),np.concatenate(legacy)


def audit(pool,backend):
    out=study.ROOT/'out/regional_eegfm'/backend/pool
    config=json.loads((out/'development_config.json').read_text());assert config['source_hashes']==study.hashes(backend)
    frame,regional,legacy=cached_data(pool,backend);trial=pd.read_csv(out/'development_trials.csv')
    keys=['participant_id','day','start_marker'];matched=frame.merge(trial,on=keys,validate='one_to_one',suffixes=('_raw','_saved'))
    assert len(matched)==len(frame)==len(trial)
    for column in ['start_s','end_s','rating_arousal','regional_index','regional_quality']:
        np.testing.assert_allclose(matched[column+'_raw'],matched[column+'_saved'],atol=1e-10)
    assert matched.video_raw.eq(matched.video_saved).all() and matched.intended_emotion_raw.eq(matched.intended_emotion_saved).all()
    scores=pd.read_csv(out/'development_cv.csv');saved=pd.read_csv(out/'development_predictions.csv');records=[]
    for pid in sorted(frame.participant_id.unique()):
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);train=strict_training(frame,valid)
        query=valid.iloc[10:].loc[study.style.query_mask(valid,10)];assert set(query.video).isdisjoint(valid.video.iloc[:10])
        for setting,models in study.predict(train,valid,regional,legacy).items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                row=scores.loc[scores.participant_id.eq(pid)&scores.setting.eq(setting)&scores.model.eq(name)].iloc[0]
                assert row.train_rows==len(train) and row.query_rows==len(table)
                for (_,entry),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':entry.start_marker,'target':entry.rating_arousal,'prediction':value})
        print('Regional/global EEG replay',pool,backend,pid,flush=True)
    replay=pd.DataFrame(records);keys=['participant_id','setting','model','start_marker']
    assert not saved.duplicated(keys).any();m=replay.merge(saved,on=keys,validate='one_to_one',suffixes=('_replay','_saved'))
    assert len(m)==len(saved)==len(replay)
    np.testing.assert_allclose(m.target_replay,m.target_saved,atol=1e-10);np.testing.assert_allclose(m.prediction_replay,m.prediction_saved,atol=1e-10)
    replay['error']=abs(replay.target-replay.prediction)
    check=replay.groupby(['participant_id','setting','model']).error.mean().reset_index().merge(scores,on=['participant_id','setting','model'],validate='one_to_one')
    assert len(check)==len(scores);np.testing.assert_allclose(check.error,check.mae,atol=1e-10)
    control=lambda c:c.startswith('pooled_') or c in ['intended_median','category_style','category_noise4','hierarchical_style']
    paired=comparisons(scores,'setting',control);paired.to_csv(out/'paired_comparisons.csv',index=False)
    replay.to_csv(out/'replayed_predictions.csv',index=False)
    result={'passed':True,'development_ids':frame.participant_id.nunique(),'development_trials':len(frame),
        'scores_replayed':len(scores),'predictions_replayed':len(replay),'source_hashes_unchanged':config['source_hashes']==study.hashes(backend),
        'input_validation':'Official CSV targets; metadata video and onset checked against the pinned raw-data-bound timing manifest; original pooled embeddings independently checked for all original IDs',
        'backend':backend,'fresh_test_opened':False,'scope':'Development only; participant/video exclusions and calibration/query separation retained; descriptive selected intervals'}
    assert result['source_hashes_unchanged'];(out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2));print(paired.sort_values(['setting','model_mae']).groupby('setting').head(6).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pool',choices=['original40','expanded68'],default='original40')
    parser.add_argument('--backend',choices=['cpu','cuda'],default='cpu');args=parser.parse_args()
    with threadpool_limits(limits=1):audit(args.pool,args.backend)
