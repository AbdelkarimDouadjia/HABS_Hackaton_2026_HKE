"""Released-data adapter for the fixed, already-observed C4 development protocol."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from reference_model import KEYS,CONTEXT


def video_keys(values):
    return values.map(lambda v:str(v).replace('\\','/').split('/')[-1].casefold())


def strict_training(frame,query):
    return frame.loc[~frame.participant_id.isin(query.participant_id)&~video_keys(frame.video).isin(video_keys(query.video))].copy()


def timing_rows(metadata):
    segment=metadata['dataset_export']['segments']['emotion-video']
    origin=segment['metadata_time_origin_s'];duration=segment['duration_s'];rows=[]
    for event in metadata['events']:
        if event['trial_type']!='emotion_video':continue
        onset=event['onset_s']-origin;length=event['duration_s']
        if onset>=-1e-6 and length>=9.9 and onset+length<=duration+.001:
            rows.append({'start_marker':event['marker_id'],'start_s':max(onset,0.),'metadata_video':event['media_file']})
    result=pd.DataFrame(rows)
    if result.start_marker.duplicated().any():raise ValueError('Ambiguous metadata markers')
    return result


def load_development(data_dir,protocol):
    data_dir=Path(data_dir)
    for name,key in [('labels_train.csv','labels_sha256'),('markers.csv','markers_sha256')]:
        if hashlib.sha256((data_dir/name).read_bytes()).hexdigest()!=protocol[key]:
            raise ValueError('Release source hash changed: '+name)
    required=KEYS+['cohort','rating_arousal','video_theme']
    # Parse outcomes only AFTER membership is restricted to the approved, observed pool.
    raw=pd.read_csv(data_dir/'labels_train.csv',usecols=required,dtype='string')
    raw=raw.loc[raw.participant_id.isin(protocol['development_ids'])].copy()
    raw=raw.loc[pd.to_numeric(raw.day,errors='raise').eq(protocol['day'])]
    raw=raw.loc[raw.rating_arousal.notna()&~raw.rating_arousal.eq('TESTSUBJECT')]
    for name in ['day','cohort','start_marker','rating_arousal']:raw[name]=pd.to_numeric(raw[name],errors='raise')
    raw=raw.loc[raw.rating_arousal.between(1,9)]
    if not raw.cohort.eq(protocol['cohort']).all():raise ValueError('Protocol/cohort mismatch')
    tables=[]
    for pid in protocol['development_ids']:
        path=data_dir/'PREPROCESSED'/pid/f'{pid}_day-1_metadata.json'
        if not path.exists():raise FileNotFoundError('Required development metadata absent: '+path.name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=protocol['metadata_sha256'][pid]:
            raise ValueError('Development metadata version changed: '+path.name)
        timing=timing_rows(json.loads(path.read_text(encoding='utf-8')))
        table=raw.loc[raw.participant_id.eq(pid)].merge(timing,on='start_marker',validate='one_to_one')
        if not table.video.eq(table.metadata_video).all():raise ValueError('Trial video/metadata mismatch')
        tables.append(table.drop(columns='metadata_video'))
    frame=pd.concat(tables,ignore_index=True)
    markers=pd.read_csv(data_dir/'markers.csv');markers=markers.loc[markers['Start Marker']>=10100]
    if markers['Start Marker'].duplicated().any():raise ValueError('Ambiguous public marker context')
    names=markers['Emotion or task'].str.lower().replace({'excitation':'excitement','blame':'guilt'})
    frame['intended_emotion']=frame.start_marker.map(dict(zip(markers['Start Marker'],names)))
    if frame.intended_emotion.isna().any():raise ValueError('Required public category context missing')
    frame['pre_theme']=frame.video_theme.astype('string').str.strip().str.lower().replace('',pd.NA)
    if frame.pre_theme.isna().any() or frame.pre_theme.eq('testsubject').any():
        raise ValueError('Theme context missing in the fixed development input; official input permission is unverified')
    if len(frame)!=protocol['expected_trials'] or set(frame.participant_id)!=set(protocol['development_ids']):
        raise ValueError('Release does not reproduce the fixed development keys; do not silently change the benchmark')
    if frame[KEYS].duplicated().any():raise ValueError('Duplicate development keys')
    return frame[KEYS+CONTEXT+['rating_arousal','start_s']]
