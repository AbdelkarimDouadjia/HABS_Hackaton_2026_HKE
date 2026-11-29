"""HABS process(data_dir,out_dir): the verified reference, not the alpha starter.

Organizer mount (/data): run the frozen eye-free study E3-E5 (physiotrust/cloud.py; hand-in route).
Other data_dir default: reproduce the fixed released-data C4 research benchmark.
Explicit project fixture mode: fit authorized training rows and infer target-free queries.
Neither mode claims an organizer-approved hidden-test schema or input permission.
"""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from reference_model import KEYS,CONTEXT,fit_reference,infer_reference
from research_data import load_development,strict_training,video_keys

ROOT=Path(__file__).resolve().parent


def audit_predictions(query,predictions):
    if list(predictions.columns)!=KEYS+['prediction'] or not predictions[KEYS].equals(query[KEYS].reset_index(drop=True)):
        raise ValueError('Wrong output schema, identities, coverage or order')
    values=predictions.prediction.to_numpy(float)
    if predictions[KEYS].duplicated().any() or not np.isfinite(values).all() or (values<1).any() or (values>9).any():
        raise ValueError('Duplicate, nonfinite or out-of-range prediction')


def safe_input(data_dir,name):
    p=(data_dir/name).resolve()
    if not p.is_relative_to(data_dir.resolve()):raise ValueError('Input path must remain within data_dir')
    return p


def process(data_dir:Path,out_dir:Path)->None:
    data_dir,out_dir=Path(data_dir),Path(out_dir)
    if data_dir.resolve() == Path("/data"):
        # Hand-in route: the frozen eye-free study E3-E5 behind the headline claims (physiotrust/FREEZE_E3_E5.md, scored by
        # physiotrust/score_cloud.py). The completed E6-E7, E8 and E10 campaigns stay in their modules and are rescored
        # only at their dispatched commits (6d3db43, e9d6239, b670df3).
        # TEMPORARY for the single E13 dispatch (physiotrust/FREEZE_E13.md); restored to physiotrust.cloud after the run.
        from physiotrust.campaign_e13 import process as run_mounted_study
        return run_mounted_study(data_dir, out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    if (out_dir/'predictions.csv').exists():raise FileExistsError('Use a fresh output directory')
    config=data_dir/'team30_run.json'
    with threadpool_limits(limits=1):
        if config.exists():
            run=json.loads(config.read_text(encoding='utf-8'))
            if run.get('mode')!='authorized_fixture_inference':raise ValueError('Unsupported project mode')
            train=pd.read_csv(safe_input(data_dir,run['training_file']))
            query=pd.read_csv(safe_input(data_dir,run['query_file']))
            if not set(train.participant_id)<=set(run['authorized_training_ids']):raise ValueError('Unregistered training ID')
            if set(train.participant_id)&set(query.participant_id) or set(video_keys(train.video))&set(video_keys(query.video)):
                raise ValueError('Fixture must preserve held-ID/video exclusions')
            prediction=infer_reference(fit_reference(train),query)
            table=query[KEYS].reset_index(drop=True).copy();table['prediction']=prediction
            audit_predictions(query,table)
            summary={'mode':'authorized_fixture_inference','trials':len(query),'own_query_ratings_read':0,
                'official_score':None,'official_input_permission':'UNVERIFIED; project-internal fixture contract only'}
        else:
            protocol=json.loads((ROOT/'research_protocol.json').read_text(encoding='utf-8'))
            frame=load_development(data_dir,protocol);records=[];scores=[]
            for pid in protocol['screen_ids']:
                held=frame.loc[frame.participant_id.eq(pid)].copy()
                query=held[KEYS+CONTEXT].copy();train=strict_training(frame,query)
                prediction=infer_reference(fit_reference(train),query)
                table_part=query[KEYS].reset_index(drop=True).copy();table_part['prediction']=prediction
                audit_predictions(query,table_part);records.append(table_part)
                scores.append(float(np.mean(abs(held.rating_arousal.to_numpy()-prediction))))
            table=pd.concat(records,ignore_index=True)
            expected=frame.loc[frame.participant_id.isin(protocol['screen_ids']),KEYS]
            joined=table.merge(expected,on=KEYS,validate='one_to_one')
            if len(joined)!=len(expected) or len(table)!=protocol['expected_query_trials']:
                raise ValueError('Development coverage changed')
            macro=float(np.mean(scores))
            if abs(macro-protocol['reference_macro_mae'])>1e-12:raise ValueError('Frozen reference score not reproduced')
            summary={'mode':'fixed_C4_development_replay','participant_macro_MAE':macro,'trials':len(table),'recorded_IDs':len(scores),
                'training_pool_IDs':int(frame.participant_id.nunique()),'zero_personal_ratings':True,
                'official_score':None,'official_input_permission':'UNVERIFIED; released development context only',
                'limitations':'Reused development IDs; aliases unresolved; context-only predictor; no reliable physiological upgrade.'}
    table.to_csv(out_dir/'predictions.csv',index=False)
    summary['prediction_sha256']=hashlib.sha256((out_dir/'predictions.csv').read_bytes()).hexdigest()
    (out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    for name in ['TEAM30_RESEARCH_BRIEF.pdf','PITCH_90_SECONDS.md']:
        p=ROOT/'docs'/name
        if p.exists():shutil.copyfile(p,out_dir/name)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();process(args.data,args.out)
