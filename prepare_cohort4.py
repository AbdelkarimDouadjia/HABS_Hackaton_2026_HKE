"""Plan a separate cohort-4 study from availability/timing, preserving test IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from huggingface_hub import HfApi,snapshot_download
from context_personalization import timing_rows

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4'


def plan():
    original=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    inventory=set(json.loads((ROOT/'out/followup/repository_files.json').read_text()))
    columns=['participant_id','day','cohort','start_marker','video','rating_arousal']
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',usecols=columns,na_values=['TESTSUBJECT'])
    labels['rating_available']=pd.to_numeric(labels.rating_arousal,errors='coerce').between(1,9)
    # Selection never retains or summarizes the numeric outcomes.
    keys=labels.loc[labels.cohort.eq(4)&labels.day.eq(1)&labels.rating_available,columns[:-1]].copy()
    eligible=[];coverage=[];metadata_hashes={}
    for pid in sorted(keys.participant_id.unique()):
        prefix=f'PREPROCESSED/{pid}/{pid}_day-1'
        files=[prefix+'_task-emotion-video_multimodal.bdf',prefix+'_task-emotion-video_multimodal.record_map',prefix+'_metadata.json']
        if not set(files).issubset(inventory):continue
        path=ROOT/'data/cohort_metadata'/files[-1];raw=path.read_bytes();metadata=json.loads(raw)
        timing=timing_rows(metadata)
        events=pd.DataFrame([{'start_marker':e['marker_id'],'metadata_video':e['media_file']}
            for e in metadata['events'] if e['trial_type']=='emotion_video'])
        events=timing.merge(events,on='start_marker',validate='one_to_one')
        rows=keys.loc[keys.participant_id.eq(pid)].merge(events,on='start_marker',validate='one_to_one')
        assert rows.video.eq(rows.metadata_video).all(),'CSV/metadata video conflict'
        metadata_hashes[pid]=hashlib.sha256(raw).hexdigest()
        coverage.append({'participant_id':pid,'csv_rated_keys':int(keys.participant_id.eq(pid).sum()),'complete_matched_events':len(rows)})
        if len(rows)>=30:eligible.append(pid)
    assert len(eligible)>=40,'Need a meaningful within-cohort development/test pool'
    random=np.random.default_rng(20261109);reserved=sorted(random.choice(eligible,size=min(16,len(eligible)//3),replace=False).tolist())
    development=sorted(set(eligible)-set(reserved));assert len(development)>=24
    assert set(eligible).isdisjoint(original['development_ids']+original['reserved_test_ids'])
    result={'repository':original['repository'],'revision':original['revision'],'cohort':4,
        'development_ids':development,'reserved_test_ids':reserved,'eligible_ids':eligible,'seed':20261109,
        'selection':'Cohort, pinned file availability and at least 30 complete official-rating-presence keys matched to metadata marker/video/timing; no rating summaries or model outcomes',
        'coverage':coverage,'metadata_sha256':metadata_hashes,
        'labels_sha256':hashlib.sha256((ROOT/'sample/labels_train.csv').read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'fit_scope':'Fit and tune within cohort 4 only. Do not pool cohort 1/2 recordings, labels or participant profiles.',
        'identity_limit':'Released cohort IDs differ, but cross-cohort returning humans cannot be resolved. No globally new-person claim; within-cohort one-person-per-ID assumption remains.',
        'primary':'Same official continuous-arousal target, strict participant-ID/video exclusion, ten chronological calibration ratings, common queries for all controls and candidates',
        'label_policy':'Official participant/day/marker/video keys within complete recorded metadata events only; extra CSV rows outside the released event manifest are not fabricated into recordings',
        'fresh_access':'Reserved metadata may be used for schema/availability auditing only. No reserved signal extraction, target-value analysis or predictive scoring before a frozen procedure passes the development gate.'}
    OUT.mkdir(parents=True,exist_ok=True);path=ROOT/'cohort4_protocol.json'
    if path.exists():assert json.loads(path.read_text())==result,'Preserve the existing cohort-4 split'
    else:path.write_text(json.dumps(result,indent=2))
    print(f'Cohort 4: {len(development)} development IDs, {len(reserved)} reserved IDs; no numeric outcomes analyzed',flush=True)
    return result


def file_plan(p,ids):
    files=[]
    for pid in ids:
        prefix=f'PREPROCESSED/{pid}/{pid}_day-1'
        files.extend([prefix+'_metadata.json',prefix+'_task-emotion-video_multimodal.bdf',prefix+'_task-emotion-video_multimodal.record_map'])
    info=HfApi().get_paths_info(p['repository'],files,revision=p['revision'],repo_type='dataset')
    assert {item.path for item in info}==set(files)
    sizes={item.path:item.size for item in info}
    missing=sum(size for name,size in sizes.items() if not (ROOT/'sample'/name).exists())
    return files,sizes,missing


def download(stage):
    p=plan();ids=p['development_ids'][:1] if stage=='pilot' else p['development_ids']
    files,sizes,missing=file_plan(p,ids);free=shutil.disk_usage(ROOT).free
    report={'stage':stage,'ids':ids,'file_sizes':sizes,'missing_bytes':missing,'free_bytes':free,'reserve_bytes':8*1024**3}
    (OUT/f'{stage}_download_plan.json').write_text(json.dumps(report,indent=2))
    print(f'Pinned {stage} subset: {missing/1024**3:.2f} GiB; {free/1024**3:.2f} GiB free',flush=True)
    if stage=='sizes':return
    assert free>=missing+8*1024**3,'Preserve at least 8 GiB free; inspect the size plan before downloading a smaller staged subset'
    snapshot_download(p['repository'],repo_type='dataset',revision=p['revision'],local_dir=ROOT/'sample',allow_patterns=files,max_workers=2)
    for name,size in sizes.items():assert (ROOT/'sample'/name).stat().st_size==size
    print('Pinned recording bundles downloaded and size-checked',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['plan','sizes','pilot','download'],default='plan');args=parser.parse_args()
    if args.stage=='plan':plan()
    else:download(args.stage)
