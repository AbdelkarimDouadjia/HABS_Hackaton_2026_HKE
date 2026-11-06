"""Add all unreserved cohort-2 IDs to training while preserving both test pools."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd
from huggingface_hub import HfApi,snapshot_download

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/expanded_pool'


def plan():
    original=json.loads((ROOT/'eegfm_protocol.json').read_text())
    other=json.loads((ROOT/'pairwise_protocol.json').read_text())
    inventory=set(json.loads((ROOT/'out/followup/repository_files.json').read_text()))
    keys=pd.read_csv(ROOT/'sample/labels_train.csv',usecols=['participant_id','day','cohort'])
    available={Path(p).parent.name for p in inventory if p.startswith('PREPROCESSED/') and p.endswith('_day-1_task-emotion-video_multimodal.bdf')}
    cohort=set(keys.loc[keys.day.eq(1)&keys.cohort.eq(2),'participant_id'])&available
    reserved=set(original['fresh_ids'])|set(other['fresh_ids']);old=set(original['development_ids'])
    added=sorted(cohort-old-reserved)
    assert len(old)==40 and len(added)==28 and len(reserved)==32
    assert old.isdisjoint(added) and (old|set(added)).isdisjoint(reserved)
    files=[]
    for pid in added:
        prefix=f'PREPROCESSED/{pid}/{pid}_day-1'
        files.extend([prefix+'_metadata.json',prefix+'_task-emotion-video_multimodal.bdf',prefix+'_task-emotion-video_multimodal.record_map'])
    assert set(files)<=inventory
    result={'repository':original['repository'],'revision':original['revision'],
        'existing_development_ids':sorted(old),'added_training_ids':added,'development_ids':sorted(old|set(added)),
        'reserved_test_ids':sorted(reserved),'files':files,
        'selection':'All available unreserved cohort-2 day-1 IDs, selected from IDs/cohort/file availability only; no rating values or quality inspection',
        'purpose':'Training/development expansion only. The 28 added IDs are not an independent final test; both earlier reserved pools remain unconsumed.',
        'identity_limit':original['identity_limit'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=ROOT/'expanded_pool_protocol.json'
    if path.exists():assert json.loads(path.read_text())==result,'Preserve the existing expansion protocol'
    else:path.write_text(json.dumps(result,indent=2))
    OUT.mkdir(parents=True,exist_ok=True)
    print(f"Expanded training plan: {len(old)} existing + {len(added)} added = {len(result['development_ids'])} IDs; {len(reserved)} reserved IDs untouched",flush=True)
    return result


def download():
    p=plan();info=HfApi().get_paths_info(p['repository'],p['files'],revision=p['revision'],repo_type='dataset')
    assert {f.path for f in info}==set(p['files'])
    sizes={f.path:f.size for f in info};missing=sum(size for path,size in sizes.items() if not (ROOT/'sample'/path).exists())
    free=shutil.disk_usage(ROOT).free;assert free>=missing+8*1024**3,'Keep at least 8 GiB free after the download'
    (OUT/'download_plan.json').write_text(json.dumps({'revision':p['revision'],'file_sizes':sizes,
        'missing_bytes_before_download':missing,'free_bytes_before_download':free},indent=2))
    print(f'Pinned subset download: {missing/1024**3:.2f} GiB; free space {free/1024**3:.2f} GiB',flush=True)
    snapshot_download(p['repository'],repo_type='dataset',revision=p['revision'],local_dir=ROOT/'sample',allow_patterns=p['files'],max_workers=2)
    for path,size in sizes.items():assert (ROOT/'sample'/path).stat().st_size==size
    print('All 28 training-only recording bundles downloaded and size-checked',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['plan','download'],default='plan');args=parser.parse_args()
    {'plan':plan,'download':download}[args.stage]()
