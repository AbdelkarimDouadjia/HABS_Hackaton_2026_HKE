"""Reuse verified signal extractors on the frozen cohort-4 development IDs only."""
import hashlib
import json
from pathlib import Path
import shutil
import time
from threadpoolctl import threadpool_limits
import spatial_features
import clean_signals
import cardio_pupil
import breathing_gaze

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4'


def hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['extract_cohort4.py','cohort4_protocol.json','prepare_cohort4.py','spatial_features.py','clean_signals.py',
         'cardio_pupil.py','breathing_gaze.py','process.py','enhanced_features.py']}


def run():
    loaded=hashes();plan=json.loads((ROOT/'cohort4_protocol.json').read_text())
    sizes=json.loads((OUT/'download_download_plan.json').read_text())['file_sizes'];completed=[]
    assert set(plan['development_ids']).isdisjoint(plan['reserved_test_ids'])
    for pid in plan['development_ids']:
        files=[name for name in sizes if Path(name).parent.name==pid]
        assert len(files)==3 and all(name.startswith('PREPROCESSED/'+pid+'/') for name in files)
        announced=False
        while not all((ROOT/'sample'/name).exists() and (ROOT/'sample'/name).stat().st_size==sizes[name] for name in files):
            if not announced:print('Waiting for cohort-4 recording bundle',pid,flush=True);announced=True
            assert hashes()==loaded;time.sleep(5)
        assert hashes()==loaded and shutil.disk_usage(ROOT).free>4*1024**3
        metadata=next(name for name in files if name.endswith('_metadata.json'))
        assert hashlib.sha256((ROOT/'sample'/metadata).read_bytes()).hexdigest()==plan['metadata_sha256'][pid]
        print('Cohort-4 label-free preprocessing',pid,flush=True)
        spatial_features.extract(ROOT/'sample',[pid],ROOT/'out/spatial/covariances')
        clean_signals.extract_clean(ROOT/'sample',[pid],OUT/'base')
        cardio_pupil.extract(ROOT/'sample',[pid],OUT/'cardio')
        breathing_gaze.extract([pid])
        assert hashes()==loaded;completed.append(pid)
        progress={'source_hashes':loaded,'completed_ids':completed,'target_ids':plan['development_ids'],
            'all_complete':len(completed)==len(plan['development_ids']),'reserved_ids_processed':False,
            'scope':'Signal features only; no arousal values inspected or used by extraction'}
        (OUT/'preprocessing_progress.json').write_text(json.dumps(progress,indent=2))
    print('All cohort-4 development signal caches are ready',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
