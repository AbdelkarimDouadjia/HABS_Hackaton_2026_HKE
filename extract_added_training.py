"""Resume label-free preprocessing of the 28 training-only recording bundles."""
import hashlib
import json
from pathlib import Path
import shutil
import time

from threadpoolctl import threadpool_limits
import breathing_gaze
import cardio_pupil
import clean_signals
import spatial_features

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/expanded_pool'


def hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ['extract_added_training.py','expanded_pool_protocol.json','spatial_features.py','clean_signals.py',
             'cardio_pupil.py','breathing_gaze.py','process.py','enhanced_features.py']}


def run():
    loaded=hashes();plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    sizes=json.loads((OUT/'download_plan.json').read_text())['file_sizes'];completed=[]
    assert len(plan['added_training_ids'])==28
    assert set(plan['added_training_ids']).isdisjoint(plan['reserved_test_ids'])
    for person in plan['added_training_ids']:
        files=[name for name in plan['files'] if Path(name).parent.name==person]
        assert len(files)==3
        announced=False
        while not all((ROOT/'sample'/name).exists() and (ROOT/'sample'/name).stat().st_size==sizes[name] for name in files):
            if not announced:print('Waiting for pinned recording bundle',person,flush=True);announced=True
            assert hashes()==loaded;time.sleep(5)
        assert hashes()==loaded
        assert shutil.disk_usage(ROOT).free>4*1024**3,'Keep 4 GiB free for preprocessing'
        print('Preprocessing added training ID',person,flush=True)
        spatial_features.extract(ROOT/'sample',[person],ROOT/'out/spatial/covariances')
        clean_signals.extract_clean(ROOT/'sample',[person],OUT/'base')
        cardio_pupil.extract(ROOT/'sample',[person],OUT/'cardio')
        breathing_gaze.extract([person])
        assert hashes()==loaded;completed.append(person)
        (OUT/'preprocessing_progress.json').write_text(json.dumps({'source_hashes':loaded,'completed_ids':completed,
            'target_ids':plan['added_training_ids'],'all_complete':len(completed)==28,
            'role':'Training/development only; no reserved IDs processed'},indent=2))
    print('All 28 added training IDs have covariance, EEG/EDA, ECG/pupil and breathing/eye features',flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):run()
