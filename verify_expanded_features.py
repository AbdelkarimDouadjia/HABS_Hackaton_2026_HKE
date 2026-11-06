"""Verify every added training cache and assemble official-label multimodal features."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import breathing_gaze as signals
import modal_study as previous
from audit_labels import reconcile,analysis_labels
from marker_context import intended_context

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/expanded_pool'


def load_added():
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text());bases=[];cardio=[];eyes=[];eligible=0
    base_sig=hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ['clean_signals.py','process.py','enhanced_features.py'])).hexdigest()
    cardio_sig=hashlib.sha256((ROOT/'cardio_pupil.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    cov_sig=hashlib.sha256((ROOT/'spatial_features.py').read_bytes()+(ROOT/'process.py').read_bytes()).hexdigest()
    for pid in plan['added_training_ids']:
        raw=ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf'
        parent=ROOT/'out/spatial/covariances'/f'{pid}.npz';size=raw.stat().st_size;mtime=raw.stat().st_mtime_ns
        assert json.loads(parent.with_suffix('.json').read_text())=={'source':cov_sig,'size':size,'mtime':mtime}
        base_path=OUT/'base'/f'{pid}.csv';cardio_path=OUT/'cardio'/f'{pid}.csv';eye_path=signals.OUT/f'{pid}.csv'
        assert json.loads(base_path.with_suffix('.json').read_text())=={'source_hash':base_sig,'size':size,'mtime':mtime}
        assert json.loads(cardio_path.with_suffix('.json').read_text())=={'source':cardio_sig,'size':size,'mtime':mtime}
        assert json.loads(eye_path.with_suffix('.json').read_text())=={'source':signals.signature(),'size':size,'mtime':mtime,
            'manifest_sha256':hashlib.sha256(parent.read_bytes()).hexdigest()}
        base=pd.read_csv(base_path);extra=pd.read_csv(cardio_path);eye=pd.read_csv(eye_path)
        with np.load(parent,allow_pickle=False) as z:
            keys=pd.DataFrame({'start_marker':z['marker'],'start_s':z['start_s'],'end_s':z['end_s']})
            eligible+=len(keys)
        for table in [base,extra,eye]:
            assert not table.duplicated(['participant_id','start_marker']).any() and table.participant_id.eq(pid).all()
            paired=keys.merge(table[['start_marker','start_s','end_s']],on='start_marker',validate='one_to_one',suffixes=('_manifest','_cache'))
            assert len(paired)==len(keys)==len(table)
            np.testing.assert_allclose(paired[['start_s_manifest','end_s_manifest']],paired[['start_s_cache','end_s_cache']],atol=1e-8)
        bases.append(base);cardio.append(extra);eyes.append(eye)
    audited=reconcile(pd.concat(bases,ignore_index=True),ROOT/'sample')
    rated=analysis_labels(audited,'official_csv')
    assert rated.cohort.eq(2).all() and rated.timing_error_s.le(.05).all() and rated.metadata_video.notna().all()
    keys=['participant_id','start_marker'];extra=pd.concat(cardio,ignore_index=True);eye=pd.concat(eyes,ignore_index=True)
    frame=rated.merge(extra[keys+previous.GROUPS['new']],on=keys,validate='one_to_one')
    frame=frame.merge(eye[keys+signals.RESP_COLS+signals.EYE_COLS+['resp_quality','eye_quality']],on=keys,validate='one_to_one')
    assert len(frame)==len(rated) and set(frame.participant_id)==set(plan['added_training_ids'])
    frame=frame[['participant_id','day','start_marker','start_s','end_s','video','rating_arousal','cohort']+
                previous.GROUPS['all']+signals.RESP_COLS+signals.EYE_COLS+['resp_quality','eye_quality']].copy()
    frame['intended_emotion']=intended_context(frame);assert frame.intended_emotion.ne('missing_context').all()
    for pid in plan['reserved_test_ids']:
        assert not (ROOT/'sample/PREPROCESSED'/pid/f'{pid}_day-1_task-emotion-video_multimodal.bdf').exists()
    info={'passed':True,'added_training_ids':28,'eligible_windows':eligible,'official_trials':len(frame),
        'unrated_windows':eligible-len(frame),'feature_columns':len(previous.GROUPS['all'])+len(signals.RESP_COLS)+len(signals.EYE_COLS)+2,
        'timing_max_error_s':float(rated.timing_error_s.max()),'metadata_video_disagreements':int(audited.video_disagreement.sum()),
        'quality':frame[previous.GROUPS['quality']+['resp_quality','eye_quality']].mean().to_dict(),
        'labels_sha256':hashlib.sha256((ROOT/'sample/labels_train.csv').read_bytes()).hexdigest(),
        'reserved_test_ids':32,'fresh_signals_unprocessed':True,'scope':'The added IDs are training/development only; official CSV labels retained'}
    return frame,info


if __name__=='__main__':
    frame,report=load_added();frame.to_csv(OUT/'added_training_features.csv',index=False)
    (OUT/'feature_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
