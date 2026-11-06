"""Same multimodal estimators and primary trials, with measured-duration features."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_duration_data as data
import cohort4_signal_study as fixed

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/signals_duration'
predict=fixed.predict


def hashes():
    return {**fixed.hashes(),**data.hashes(),'cohort4_duration_study.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES=hashes()


def development():
    assert hashes()==LOADED_HASHES;data.wait_for_caches();frame,verified,_=data.load_data()
    OUT.mkdir(parents=True,exist_ok=True);frame.to_csv(OUT/'development_features.csv',index=False)
    config={'source_hashes':hashes(),'development_ids':32,'development_trials':len(frame),'feature_verification':verified,
        'scope':'Same cohort-4 complete-trial primary benchmark, strict held-ID/video exclusions and first-ten calibration labels as fixed-window comparison',
        'sets':fixed.GROUPS,'models':'Unchanged fixed-window Ridge/HGB readouts, blends and half-offset/hierarchical calibration; no outcome-driven changes to the estimators',
        'input_boundary':'Measured BDF offset minus50ms, capped at10s; minimum usable6s; original ten-second definitions retained at D=10',
        'fallback':'All primary targets retained; unavailable query signals exactly use the corresponding context control',
        'metadata_control':'Actual duration, presentation/block position and observed sensor availability; no current response timing or query targets',
        'fresh_test_opened':False,'fresh_gate':{'minimum_absolute_gain':.01,'minimum_fraction_improved_ids':.6,'require_descriptive_ci_above_zero':True},
        'large_gain_target_relative':.2}
    (OUT/'study_plan.json').write_text(json.dumps(config,indent=2));rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=data.fixed.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train=data.fixed.context.strict_training(frame,valid)
        query=valid.iloc[10:].loc[data.fixed.context.distribution.previous.hierarchy.style.query_mask(valid,10)]
        for setting,models in predict(train,valid).items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(table.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        print('Measured-duration multimodal development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
