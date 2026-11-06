"""Measure training-pool expansion on fixed observed IDs, then develop on all 68 IDs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import robust_style_study as models
from improve_models import strict_training
from participant_study import chronological

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/expanded_pool/context'


def hashes():
    return {**models.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
                               for n in ['expanded_context_study.py','expanded_pool_protocol.json']}}


LOADED_HASHES=hashes()


def load_data():
    plan=json.loads((ROOT/'expanded_pool_protocol.json').read_text())
    frame=models.previous.load_trials(plan['development_ids'])
    assert frame.participant_id.nunique()==68 and set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    return frame,plan


def development():
    frame,plan=load_data();old=set(plan['existing_development_ids']);rows=[];records=[]
    frame.to_csv(OUT/'development_trials.csv',index=False)
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=chronological(frame.loc[frame.participant_id.eq(pid)]);query=valid.iloc[10:].loc[models.previous.style.query_mask(valid,10)]
        pools={'expanded68':frame}
        if pid in old:pools['original40']=frame.loc[frame.participant_id.isin(old)]
        for name,pool in pools.items():
            train=strict_training(pool,valid)
            for candidate,pred in models.predict(train,valid).items():
                rows.append({'participant_id':pid,'pool':name,'model':candidate,'mae':float(np.mean(abs(query.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'train_ids':train.participant_id.nunique(),'query_rows':len(query),'existing_id':pid in old})
                for (_,trial),value in zip(query.iterrows(),pred):
                    records.append({'participant_id':pid,'pool':name,'model':candidate,'start_marker':trial.start_marker,
                                    'target':trial.rating_arousal,'prediction':value})
        print('Expanded-context development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False)
    pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['pool','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    matched=[]
    for candidate,g in scores.loc[scores.existing_id].groupby('model'):
        wide=g.pivot(index='participant_id',columns='pool',values='mae');d=(wide.original40-wide.expanded68).to_numpy()
        boot=np.random.default_rng(20261112).integers(0,len(d),size=(10000,len(d)))
        lo,hi=np.quantile(d[boot].mean(axis=1),[.025,.975])
        matched.append({'model':candidate,'original40_mae':wide.original40.mean(),'expanded68_mae':wide.expanded68.mean(),
                        'gain':d.mean(),'ci_low':lo,'ci_high':hi,'improved_ids':int((d>1e-12).sum()),'ids':len(d)})
    pd.DataFrame(matched).to_csv(OUT/'matched_training_size.csv',index=False)
    config={'source_hashes':hashes(),'development_ids':68,'development_trials':len(frame),'fixed_evaluation_ids':40,
            'primary':'Matched training-size comparison on the same 40 observed IDs/query trials: original40 versus expanded68 training pool',
            'secondary':'Exploratory leave-ID/video-out development across all 68 IDs; the added 28 IDs are training/development, not final confirmation',
            'reserved_test_ids':plan['reserved_test_ids'],'calibration_budget':10,
            'scope':'No independent improvement claim; training-only expansion selected from file/ID availability before new outcomes were analyzed'}
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['pool','mae']).groupby('pool').head(6).to_string(index=False),flush=True)
    print(pd.DataFrame(matched).sort_values('expanded68_mae').head(6).to_string(index=False),flush=True)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):development()
