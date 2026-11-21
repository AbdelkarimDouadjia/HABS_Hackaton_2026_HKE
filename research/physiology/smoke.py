"""Small synthetic fixture for the C1 scoring contract."""
import numpy as np
import pandas as pd

from .model import FEATURES, QUALITY, compare_errors, id_scores, score


def exercise():
    def row(pid, order, video, bias):
        base = dict(participant_id=pid, day=2, start_marker=int(order+1), video=video,
                    canonical_video=video,intended_emotion="fixture",metadata_order=order+1,actual_duration=8.0,
                    observed_exposure=1,start_s=12.0*order,status="ok",rating_arousal=5.0,rating_valence=6.0)
        return base | dict.fromkeys(QUALITY,.95) | {c:bias+.09*order+.017*j for j,c in enumerate(FEATURES)}
    train=pd.DataFrame([row(pid,i,f"v{i}",bias) for pid,bias in (("synthetic_train_a",0),("synthetic_train_b",.32))
                        for i in range(12)])
    test=pd.DataFrame([row("synthetic_held",i,f"v{i}" if i<12 else "unseen" if i==12 else "v0",.6) for i in range(14)])
    test.loc[9,FEATURES[0]]=np.nan
    weights={"EEG":1,"ECG":1,"EDA":.3,"Respiration":1,"Pupil":0}
    errors, cases, _, _=score(train,test,weights)
    assert cases[0]["C_profile_indices"]==list(range(9))
    assert cases[0]["query_indices"]==[10,11,12] and cases[0]["fallback"]==1
    assert len(id_scores(errors))==1 and len(errors.columns)==43
    np.testing.assert_array_equal(errors.loc[12,["A_"+f for f in FEATURES]].to_numpy(float),
                                  errors.loc[12,["D_"+f for f in FEATURES]].to_numpy(float))
    np.testing.assert_array_equal(errors.to_numpy(),score(train,test,weights)[0].to_numpy())
    raw=np.full((1,len(FEATURES)),2.0)
    out=compare_errors(raw,np.ones_like(raw),weights).reshape(3,-1)
    np.testing.assert_allclose(out[2],[1.0]*6+[1.7]*2+[1.0]*2+[2.0]*2,rtol=0,atol=1e-12)
    return {"schema":1,"mode":"synthetic_smoke","experimental_performance":False,"passed":True,
            "checks":["feature dimensions","held-ID fit exclusion","missing early coordinate without refill",
                      "unsupported-video fallback","weight expansion","balanced scoring schema","determinism"]}
