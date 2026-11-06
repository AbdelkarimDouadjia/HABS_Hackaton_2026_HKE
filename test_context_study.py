import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from context_study import CANDIDATES,CAT,predict
from modal_study import GROUPS


class ContextChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(91);rows=[]
        for pid in range(5):
            for i in range(20):
                rows.append({**dict(zip(GROUPS['all'],rng.normal(size=len(GROUPS['all'])))),
                    **{col:('fear' if i%2 else 'relaxation') for col in CAT},'age':20+pid*10,
                    'participant_id':str(pid),'video':f'v{pid}_{i}','start_s':i,'start_marker':i,
                    'rating_arousal':float((6 if i%2 else 2)+rng.normal(scale=.2))})
        return pd.DataFrame(rows)

    def test_predictors_ignore_all_query_outcomes_and_identifiers(self):
        f=self.fixture();t=f.loc[f.participant_id.ne('4')];v=f.loc[f.participant_id.eq('4')].copy()
        changed=v.copy();changed.rating_arousal=-999;changed['rating_valence']=999
        changed['final_emotion_label']='target-derived';changed['self_reported_emotion_1']='target-derived'
        changed.video='renamed';changed.participant_id='renamed';changed.start_marker=99999
        with threadpool_limits(limits=1):
            for name in CANDIDATES:
                a=predict(name,t,v);b=predict(name,t,changed)
                np.testing.assert_allclose(a,b,atol=1e-10);self.assertTrue(np.isfinite(a).all());self.assertTrue(((a>=1)&(a<=9)).all())

    def test_unknown_categories_and_missing_age_are_supported(self):
        f=self.fixture();t=f.loc[f.participant_id.ne('4')];v=f.loc[f.participant_id.eq('4')].copy()
        for col in CAT:v[col]='never seen'
        v.age=np.nan
        with threadpool_limits(limits=1):
            for name in CANDIDATES:self.assertTrue(np.isfinite(predict(name,t,v)).all(),name)


if __name__=='__main__':unittest.main()
