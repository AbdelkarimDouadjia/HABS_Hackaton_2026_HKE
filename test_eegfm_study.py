import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from eegfm_study import head_predictions
from modal_study import GROUPS


class FoundationReadoutChecks(unittest.TestCase):
    def test_all_heads_ignore_query_targets(self):
        rng=np.random.default_rng(44);rows=[]
        for pid in range(5):
            for i in range(20):
                rows.append({**dict(zip(GROUPS['all'],rng.normal(size=len(GROUPS['all'])))),
                    'participant_id':str(pid),'fm_index':len(rows),'rating_arousal':rng.uniform(1,9),
                    'intended_emotion':'fear' if i%2 else 'joy',
                    'default_emotion_label':'fear','expected_emotion_label':'fear','video_theme':'unknown',
                    'age':20,'gender':'unknown'})
        f=pd.DataFrame(rows);e=rng.normal(size=(100,80));train=f.loc[f.participant_id.ne('4')];test=f.loc[f.participant_id.eq('4')].copy()
        changed=test.copy();changed.rating_arousal=-999
        for col in ['default_emotion_label','expected_emotion_label','video_theme','gender']:changed[col]='TESTSUBJECT'
        changed.age=np.nan
        with threadpool_limits(limits=1):a=head_predictions(train,test,e);b=head_predictions(train,changed,e)
        self.assertEqual(len(a),16)
        for name in a:
            np.testing.assert_allclose(a[name],b[name]);self.assertTrue(np.isfinite(a[name]).all());self.assertTrue(((a[name]>=1)&(a[name]<=9)).all())


if __name__=='__main__':unittest.main()
