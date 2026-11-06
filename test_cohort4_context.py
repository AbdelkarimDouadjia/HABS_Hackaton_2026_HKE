import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_context_study as study


class Cohort4ContextChecks(unittest.TestCase):
    def test_queries_and_unreleased_descriptors_do_not_enter_context_predictions(self):
        rng=np.random.default_rng(618);rows=[]
        for pid in range(6):
            for i in range(18):rows.append({'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':rng.uniform(1,9),'video':str(i),'cohort':4})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('5')];valid=frame.loc[frame.participant_id.eq('5')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        for c in ['default_emotion_label','expected_emotion_label','final_emotion_label','rating_valence','age']:blind[c]='TESTSUBJECT'
        with threadpool_limits(limits=1):a=study.predict(train,valid);b=study.predict(train,blind)
        self.assertEqual(len(a),17)
        for name in a:
            np.testing.assert_array_equal(a[name],b[name]);self.assertTrue(np.isfinite(a[name]).all())


if __name__=='__main__':unittest.main()
