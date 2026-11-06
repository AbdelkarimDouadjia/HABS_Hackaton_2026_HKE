import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from expanded_modal_study import SETS,predict


class ExpandedModalChecks(unittest.TestCase):
    def test_predictions_ignore_every_query_rating_after_calibration(self):
        rng=np.random.default_rng(784);rows=[];columns=list(dict.fromkeys(SETS['fusion']))
        for pid in range(5):
            for i in range(18):rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                'video':str(i),'rating_arousal':rng.uniform(1,9)})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=predict(train,valid);b=predict(train,blind)
        self.assertEqual(len(a['zero']),13);self.assertEqual(len(a['ten_ratings']),27)
        for setting in a:
            for name in a[setting]:
                np.testing.assert_allclose(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())


if __name__=='__main__':unittest.main()
