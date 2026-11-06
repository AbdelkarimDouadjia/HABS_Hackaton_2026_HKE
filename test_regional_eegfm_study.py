import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from regional_eegfm_study import predict


class RegionalReadoutChecks(unittest.TestCase):
    def test_readouts_ignore_later_query_targets(self):
        rng=np.random.default_rng(594);rows=[]
        for person in range(5):
            for i in range(18):rows.append({'participant_id':str(person),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':rng.uniform(1,9),'video':str(i),'regional_index':len(rows)})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        r=rng.normal(size=(len(f),4000));g=rng.normal(size=(len(f),800))
        with threadpool_limits(limits=1):a=predict(train,valid,r,g);b=predict(train,blind,r,g)
        for setting in a:
            self.assertEqual(len(a[setting]),17 if setting=='zero' else 19)
            for name in a[setting]:
                np.testing.assert_allclose(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())


if __name__=='__main__':unittest.main()
