import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import erp_study as study


class ERPReadoutChecks(unittest.TestCase):
    def test_query_targets_are_hidden_and_missing_erps_use_baseline(self):
        rng=np.random.default_rng(659);rows=[]
        for pid in range(6):
            for i in range(18):rows.append({**dict(zip(study.features.COLS,rng.normal(size=len(study.features.COLS)))),
                **{name:rng.uniform(2,8) for name in study.distribution.previous.READOUTS},
                'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy','video':str(i),
                'rating_arousal':rng.uniform(1,9),'erp_quality':1.})
        frame=pd.DataFrame(rows);train=frame.loc[frame.participant_id.ne('5')];valid=frame.loc[frame.participant_id.eq('5')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=study.predict(train,valid);b=study.predict(train,blind)
        altered=valid.copy();altered.rating_arousal=10-altered.rating_arousal
        with threadpool_limits(limits=1):zero_check=study.predict(train,altered)
        for setting in a:
            self.assertEqual(len(a[setting]),13 if setting=='zero' else 27)
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())
        for name in a['zero']:np.testing.assert_array_equal(a['zero'][name],zero_check['zero'][name])
        missing=valid.copy();missing[study.features.COLS]=np.nan;missing.erp_quality=0.
        with threadpool_limits(limits=1):c=study.predict(train,missing)
        for name,pred in c['zero'].items():
            if name.startswith(('raw_','aligned_')):np.testing.assert_array_equal(pred,c['zero']['intended_median'])
        for name,pred in c['ten_ratings'].items():
            if name.startswith(('raw_','aligned_')) and name.endswith('_hierarchical'):
                np.testing.assert_array_equal(pred,c['ten_ratings']['hierarchical_style'])


if __name__=='__main__':unittest.main()
