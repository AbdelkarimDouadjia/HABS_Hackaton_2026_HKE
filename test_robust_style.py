import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from robust_style_study import robust_posterior,predict
from rating_style_study import posterior


class RobustStyleChecks(unittest.TestCase):
    def test_robust_fit_limits_one_extreme_calibration_rating(self):
        c=np.full((12,12),4.);r=np.zeros(10);r[-1]=8
        gaussian=posterior(c,r,10,.5)
        robust,trace=robust_posterior(c,r,10,.5,'student',3.)
        self.assertTrue((abs(robust)<abs(gaussian)/3).all())
        self.assertTrue((np.diff(trace)<=1e-7).all())

    def test_all_predictions_ignore_later_ratings(self):
        rng=np.random.default_rng(77);rows=[]
        for person in range(5):
            for i in range(18):
                rows.append({'participant_id':str(person),'intended_emotion':['fear','joy','neutral'][i%3],
                             'rating_arousal':rng.uniform(1,9),'video':str(i)})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=predict(train,valid);b=predict(train,blind)
        self.assertEqual(len(a),39)
        for name in a:
            np.testing.assert_allclose(a[name],b[name]);self.assertTrue(np.isfinite(a[name]).all())
            self.assertTrue(((a[name]>=1)&(a[name]<=9)).all())


if __name__=='__main__':unittest.main()
