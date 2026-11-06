import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hierarchical_style_study import fit_prior,predict


class HierarchicalStyleChecks(unittest.TestCase):
    def test_latent_covariance_removes_sampling_variation(self):
        rng=np.random.default_rng(836);rows=[]
        for person in range(60):
            common=rng.normal(scale=.5)
            for category in ['fear','joy','neutral','sadness']:
                effect=common+rng.normal(scale=.4)
                for _ in range(8):rows.append({'participant_id':str(person),'intended_emotion':category,
                                              'rating_arousal':5+effect+rng.normal()})
        train=pd.DataFrame(rows)
        with threadpool_limits(limits=1):a=fit_prior(train,'median_cov');b=fit_prior(train,'latent_0.1')
        self.assertLess(np.trace(b['covariance']),np.trace(a['covariance']))
        self.assertGreater(np.linalg.eigvalsh(b['covariance']).min(),0)

    def test_every_method_ignores_query_ratings(self):
        rng=np.random.default_rng(84);rows=[]
        for pid in range(6):
            for i in range(20):rows.append({'participant_id':str(pid),'intended_emotion':['fear','joy','neutral'][i%3],
                                           'video':str(i),'rating_arousal':rng.uniform(1,9)})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('5')];valid=f.loc[f.participant_id.eq('5')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=predict(train,valid);b=predict(train,blind)
        self.assertEqual(len(a),25)
        for name in a:
            np.testing.assert_allclose(a[name],b[name],atol=1e-10);self.assertTrue(np.isfinite(a[name]).all())
            self.assertTrue(((a[name]>=1)&(a[name]<=9)).all())


if __name__=='__main__':unittest.main()
