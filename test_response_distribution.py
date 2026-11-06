import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import response_distribution_study as study


class ResponseDistributionChecks(unittest.TestCase):
    def test_density_median_and_endpoint_atoms(self):
        p=np.zeros((4,study.BINS));p[0,0]=1;p[1,-1]=1;p[2,5]=1;p[3,0]=.25;p[3,1]=.75
        np.testing.assert_allclose(study.distribution_median(p),[1,9,2.125,1+study.STEP/3])
        np.testing.assert_array_equal(study.rating_bins([1,1.01,1.25,8.999,9]),[0,1,2,32,33])
        with self.assertRaises(ValueError):study.rating_bins([np.nan])

    def test_latent_response_styles_learn_and_ignore_query_targets(self):
        rng=np.random.default_rng(319);rows=[]
        for person in range(24):
            for i in range(24):rows.append({'participant_id':str(person),'intended_emotion':'fear' if i%2 else 'joy',
                'rating_arousal':float(np.clip((2 if person%2 else 8)+rng.normal(scale=.2),1,9))})
        train=pd.DataFrame(rows);valid=train.loc[train.participant_id.eq('1')].reset_index(drop=True)
        train=train.loc[train.participant_id.ne('1')]
        with threadpool_limits(limits=1):model=study.fit_distribution(train,2)
        a,w=study.predictive_distribution(model,valid,1.)
        self.assertLess(study.distribution_median(a).mean(),3);self.assertGreater(w.max(),.95)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        b,v=study.predictive_distribution(model,blind,1.)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(w,v)
        self.assertTrue((np.diff(model['trace'])>=-1e-7).all())


if __name__=='__main__':unittest.main()
