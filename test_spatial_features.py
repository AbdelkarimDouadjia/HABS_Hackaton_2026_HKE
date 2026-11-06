import unittest
import numpy as np
from spatial_features import CHANNELS,BASIS,covariance_epoch


class SpatialFeatureChecks(unittest.TestCase):
    def signal(self):
        rng=np.random.default_rng(12);t=np.arange(2500)/250
        return rng.normal(size=(len(CHANNELS),2500))+6*np.sin(2*np.pi*10*t+np.arange(len(CHANNELS))[:,None]/5)

    def test_basis_removes_common_reference(self):
        np.testing.assert_allclose(BASIS@np.ones(len(CHANNELS)),0,atol=1e-12)
        np.testing.assert_allclose(BASIS@BASIS.T,np.eye(len(CHANNELS)-1),atol=1e-12)

    def test_covariances_are_spd_and_dc_invariant(self):
        x=self.signal();c,q=covariance_epoch(x,250)
        cc,qq=covariance_epoch(x+np.arange(len(CHANNELS))[:,None]*1000,250)
        self.assertGreater(q,.9);self.assertEqual(c.shape,(3,5,31,31))
        np.testing.assert_allclose(c,cc,atol=1e-9);self.assertTrue((np.linalg.eigvalsh(c)>0).all())

    def test_flat_or_incomplete_data_remain_missing(self):
        for x in [np.zeros((len(CHANNELS),2500)),self.signal()[:,:2499]]:
            c,q=covariance_epoch(x,250);self.assertEqual(q,0);self.assertTrue(np.isnan(c).all())


if __name__=='__main__':unittest.main()
