import unittest
import numpy as np
from regional_eegfm_features import pool_regions,REGIONS


class RegionalTokenChecks(unittest.TestCase):
    def test_regions_match_the_original_feature_extractor(self):
        from process import REGIONS as original
        self.assertEqual(REGIONS,original)

    def test_spatial_pooling_is_invariant_to_joint_channel_reordering(self):
        rng=np.random.default_rng(495);names=['Fp1','Fp2','F3','F4','C3','C4','P3','P4']
        x=rng.normal(size=(2,len(names),10,200));order=rng.permutation(len(names))
        a=pool_regions(x.reshape(2,-1,200),names)
        b=pool_regions(x[:,order].reshape(2,-1,200),[names[i] for i in order])
        np.testing.assert_allclose(a,b,atol=1e-6);self.assertEqual(a.shape,(2,2000))

    def test_temporal_contrasts_preserve_late_activity(self):
        names=['Fp1','Fp2','F3','F4','C3','C4','P3','P4'];x=np.zeros((1,len(names),10,200));x[:,:,-3:]=1
        features=pool_regions(x.reshape(1,-1,200),names)
        np.testing.assert_allclose(features[:,1400:],1)
        np.testing.assert_allclose(features[:,600:800],0)


if __name__=='__main__':unittest.main()
