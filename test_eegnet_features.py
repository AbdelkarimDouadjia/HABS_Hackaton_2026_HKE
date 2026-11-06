import unittest
import numpy as np
import eegnet_features as study


class EEGTensorChecks(unittest.TestCase):
    def test_fixed_window_and_channel_offset_invariance(self):
        rng=np.random.default_rng(74);x=rng.normal(scale=4,size=(32,8000))
        a,q=study.preprocess(x,1000);after=x.copy();after[:,6000:]=1e8
        b,r=study.preprocess(after,1000);shift=x+rng.normal(scale=50,size=(32,1));c,s=study.preprocess(shift,1000)
        self.assertEqual(a.shape,(32,1500));self.assertEqual(q,1.);self.assertEqual(q,r);self.assertEqual(q,s)
        np.testing.assert_array_equal(a,b);np.testing.assert_allclose(a,c,atol=1e-7)

    def test_missing_or_flat_tensors_are_unavailable(self):
        for x in [np.zeros((32,6000)),np.ones((32,5999)),np.full((32,6000),np.nan)]:
            with np.errstate(all='ignore'):a,q=study.preprocess(x,1000)
            self.assertEqual(q,0.);self.assertFalse(a.any())


if __name__=='__main__':unittest.main()
