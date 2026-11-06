import unittest
import numpy as np
import erp_features as study


class ERPChecks(unittest.TestCase):
    def test_event_response_and_channel_offset_invariance(self):
        rng=np.random.default_rng(41);fs=1000;t=np.arange(12*fs)/fs-2
        x=rng.normal(scale=2,size=(32,len(t)));response=x.copy()
        for name in study.ROIS['centroparietal']:
            response[study.spatial.CHANNELS.index(name)]+=5*np.exp(-.5*((t-.6)/.18)**2)
        a,q=study.epoch_features(x,fs,study.spatial.CHANNELS);b,r=study.epoch_features(response,fs,study.spatial.CHANNELS)
        shifted=response+rng.normal(scale=100,size=(32,1))
        c,s=study.epoch_features(shifted,fs,study.spatial.CHANNELS)
        self.assertEqual(q,1.);self.assertEqual(r,1.);self.assertEqual(s,1.)
        self.assertEqual(len(b),len(study.COLS));self.assertTrue(np.isfinite(b).all())
        for column in ['erp_centroparietal_w3','erp_centroparietal_w4','erp_lpp_CP1']:
            index=study.COLS.index(column);self.assertGreater(b[index]-a[index],1.)
        np.testing.assert_allclose(b,c,atol=1e-10)

    def test_missing_and_incomplete_epochs_are_not_invented_signal(self):
        x=np.zeros((32,12000));x[:10]=np.nan
        values,q=study.epoch_features(x,1000,study.spatial.CHANNELS)
        self.assertTrue(np.isnan(values).all());self.assertEqual(q,0.)
        values,q=study.epoch_features(x[:,:-1],1000,study.spatial.CHANNELS)
        self.assertTrue(np.isnan(values).all());self.assertEqual(q,0.)


if __name__=='__main__':unittest.main()
