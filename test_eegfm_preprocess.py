import unittest
import numpy as np
from eegfm_features import preprocess


class EEGFMPreprocessChecks(unittest.TestCase):
    def test_dc_offsets_do_not_create_features(self):
        t=np.arange(10000)/1000;x=np.stack([10*np.sin(2*np.pi*10*t+p) for p in np.arange(8)])
        a,q=preprocess(x,1000);b,qq=preprocess(x+np.arange(8)[:,None]*10000,1000)
        self.assertEqual(q,1);self.assertEqual(qq,1);self.assertEqual(a.shape,(8,2000))
        np.testing.assert_allclose(a,b,atol=1e-7)

    def test_flat_and_partial_input(self):
        a,q=preprocess(np.zeros((8,10000)),1000);self.assertEqual(q,0);self.assertTrue((a==0).all())
        with self.assertRaises(ValueError):preprocess(np.zeros((8,9999)),1000)

    def test_units_and_notch(self):
        t=np.arange(10000)/1000;x=np.stack([10*np.sin(2*np.pi*10*t)+10*np.sin(2*np.pi*50*t) for _ in range(8)])
        a,q=preprocess(x,1000);freq=np.fft.rfftfreq(1600,1/200);amp=abs(np.fft.rfft(a[0,200:-200]))
        self.assertGreater(amp[np.argmin(abs(freq-10))],10*amp[np.argmin(abs(freq-50))]);self.assertLess(np.std(a),.15)


if __name__=='__main__':unittest.main()
