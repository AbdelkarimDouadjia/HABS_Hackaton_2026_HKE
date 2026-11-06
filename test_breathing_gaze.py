import unittest
import numpy as np
from breathing_gaze import respiration_features,eye_features


class BreathingGazeChecks(unittest.TestCase):
    def test_respiration_is_offset_invariant_and_flat_missing(self):
        t=np.arange(10000)/1000;x=np.sin(2*np.pi*.3*t)
        a,q=respiration_features(x,1000);b,_=respiration_features(x+1000,1000)
        np.testing.assert_allclose(a,b,atol=1e-6,equal_nan=True);self.assertEqual(q,1.)
        self.assertAlmostEqual(a[6],18.,delta=6.)
        missing,q=respiration_features(np.ones(10000),1000);self.assertEqual(q,0.);self.assertTrue(np.isnan(missing).all())

    def test_eye_motion_uses_unit_directions_and_video_only_samples(self):
        t=np.arange(2400)/200-1;angle=.05*np.sin(2*np.pi*t)
        v=np.column_stack([np.sin(angle),np.zeros(len(t)),np.cos(angle)])
        d=np.stack([v,v]);p=np.full((2,len(t)),4.);xy=np.stack([np.sin(t),np.cos(t)])
        a,q=eye_features(t,xy,p,d,0.)
        changed=d.copy();changed[:,(t<0)|(t>=10),:]=np.nan
        b,_=eye_features(t,xy+1000,p,changed,0.)
        np.testing.assert_allclose(a,b,atol=1e-7,equal_nan=True);self.assertGreater(q,.9)
        self.assertTrue(a[0]>0);self.assertTrue(np.isfinite(a).all())
        _,bad=eye_features(t,xy,p,np.zeros_like(d),0.);self.assertEqual(bad,0.)


if __name__=='__main__':unittest.main()
