import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from cardio_pupil import ECG_COLS,PUPIL_COLS,ecg_features,pupil_features,packed_pupil_times,extract


class ModalChecks(unittest.TestCase):
    def test_changed_source_cannot_stamp_cache(self):
        with tempfile.TemporaryDirectory() as folder,patch('cardio_pupil.LOADED_SIGNATURE','old source'):
            with self.assertRaisesRegex(AssertionError,'Source changed'):
                extract(Path(folder),[],Path(folder)/'output')

    def test_high_rate_jitter_retains_good_pupil_trace(self):
        t=np.arange(1660)/166
        eye=3.+.05*np.sin(2*np.pi*70*t)+.02*t
        values,q=pupil_features(t,[eye,eye+.1],0)
        self.assertGreater(q,.9)
        self.assertGreater(values[PUPIL_COLS.index('pupil_change')],0)

    def test_synthetic_ecg_rate_and_polarity(self):
        for fs in (999,1000):
            t=np.arange(10*fs)/fs
            x=np.zeros_like(t)
            for beat in np.arange(.5,10,60/72):x+=np.exp(-.5*((t-beat)/.015)**2)
            f,q,_,_=ecg_features(x,fs); g,qq,_,_=ecg_features(-x,fs)
            self.assertGreater(q,0);self.assertAlmostEqual(f[0],72,delta=1)
            np.testing.assert_allclose(f,g,atol=1e-10)

    def test_flat_ecg_is_unavailable(self):
        f,q,_,_=ecg_features(np.ones(10000),1000)
        self.assertEqual(q,0);self.assertTrue(np.isnan(f).all())

    def test_no_peak_indices_remain_valid_indices(self):
        f,q,peaks,filtered=ecg_features(np.arange(10000,dtype=float),1000)
        self.assertEqual(q,0);self.assertEqual(len(filtered[peaks]),0)

    def test_ecg_dc_offset_does_not_create_edge_artifacts(self):
        t=np.arange(10000)/1000
        x=sum(np.exp(-.5*((t-b)/.015)**2) for b in np.arange(.5,10,60/72))
        f,q,_,_=ecg_features(x,1000);g,qq,_,_=ecg_features(x+1000,1000)
        self.assertEqual(q,qq);np.testing.assert_allclose(f,g,atol=1e-8)

    def test_packed_clock_keeps_missing_tail_missing(self):
        times,filler,count=packed_pupil_times(100000,1000,166.4,.002,16600)
        self.assertEqual(len(times),count-filler)
        self.assertLess(times[-1],99.99)
        self.assertTrue((np.diff(times)>0).all())
        with self.assertRaises(ValueError):packed_pupil_times(100,1000,2000,0,50)

    def test_pupil_relative_change_and_missing_eye(self):
        t=np.arange(1660)/166
        eye=3.+.02*np.sin(2*np.pi*.3*t)+.3/(1+np.exp(-(t-5)))
        values,q=pupil_features(t,[eye,eye+.2],0)
        self.assertGreater(q,.9);self.assertGreater(values[PUPIL_COLS.index('pupil_change')],0)
        f,q=pupil_features(t,[np.zeros_like(eye),np.zeros_like(eye)],0)
        self.assertEqual(q,0);self.assertTrue(np.isnan(f).all())


if __name__=='__main__':unittest.main()
