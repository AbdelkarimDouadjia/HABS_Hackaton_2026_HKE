import unittest
import numpy as np
import duration_physiology as study


class DurationChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(815);fs=1000;t=np.arange(10000)/fs
        eeg=rng.normal(scale=3,size=(len(study.old_eeg.ELECTRODES),len(t)))+5*np.sin(2*np.pi*10*t)
        ecg=np.zeros_like(t)
        for beat in np.arange(.7,10,.8):ecg+=np.exp(-.5*((t-beat)/.015)**2)
        resp=np.sin(2*np.pi*.24*t)+.03*t
        gtime=np.arange(12000)/fs;gsr=(.02+.2*np.sin(gtime*.5)+.01*gtime)*1e6
        times=np.arange(2000)/200;eyes=np.array([4+.1*np.sin(times*1.1)+.01*times,4.1+.1*np.sin(times*1.1)+.01*times])
        angle=.1*np.sin(times*2);directions=np.stack([np.c_[np.sin(angle),np.zeros(len(times)),np.cos(angle)]]*2)
        xy=np.array([100+20*np.sin(times),100+20*np.cos(times)])
        return fs,eeg,ecg,resp,gsr,times,eyes,directions,xy

    def test_ten_second_features_match_original_definitions(self):
        fs,eeg,ecg,resp,gsr,times,eyes,directions,xy=self.fixture()
        pairs=[(study.eeg(eeg,study.old_eeg.ELECTRODES,fs,10),study.old_eeg.eeg_trial(eeg,study.old_eeg.ELECTRODES,fs)),
            (study.eda(gsr,fs,10),study.old_eeg.eda_trial(gsr,fs)[1:3]),
            (study.ecg(ecg,fs,10),study.old_cardio.ecg_features(ecg,fs)[:2]),
            (study.pupil(times,eyes,0,10),study.old_cardio.pupil_features(times,eyes,0)),
            (study.respiration(resp,fs,10),study.old_body.respiration_features(resp,fs)),
            (study.eye(times,xy,eyes,directions,0,10),study.old_body.eye_features(times,xy,eyes,directions,0))]
        for (a,q),(b,r) in pairs:
            np.testing.assert_allclose(a,b,atol=1e-10,equal_nan=True);self.assertAlmostEqual(q,r,places=12)

    def test_shorter_epoch_does_not_read_post_video_samples(self):
        fs,eeg,ecg,resp,gsr,times,eyes,directions,xy=self.fixture();duration=8.
        changed=eeg.copy();changed[:,8000:]=1e8
        a=study.eeg(study.samples(eeg,fs,0,duration),study.old_eeg.ELECTRODES,fs,duration)
        b=study.eeg(study.samples(changed,fs,0,duration),study.old_eeg.ELECTRODES,fs,duration)
        np.testing.assert_array_equal(a[0],b[0]);self.assertGreater(a[1],.8)
        changed_eyes=eyes.copy();changed_eyes[:,times>=duration]=np.nan
        a=study.pupil(times,eyes,0,duration);b=study.pupil(times,changed_eyes,0,duration)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1],1.)
        self.assertGreater(study.ecg(ecg[:8000],fs,duration)[1],0)
        self.assertEqual(study.eda(gsr[:10000],fs,duration)[1],1.)
        self.assertEqual(study.respiration(resp[:8000],fs,duration)[1],1.)
        self.assertGreater(study.eye(times,xy,eyes,directions,0,duration)[1],.9)


if __name__=='__main__':unittest.main()
