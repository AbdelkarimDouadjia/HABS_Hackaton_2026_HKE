import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from breathing_gaze_study import GROUPS,NEW,QUALITY,predict


class BreathingReadoutChecks(unittest.TestCase):
    def test_target_blindness_and_missing_new_sensor_fallback(self):
        rng=np.random.default_rng(93);columns=list(dict.fromkeys(GROUPS['fusion']));rows=[]
        for pid in range(5):
            for i in range(16):
                rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                    'participant_id':str(pid),'intended_emotion':'fear' if i%2 else 'joy',
                    'video':str(i),'rating_arousal':rng.uniform(1,9)})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        dropout=blind.copy();dropout[NEW]=np.nan;dropout[QUALITY]=0.
        with threadpool_limits(limits=1):a=predict(train,valid);b=predict(train,blind);d=predict(train,dropout)
        for setting in a:
            self.assertEqual(len(a[setting]),41)
            for name in a[setting]:
                np.testing.assert_allclose(a[setting][name],b[setting][name]);self.assertTrue(np.isfinite(a[setting][name]).all())
                if name.startswith(('resp_','eye_','new_')):
                    ref='intended_median' if setting=='zero' else 'category_style'
                    np.testing.assert_allclose(d[setting][name],d[setting][ref])


if __name__=='__main__':unittest.main()
