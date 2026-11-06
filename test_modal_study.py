import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from modal_study import GROUPS,CANDIDATES,predict,select
from improve_models import strict_training


class ModelChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(55);columns=GROUPS['all'];rows=[]
        for person in range(5):
            for trial in range(20):
                rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                             'participant_id':str(person),'video':f'v{person}_{trial}',
                             'start_s':trial,'start_marker':trial,'rating_arousal':rng.uniform(1,9),'cohort':2})
        return pd.DataFrame(rows)

    def test_every_candidate_is_bounded_and_label_blind(self):
        frame=self.fixture();test=frame.loc[frame.participant_id=='4'].copy();train=strict_training(frame,test)
        changed=test.copy();changed.rating_arousal=-999
        for name in CANDIDATES:
            p=predict(name,train,test);self.assertTrue(np.isfinite(p).all(),name)
            self.assertTrue(((p>=1)&(p<=9)).all(),name)
            np.testing.assert_allclose(p,predict(name,train,changed))

    def test_missing_modalities_and_late_fusion(self):
        frame=self.fixture();test=frame.loc[frame.participant_id=='4'].copy();train=strict_training(frame,test)
        test[GROUPS['new']]=np.nan;test[['ecg_quality','pupil_quality']]=0.
        self.assertTrue(np.isfinite(predict('all_1000',train,test)).all())
        np.testing.assert_allclose(predict('late',train,test),.5*predict('base_1000',train,test)+.5*predict('new_1000',train,test))

    def test_selection_excludes_test_id_and_video(self):
        frame=self.fixture();test=frame.loc[frame.participant_id=='4'];pool=strict_training(frame,test)
        with patch('modal_study.CANDIDATES',['training_mean','new_1000']):w,s=select(pool)
        self.assertEqual(set(w),{'zero','calibrated'});self.assertNotIn('4',set(s.validation_id))


if __name__=='__main__':unittest.main()
