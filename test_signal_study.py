"""Model and comparison contracts for the final preprocessing study."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from improve_models import FEATURES, strict_training
from signal_study import CANDIDATES, GROUPS, predict, select


class SignalChecks(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(31)
        columns = list(dict.fromkeys(FEATURES['all'] + sum(GROUPS.values(), [])))
        rows = []
        for person in range(5):
            for trial in range(20):
                rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                             'participant_id':str(person), 'video':f'v{person}_{trial}',
                             'start_s':float(trial), 'start_marker':trial, 'rating_arousal':rng.integers(1,10),
                             'eeg_quality':1.,'gsr_quality':1.,'clean_eeg_quality':1.,'clean_gsr_quality':1.})
        return pd.DataFrame(rows)

    def test_all_candidates_are_bounded_and_do_not_read_test_labels(self):
        data = self.fixture(); test = data.loc[data.participant_id=='4'].copy()
        train = strict_training(data,test)
        changed = test.copy(); changed.rating_arousal = -999
        for name in CANDIDATES:
            first = predict(name,train,test)
            self.assertTrue(np.isfinite(first).all(),name)
            self.assertTrue(((first>=1)&(first<=9)).all(),name)
            np.testing.assert_allclose(first,predict(name,train,changed))

    def test_voltage_calibration_ablation_matches_when_values_match(self):
        data = self.fixture()
        data[GROUPS['cal']] = data[GROUPS['voltage']].to_numpy()
        test = data.loc[data.participant_id=='4']; train = strict_training(data,test)
        np.testing.assert_allclose(predict('cal_10',train,test),predict('voltage_10',train,test))

    def test_unavailable_clean_modality_is_imputed(self):
        data=self.fixture(); test=data.loc[data.participant_id=='4'].copy(); train=strict_training(data,test)
        test[GROUPS['eda']]=np.nan; test['clean_gsr_quality']=0.
        self.assertTrue(np.isfinite(predict('fusion_1000',train,test)).all())

    def test_selection_cannot_use_outer_subject_or_videos(self):
        data=self.fixture(); test=data.loc[data.participant_id=='4']
        train=strict_training(data,test)
        with patch('signal_study.CANDIDATES',['training_mean','fusion_1000']):
            winners,scores=select(train)
        self.assertEqual(set(winners),{'zero','calibrated'})
        self.assertNotIn('4',set(scores.validation_id))
        self.assertEqual(scores.groupby(['setting','candidate']).validation_rows.sum().nunique(),2)


if __name__=='__main__': unittest.main()
