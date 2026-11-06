import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import prestimulus_confirmation as study


class ConfirmationChecks(unittest.TestCase):
    def test_reserved_ids_never_train_and_query_outcomes_never_predict(self):
        rng = np.random.default_rng(829)
        rows = []
        for pid in range(6):
            for i in range(18):
                rows.append({'participant_id': str(pid), 'video': f'{pid}-{i}', 'rating_arousal': rng.uniform(1, 9),
                    'intended_emotion': 'joy' if i % 2 else 'fear', 'pre_expected': 'joy' if i % 2 else 'fear',
                    'pre_default': 'joy' if i % 2 else 'fear', 'pre_source': 'emotinder', 'pre_theme': ['animals', 'accidents'][i % 2]})
        frame = pd.DataFrame(rows)
        dev = frame.loc[frame.participant_id.isin(['0', '1', '2', '3'])].copy()
        valid = frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        dev.loc[dev.index[0], 'video'] = valid.video.iloc[0]
        plan = {'train_ids': ['0', '1', '2', '3'], 'test_ids': ['4', '5'],
            'candidate': 'pre_combined_response_b1_hierarchical', 'reference': 'distribution_k4_t1_b0.25',
            'secondary_controls': study.SECONDARY}
        train = study.training_for(dev, valid, plan)
        self.assertEqual(len(train), len(dev) - 1)
        self.assertTrue(set(train.video).isdisjoint(valid.video))
        contaminated = pd.concat([dev, frame.loc[frame.participant_id.eq('5')]], ignore_index=True)
        with self.assertRaises(AssertionError):
            study.training_for(contaminated, valid, plan)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        with threadpool_limits(limits=1):
            a = study.selected_predictions(train, valid, plan)
            b = study.selected_predictions(train, hidden, plan)
        self.assertEqual(set(a), {'selected_candidate', 'selected_reference', *study.SECONDARY})
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])


if __name__ == '__main__':
    unittest.main()
