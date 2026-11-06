import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_prestimulus_study as study


class PreStimulusChecks(unittest.TestCase):
    def test_hidden_outcomes_and_unknown_context_fallback(self):
        rng = np.random.default_rng(397)
        rows = []
        for person in range(5):
            for i in range(18):
                rows.append({'participant_id': str(person), 'intended_emotion': 'fear' if i % 2 else 'joy',
                    'video': str(i), 'rating_arousal': rng.uniform(1, 9), 'pre_default': 'fear' if i % 2 else 'joy',
                    'pre_expected': 'fear' if i % 2 else 'joy', 'pre_source': 'emotinder', 'pre_theme': ['animals', 'accidents', 'landscapes'][i % 3]})
        frame = pd.DataFrame(rows)
        train = frame.loc[frame.participant_id.ne('4')]
        valid = frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        blind = valid.copy()
        blind.loc[10:, 'rating_arousal'] = np.nan
        for field in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'self_reported_emotion_1', 'flagged_outliers']:
            blind[field] = 'poisoned hidden outcome'
        unknown = valid.copy()
        unknown[list(study.FIELDS.values())] = 'never seen in training'
        with threadpool_limits(limits=1):
            a = study.predict(train, valid)
            b = study.predict(train, blind)
            c = study.predict(train, unknown)
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name], b[setting][name])
        for name, prediction in c['ten_ratings'].items():
            if name.startswith('pre_'):
                control = 'offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style'
                np.testing.assert_array_equal(prediction, c['ten_ratings'][control])
        for name, prediction in c['zero'].items():
            if name.startswith('pre_'):
                np.testing.assert_array_equal(prediction, c['zero']['intended_median'])


if __name__ == '__main__':
    unittest.main()
