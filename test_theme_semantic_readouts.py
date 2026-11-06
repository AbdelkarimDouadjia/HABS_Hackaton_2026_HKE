import unittest
import numpy as np
import pandas as pd
import theme_semantic_readouts as model


class ThemeReadoutsTest(unittest.TestCase):
    def test_raw_query_blinding_random_identity_and_missing(self):
        train = pd.DataFrame({'participant_id': np.repeat(['p1', 'p2', 'p3'], 12),
            'video': [f't{i}' for i in range(36)], 'rating_arousal': np.tile([2., 7., 5.], 12),
            'intended_emotion': ['calm'] * 36, 'pre_default': ['calm'] * 36,
            'pre_expected': ['calm'] * 36, 'pre_source': ['default'] * 36,
            'pre_theme': np.tile(['animals', 'accidents', 'art'], 12)})
        valid = train.iloc[:12].copy()
        valid.participant_id = 'new'
        valid.video = [f'q{i}' for i in range(12)]
        valid.loc[valid.index[-1], 'pre_theme'] = None
        rng = np.random.default_rng(12)
        lookup = {theme: rng.normal(size=384) for theme in ['animals', 'accidents', 'art']}
        before = model.raw_predictions(train, valid, lookup)
        changed = valid.copy()
        changed.rating_arousal = np.nan
        changed['rating_valence'] = np.arange(12)
        changed['final_emotion_label'] = 'unavailable'
        after = model.raw_predictions(train, changed, lookup)
        self.assertEqual(len(before), 10)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        values = model.theme_values(valid, lookup, random=True)
        np.testing.assert_array_equal(values[-1], np.zeros(384))
        np.testing.assert_array_equal(values[0], values[3])
        np.testing.assert_allclose(np.linalg.norm(values[:-1], axis=1), 1)


if __name__ == '__main__':
    unittest.main()
