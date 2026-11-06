import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import semantic_interaction_study as study


def fixture(people=8, trials=48, interaction=True):
    rows = []
    for person in range(people):
        for i in range(trials):
            a, b = (i % 4) // 2, i % 2
            y = 5 + (2 if (a == b if interaction else b == 1) else -2)
            rows.append({'participant_id': str(person), 'video': f'{person}-{i}', 'rating_arousal': float(y),
                'intended_emotion': 'joy', 'pre_default': 'joy' if a else 'fear',
                'pre_expected': 'joy' if b else 'fear', 'pre_source': 'emotinder',
                'pre_theme': 'animals' if a else 'accidents'})
    frame = pd.DataFrame(rows)
    return frame.loc[frame.participant_id.ne(str(people - 1))], frame.loc[frame.participant_id.eq(str(people - 1))].reset_index(drop=True)


class SemanticInteractionChecks(unittest.TestCase):
    def test_recovers_interaction_and_native_categorical_signal(self):
        train, valid = fixture()
        target = valid.rating_arousal.to_numpy() - 5
        with threadpool_limits(limits=1):
            main, _ = study.source.adjustments(train, valid)
            paired, _ = study.adjustments(train, valid)
        self.assertGreater(np.mean(abs(main['pre_combined_response'] - target)), 1.9)
        self.assertLess(np.mean(abs(paired['pair_response'] - target)), .5)
        train, valid = fixture(interaction=False)
        with threadpool_limits(limits=1):
            pred, _ = study.adjustments(train, valid)
        self.assertLess(np.mean(abs(pred['tree_response'] - (valid.rating_arousal.to_numpy() - 5))), .5)

    def test_query_blinding_and_fallback_for_unknown_or_missing_context(self):
        train, valid = fixture(people=6, trials=18)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'poisoned hidden report'
        unknown = valid.copy()
        unknown[study.FIELDS] = 'never observed during training'
        with threadpool_limits(limits=1):
            original = study.predict(train, valid)
            blinded = study.predict(train, hidden)
            fallback = study.predict(train, unknown)
        for setting in original:
            for name in original[setting]:
                np.testing.assert_array_equal(original[setting][name], blinded[setting][name])
        for setting in fallback:
            for name, prediction in fallback[setting].items():
                if name.startswith(('pair_', 'tree_')):
                    control = 'intended_median' if setting == 'zero' else ('offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style')
                    np.testing.assert_array_equal(prediction, fallback[setting][control])
        missing = valid.copy()
        missing[study.FIELDS] = np.nan
        with threadpool_limits(limits=1):
            deltas, available = study.adjustments(train, missing)
        for name in deltas:
            self.assertFalse(available[name].any())
            np.testing.assert_array_equal(deltas[name], np.zeros(len(valid)))


if __name__ == '__main__':
    unittest.main()
