import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_loss_study as study


class PhysiologicalLossChecks(unittest.TestCase):
    def test_query_blinding_gradient_counts_and_missing_physiology_fallback(self):
        rng = np.random.default_rng(719)
        columns = list(dict.fromkeys(c for group in study.fixed.GROUPS.values() for c in group))
        rows = []
        for pid in range(6):
            for i in range(18):
                rows.append({**dict(zip(columns, rng.normal(size=len(columns)))),
                    'participant_id': str(pid), 'video': f'{pid}-{i}', 'intended_emotion': 'joy' if i % 2 else 'fear',
                    'rating_arousal': rng.uniform(1, 9), 'pre_default': 'joy' if i % 2 else 'fear',
                    'pre_expected': 'joy' if i % 2 else 'fear', 'pre_source': 'emotinder', 'pre_theme': ['animals', 'accidents'][i % 2]})
        frame = pd.DataFrame(rows)
        train = frame.loc[frame.participant_id.ne('5')]
        valid = frame.loc[frame.participant_id.eq('5')].reset_index(drop=True)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        missing = valid.copy()
        signal = list(dict.fromkeys(c for group, cols in study.fixed.GROUPS.items() if group != 'metadata' for c in cols if c not in study.fixed.QUALITY))
        missing[signal] = np.nan
        with threadpool_limits(limits=1):
            a, stats = study.predict(train, valid)
            b, alternate_stats = study.predict(train, hidden)
            c, _ = study.predict(train, missing)
        self.assertEqual(len(stats), 5)
        self.assertEqual(stats, alternate_stats)
        self.assertTrue(all(row['gradient_rows'] > 0 and row['tie_count'] > 0 for row in stats))
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name], b[setting][name])
        for name, prediction in c['ten_ratings'].items():
            if name.startswith('tie_') and not name.startswith('tie_metadata_'):
                control = 'offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style'
                np.testing.assert_array_equal(prediction, c['ten_ratings'][control])


if __name__ == '__main__':
    unittest.main()
