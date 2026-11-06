import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_scr_study as study


class ScrStudyChecks(unittest.TestCase):
    def test_query_blinding_and_missing_group_fallback(self):
        rng = np.random.default_rng(731)
        columns = list(dict.fromkeys(c for group in study.GROUPS.values() for c in group))
        rows = []
        for person in range(5):
            for i in range(18):
                rows.append({**dict(zip(columns, rng.normal(size=len(columns)))), 'participant_id': str(person),
                    'intended_emotion': 'joy' if i % 2 else 'fear', 'video': str(i), 'rating_arousal': rng.uniform(1, 9)})
        frame = pd.DataFrame(rows)
        train = frame.loc[frame.participant_id.ne('4')]
        valid = frame.loc[frame.participant_id.eq('4')].reset_index(drop=True)
        blind = valid.copy()
        blind.loc[10:, 'rating_arousal'] = np.nan
        missing = valid.copy()
        missing[study.data.scr.FEATURES + study.data.duration.fixed.FEATURES] = np.nan
        with threadpool_limits(limits=1):
            a, b, c = study.predict(train, valid), study.predict(train, blind), study.predict(train, missing)
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name], b[setting][name])
        for name, prediction in c['ten_ratings'].items():
            if name.startswith(('baseline_', 'scr_')):
                control = 'offset_0.5' if name.endswith('_half_offset') else 'hierarchical_style'
                np.testing.assert_array_equal(prediction, c['ten_ratings'][control])


if __name__ == '__main__':
    unittest.main()
