import unittest

import numpy as np
import pandas as pd

from verify_personal_signal_results_v3 import selected_minima


class VerificationTieChecks(unittest.TestCase):
    def test_exact_ties_allowed_but_worse_or_wrong_family_rejected(self):
        means = pd.Series({'EEG_A': 1., 'EEG_B': 1., 'EEG_worse': 1.000001, 'control': .9})
        candidate = np.array([True, True, True, False])
        actual = selected_minima(means, candidate, {'model': 'EEG_B', 'baseline': 'control'})
        self.assertEqual(actual, ('EEG_B', 'control'))
        with self.assertRaises(AssertionError):
            selected_minima(means, candidate, {'model': 'EEG_worse', 'baseline': 'control'})
        with self.assertRaises(AssertionError):
            selected_minima(means, candidate, {'model': 'control', 'baseline': 'EEG_A'})


if __name__ == '__main__':
    unittest.main()
