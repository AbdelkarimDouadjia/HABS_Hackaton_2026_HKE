import unittest

import numpy as np

from verify_personal_visual_results_v2 import assert_saved_parent_equal


class SavedParentRoundtripChecks(unittest.TestCase):
    def test_subulp_roundtrip_difference_accepted_under_declared_policy(self):
        value = np.array([2.8313060380638277])
        adjacent = np.nextafter(value, np.inf)
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(value, adjacent)
        self.assertGreater(assert_saved_parent_equal(value, adjacent), 0.)

    def test_outside_tolerance_or_invalid_arrays_rejected(self):
        for actual, reference in [(np.array([2.]), np.array([2. + 2e-12])),
                (np.array([2.]), np.array([2., 2.])), (np.array([np.nan]), np.array([np.nan]))]:
            with self.assertRaises(AssertionError):
                assert_saved_parent_equal(actual, reference)


if __name__ == '__main__':
    unittest.main()
