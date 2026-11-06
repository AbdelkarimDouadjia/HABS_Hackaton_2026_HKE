from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
import cohort3_allocation_confirmation as confirmation


class ConfirmationGuardsTest(unittest.TestCase):
    def test_no_reserved_numeric_read_before_freeze_and_exposure(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(confirmation, 'PLAN', Path(folder) / 'missing.json'), \
                 patch.object(confirmation.pd, 'read_csv') as read:
                with self.assertRaises(ValueError):
                    confirmation.load_ids(['P287'], numeric=True)
                read.assert_not_called()

    def test_training_pool_rejects_test_and_nonallowlisted_ids(self):
        plan = {'training_ids': ['a', 'b'], 'test_ids': ['c']}
        confirmation.validate_training(pd.DataFrame({'participant_id': ['a', 'b']}), plan)
        for ids in [['a', 'c'], ['a', 'd']]:
            with self.assertRaises(ValueError):
                confirmation.validate_training(pd.DataFrame({'participant_id': ids}), plan)


if __name__ == '__main__':
    unittest.main()
