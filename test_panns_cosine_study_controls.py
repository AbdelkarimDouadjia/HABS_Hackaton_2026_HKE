import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cohort4_panns_cosine_study as m


class BoundedStudyControlChecks(unittest.TestCase):
    def rejection(self, independent_passed, binding_matches):
        workspace = (m.ROOT / 'out').resolve()
        with tempfile.TemporaryDirectory(prefix='cosine_parent_test_', dir=workspace) as directory:
            base = Path(directory).resolve()
            assert base.parent == workspace
            signature = {'synthetic_source': 'fixed'}
            (base / 'development_config.json').write_text(json.dumps({'source_hashes': signature}))
            (base / 'independent_verification.json').write_text(json.dumps({'passed': independent_passed}))
            actual = {'synthetic_control': 'fixed'}
            stored = actual if binding_matches else {'synthetic_control': 'different'}
            (base / 'control_binding.json').write_text(json.dumps({'passed': True, 'control_artifact_sha256': stored}))
            with patch.object(m.parent, 'OUT', base), patch.object(m.parent, 'hashes', return_value=signature), \
                    patch.object(m.parent, 'prediction_proof', return_value={'passed': True}), \
                    patch.object(m.parent, 'control_ledger', return_value=actual), patch.object(m.parent, 'controls') as earlier:
                with self.assertRaises(AssertionError):
                    m.controls()
                earlier.assert_not_called()

    def test_unverified_parent_cannot_enter_control_comparison(self):
        self.rejection(False, True)

    def test_changed_parent_control_artifacts_cannot_enter_comparison(self):
        self.rejection(True, False)

    def test_changed_new_scores_cannot_reuse_own_prediction_proof(self):
        workspace = (m.ROOT / 'out').resolve()
        with tempfile.TemporaryDirectory(prefix='cosine_result_test_', dir=workspace) as directory:
            base = Path(directory).resolve()
            assert base.parent == workspace
            with patch.object(m, 'OUT', base):
                for name in ['study_plan.json', 'development_config.json', 'development_predictions.csv',
                        'development_cv.csv', 'development_diagnostics.json', 'verification.json']:
                    (base / name).write_text('synthetic test artifact')
                report = {'passed': True, 'immutable_prediction_artifacts_sha256': m.prediction_ledger()}
                (base / 'independent_prediction_verification.json').write_text(json.dumps(report))
                self.assertTrue(m.prediction_proof()['passed'])
                (base / 'development_cv.csv').write_text('changed after verification')
                with self.assertRaises(AssertionError):
                    m.prediction_proof()


if __name__ == '__main__':
    unittest.main()
