import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cohort4_panns_mean_study as m


class FinalControlGuardChecks(unittest.TestCase):
    def check_rejection(self, independent_passed, prospective_sha):
        workspace = (m.ROOT / 'out').resolve()
        with tempfile.TemporaryDirectory(prefix='panns_control_test_', dir=workspace) as directory:
            base = Path(directory).resolve()
            assert base.parent == workspace
            a, b, own = [base / key for key in ['linear', 'nonlinear', 'candidate']]
            for folder in [a, b, own]:
                folder.mkdir()
            signature = {'test_only_source': 'fixed'}
            for folder in [a, b]:
                (folder / 'development_config.json').write_text(json.dumps({'source_hashes': signature}))
                (folder / 'verification.json').write_text('{"passed":true}')
                (folder / 'independent_verification.json').write_text(json.dumps({'passed': independent_passed if folder == b else True}))
            (b / 'study_plan.json').write_text('{"fixed_control":"synthetic"}')
            (own / 'study_plan.json').write_text(json.dumps({'future_control_binding': {'predictive_plan_sha256': prospective_sha}}))
            with patch.object(m.linear, 'OUT', a), patch.object(m.nonlinear, 'OUT', b), patch.object(m, 'OUT', own), \
                    patch.object(m.linear, 'hashes', return_value=signature), patch.object(m.nonlinear, 'hashes', return_value=signature), \
                    patch.object(m.pd, 'read_csv') as read:
                with self.assertRaises(AssertionError):
                    m.controls()
                read.assert_not_called()
                self.assertFalse((own / 'development_selection.json').exists())

    def test_failed_independent_control_cannot_enter_comparison(self):
        self.check_rejection(False, 'unreached_plan_check')

    def test_wrong_prospective_control_cannot_enter_comparison(self):
        self.check_rejection(True, 'not_the_nominated_control_plan')

    def test_modified_candidate_scores_cannot_reuse_prior_verification(self):
        workspace = (m.ROOT / 'out').resolve()
        with tempfile.TemporaryDirectory(prefix='panns_result_test_', dir=workspace) as directory:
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
