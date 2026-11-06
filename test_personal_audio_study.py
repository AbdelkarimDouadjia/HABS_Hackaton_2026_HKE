import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cohort4_personal_audio_study as m


class PersonalAudioStudyChecks(unittest.TestCase):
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


    def test_independent_geometry_kernels_and_gaussian_evidence(self):
        import numpy as np
        from verify_personal_audio_results import geometry_oracle, kernel_oracle, independent_log_evidence
        from test_panns_cosine_readout import fixture
        train, valid, arrays = fixture()
        for view in ['embedding', 'tags']:
            geo = geometry_oracle(train, valid, arrays, view, m.model)
            for kind in ['linear', 'rbf']:
                actual = m.model.signal.kernel(geo['valid'], geo['available'], kind, geo['width'])
                expected = kernel_oracle(geo['valid'], geo['available'], kind, geo['width'])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        result = independent_log_evidence(np.array([[.4]]), np.array([2.]), np.ones(1), np.array([.6]), np.ones(1))
        self.assertAlmostEqual(result, -.5 * (np.log(2 * np.pi) + 4), places=12)
        result = independent_log_evidence(np.array([[.4]]), np.array([2.]), np.ones(1), np.array([.6, 1.6]), np.array([.3, .7]))
        expected = np.logaddexp(np.log(.3) - .5 * (np.log(2 * np.pi) + 4), np.log(.7) - .5 * (np.log(4 * np.pi) + 2))
        self.assertAlmostEqual(result, expected, places=12)


if __name__ == '__main__':
    unittest.main()
