import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
import cohort2_context_affect_study as m


class ContextStudyChecks(unittest.TestCase):
    def test_failed_parent_proof_rejects_before_score_read(self):
        with patch.object(m,'nomination',return_value={'parent_artifacts_sha256':{}}), \
                patch.object(m.contract,'parent_proof',side_effect=AssertionError('unverified parent')), \
                patch.object(m.pd,'read_csv') as reader:
            with self.assertRaises(AssertionError):m.controls()
            reader.assert_not_called()

    def test_changed_parent_ledger_rejects_before_score_read(self):
        with patch.object(m,'nomination',return_value={'parent_artifacts_sha256':{'score':'before'}}), \
                patch.object(m.contract,'parent_proof',return_value={'score':'after'}),patch.object(m.pd,'read_csv') as reader:
            with self.assertRaises(AssertionError):m.controls()
            reader.assert_not_called()

    def test_changed_new_scores_cannot_reuse_prediction_proof(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='context_own_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            with patch.object(m,'OUT',directory):
                for name in ['study_plan.json','development_config.json','development_predictions.csv',
                        'development_cv.csv','development_diagnostics.json','verification.json']:
                    (directory/name).write_text('synthetic artifact')
                (directory/'independent_prediction_verification.json').write_text(json.dumps({'passed':True,
                    'immutable_prediction_artifacts_sha256':m.prediction_ledger()}))
                self.assertTrue(m.prediction_proof()['passed'])
                (directory/'development_cv.csv').write_text('changed after audit')
                with self.assertRaises(AssertionError):m.prediction_proof()

    def test_independent_all_mean_geometry_weighting_and_fallback_oracle(self):
        from test_acoustic_mean_readout import data
        import verify_context_affect_results as check
        with threadpool_limits(limits=1):
            train,valid,arrays=data();valid=valid.copy();valid.loc[11,'pre_default']='unseen-pre-task'
            actual,available,fallback,geometry=m.model.mean_details(train,valid.drop(columns='rating_arousal'),arrays)
            expected,a,b,g=check.means_oracle(train,valid.drop(columns='rating_arousal'),arrays,m.model)
            check.check_geometry(geometry,g)
            for name in m.model.MEANS:
                np.testing.assert_allclose(actual[name],expected[name],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(available[name],a[name])
                np.testing.assert_array_equal(fallback[name],b[name])

    def test_required_reporting_metadata_present_and_bound(self):
        value=m.required_parent_control()
        self.assertEqual(value['control_scores'],40256)
        self.assertEqual(value['predictive_plan_sha256'],m.sha(m.parent.OUT/'study_plan.json'))
        self.assertEqual(value['version2_completion_sha256'],m.sha(m.parent.OUT/'independent_verification_v2.json'))


if __name__=='__main__':unittest.main()
