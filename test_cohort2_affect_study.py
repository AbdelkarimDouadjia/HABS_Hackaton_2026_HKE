import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cohort2_affect_mean_study as m


class C2AffectControlChecks(unittest.TestCase):
    def reject(self,verified,ledger_matches):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2affect_control_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            old=directory/'old';new=directory/'new';old.mkdir();new.mkdir()
            signature={'synthetic_source':'fixed'}
            (old/'development_config.json').write_text(json.dumps({'source_hashes':signature}))
            (old/'verification.json').write_text('{"passed":true}')
            (old/'independent_verification.json').write_text(json.dumps({'passed':verified}))
            actual={'synthetic_artifact':'fixed'}
            (new/'parent_control_verification.json').write_text(json.dumps({'passed':True,'no_parent_artifacts_written':True,
                'new_method_performance_computed':False,'immutable_parent_artifacts_sha256':actual if ledger_matches else {}}))
            with patch.object(m.parent,'OUT',old),patch.object(m,'OUT',new),patch.object(m.parent,'hashes',return_value=signature), \
                    patch.object(m,'parent_artifacts',return_value=actual),patch.object(m.pd,'read_csv') as reader:
                with self.assertRaises(AssertionError):m.controls()
                reader.assert_not_called()

    def test_failed_parent_proof_rejects_before_score_read(self):self.reject(False,True)
    def test_changed_parent_artifact_rejects_before_score_read(self):self.reject(True,False)

    def test_changed_new_scores_cannot_reuse_prediction_proof(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2affect_own_',dir=base) as folder:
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


if __name__=='__main__':unittest.main()
