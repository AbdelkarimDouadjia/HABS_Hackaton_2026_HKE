from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
import cohort4_duration_study as duration
import cohort4_signal_study as fixed
import cohort4_scr_study as scr
from report_cohort4_eegnet import matched_controls


class MatchedControlChecks(unittest.TestCase):
    def test_calibrated_anchor_and_reject_mismatched_targets(self):
        scores, saved, old_scores, old_predictions = [], [], [], []
        for pid in ['A', 'B']:
            for setting, anchor, markers in [('zero', 'intended_median', [1, 2]), ('ten_ratings', 'offset_0.5', [2])]:
                common = {'participant_id': pid, 'setting': setting, 'train_rows': 6, 'query_rows': len(markers)}
                scores.append({**common, 'model': anchor, 'mae': 1.1})
                old_scores.append({**common, 'model': 'sensor', 'mae': 1.0})
                for marker in markers:
                    trial = {'participant_id': pid, 'setting': setting, 'start_marker': marker, 'target': 4., 'prediction': 3.}
                    saved.append({**trial, 'model': anchor})
                    old_predictions.append({**trial, 'model': 'sensor'})
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            outputs = []
            for name, module in [('fixed', fixed), ('duration', duration), ('scr', scr)]:
                out = Path(directory) / name
                out.mkdir()
                (out / 'development_config.json').write_text(json.dumps({'source_hashes': {}}))
                (out / 'verification.json').write_text(json.dumps({'passed': True}))
                pd.DataFrame(old_scores).to_csv(out / 'development_cv.csv', index=False)
                pd.DataFrame(old_predictions).to_csv(out / 'development_predictions.csv', index=False)
                stack.enter_context(patch.object(module, 'OUT', out))
                stack.enter_context(patch.object(module, 'hashes', return_value={}))
                outputs.append(out)
            result = matched_controls(pd.DataFrame(scores), pd.DataFrame(saved))
            self.assertEqual(len(result), 12)
            self.assertEqual(set(result.model), {'intended_median', 'offset_0.5', 'fixed10__sensor', 'duration__sensor'})
            self.assertEqual(len(matched_controls(pd.DataFrame(scores), pd.DataFrame(saved), extra_sources=[('previous_scr', scr)])), 16)
            corrupted = pd.DataFrame(old_predictions)
            corrupted.loc[corrupted.setting.eq('ten_ratings'), 'target'] += 1
            corrupted.to_csv(outputs[0] / 'development_predictions.csv', index=False)
            with self.assertRaises(AssertionError):
                matched_controls(pd.DataFrame(scores), pd.DataFrame(saved))


if __name__ == '__main__':
    unittest.main()
