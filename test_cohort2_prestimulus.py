from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
import cohort2_prestimulus_study as study


class HistoricalChecks(unittest.TestCase):
    def test_same_queries_accept_more_training_but_reject_different_targets(self):
        own = [{'participant_id': f'P{i:03}', 'setting': 'ten_ratings', 'model': 'offset_0.5',
            'mae': 1.5, 'train_rows': 100, 'query_rows': 1} for i in range(68)]
        saved = [{'participant_id': r['participant_id'], 'setting': 'ten_ratings', 'model': 'offset_0.5',
            'start_marker': 1, 'target': 4., 'prediction': 3.} for r in own]
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            outputs = []
            for name, module, extra in [('hierarchy', study.hierarchy, 0), ('multiday', study.multiday, 100)]:
                out = Path(directory) / name
                out.mkdir()
                scores = [{**r, 'model': 'old_prior', 'train_rows': r['train_rows'] + extra} for r in own]
                predictions = [{**r, 'model': 'old_prior'} for r in saved]
                (out / 'development_config.json').write_text(json.dumps({'source_hashes': {}}))
                (out / 'verification.json').write_text(json.dumps({'passed': True}))
                pd.DataFrame(scores).to_csv(out / 'development_cv.csv', index=False)
                pd.DataFrame(predictions).to_csv(out / 'development_predictions.csv', index=False)
                stack.enter_context(patch.object(module, 'OUT', out))
                stack.enter_context(patch.object(module, 'hashes', return_value={}))
                outputs.append(out)
            result = study.historical_controls(pd.DataFrame(own), pd.DataFrame(saved))
            self.assertEqual(len(result), 204)
            changed = pd.read_csv(outputs[1] / 'development_predictions.csv')
            changed.loc[0, 'target'] += 1
            changed.to_csv(outputs[1] / 'development_predictions.csv', index=False)
            with self.assertRaises(AssertionError):
                study.historical_controls(pd.DataFrame(own), pd.DataFrame(saved))


if __name__ == '__main__':
    unittest.main()
