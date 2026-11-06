import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import resting_reference_readouts as model


class RestingReadoutsTest(unittest.TestCase):
    def test_reference_shift_difference_and_availability(self):
        rng = np.random.default_rng(19)
        frame = pd.DataFrame(rng.normal(size=(24, len(model.features.LEVELS))), columns=model.features.LEVELS)
        frame['participant_id'] = np.repeat(['a', 'b'], 12)
        for name in model.REST:
            frame[name] = rng.normal(size=len(frame))
        for name in model.QUALITY:
            frame[name] = 1.
        a = model.matrices(frame)
        shifted = frame.copy()
        shift = np.where(frame.participant_id.eq('a'), 3., -4.)
        for task, rest in zip(model.features.LEVELS, model.REST):
            shifted[task] += shift
            shifted[rest] += shift
        b = model.matrices(shifted)
        np.testing.assert_allclose(a['difference'], b['difference'], atol=1e-12)
        np.testing.assert_allclose(a['within'], b['within'], atol=1e-12)
        np.testing.assert_array_equal(a['quality'], b['quality'])

    def test_raw_outcome_blind_and_no_rest_fallback(self):
        rng = np.random.default_rng(23)
        frame = pd.DataFrame(rng.normal(size=(36, len(model.features.LEVELS))), columns=model.features.LEVELS)
        for name in model.REST:
            frame[name] = rng.normal(size=len(frame))
        for name in model.QUALITY:
            frame[name] = 1.
        frame['participant_id'] = np.repeat(['a', 'b', 'c'], 12)
        frame['video'] = [f't{i}' for i in range(len(frame))]
        frame['rating_arousal'] = np.tile([2., 4., 6.], 12)
        valid = frame.iloc[:12].copy()
        valid.participant_id = 'new'
        valid.video = [f'q{i}' for i in range(12)]
        valid.loc[valid.index[-1], model.REST] = np.nan
        target = rng.normal(size=len(frame))
        with patch.object(model.shared.nuisance, 'crossfit_residuals', return_value=(target, [])):
            effects, fallback, available, _ = model.raw_predictions(frame, valid)
            hidden = valid.copy()
            hidden.rating_arousal = np.nan
            hidden['rating_valence'] = 9.
            other, _, _, _ = model.raw_predictions(frame, hidden)
        for name in effects:
            np.testing.assert_array_equal(effects[name], other[name])
            if model.is_candidate(name):
                self.assertFalse(available[name][-1])
                self.assertEqual(effects[name][-1], effects[fallback[name]][-1])
        hierarchy = model.shared.context.context.distribution.previous.hierarchy
        with patch.object(model.shared.nuisance, 'prestimulus_prediction', return_value=np.full(12, 5.)), \
             patch.object(hierarchy, 'fit_prior', return_value={}), \
             patch.object(hierarchy, 'conditional_adjustment', return_value=np.zeros(2)):
            predictions = model.calibrate(frame, valid, effects, fallback, available)
        for name in effects:
            if model.is_candidate(name):
                for blend in [.25, 1.]:
                    for method in ['half_offset', 'hierarchical']:
                        suffix = f'_b{blend:g}_{method}'
                        self.assertEqual(predictions[name + suffix][-1], predictions[fallback[name] + suffix][-1])


if __name__ == '__main__':
    unittest.main()
