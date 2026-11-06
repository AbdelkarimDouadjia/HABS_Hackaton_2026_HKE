import unittest
import numpy as np
from stimulus_affect_features import directions, project
from verify_stimulus_affect import ascii_tokens, OUT
import json


class AffectInputChecks(unittest.TestCase):
    def test_axes_ignore_template_vector_scale_and_reverse_polarity(self):
        rng = np.random.default_rng(72)
        text = rng.normal(size=(54, 512))
        original = directions(text)
        np.testing.assert_allclose(original, directions(text * rng.uniform(.1, 10, size=(54, 1))), atol=1e-14)
        reversed_text = text.reshape(9, 2, 3, 512)[:, ::-1].reshape(54, 512)
        np.testing.assert_array_equal(directions(reversed_text), -original)
        with self.assertRaises(ValueError):
            directions(np.zeros((54, 512)))

    def test_temporal_order_and_population_std_not_discarded(self):
        frames = np.zeros((2, 5, 512))
        frames[0, :, 0] = 1
        frames[1, :, 0] = [1, -1, 1, -1, 1]
        axes = np.zeros((9, 512)); axes[:, 0] = 1
        mean, sequence = project(frames, axes)
        np.testing.assert_array_equal(mean[0, :9], 1)
        np.testing.assert_array_equal(mean[0, 9:], 0)
        np.testing.assert_allclose(mean[1, :9], .2)
        np.testing.assert_allclose(mean[1, 9:], np.sqrt(.96))
        np.testing.assert_array_equal(sequence[1].reshape(5, 9)[:, 0], frames[1, :, 0])
        with self.assertRaises(ValueError):
            project(frames * np.nan, axes)

    def test_all_fixed_rust_tokens_against_independent_ascii_bpe(self):
        manifest = json.loads((OUT / 'source_manifest.json').read_text())
        with np.load(OUT / 'tokens.npz', allow_pickle=False) as saved:
            np.testing.assert_array_equal(ascii_tokens(manifest['prompts']), saved['tokens'])
        with self.assertRaises(ValueError):
            ascii_tokens(['Une scène effrayante.'])


if __name__ == '__main__':
    unittest.main()
