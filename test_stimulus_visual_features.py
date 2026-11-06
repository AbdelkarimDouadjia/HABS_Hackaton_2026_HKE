import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import stimulus_visual_features as m


class StimulusVisualChecks(unittest.TestCase):
    def test_canonical_RGB_crop_and_normalization(self):
        image = Image.new('RGB', (500, 200), (255, 0, 0))
        values = m.preprocess(image)
        self.assertEqual(values.shape, (3, 224, 224))
        self.assertEqual(values.dtype, np.float32)
        for channel in range(3):
            expected = (float(channel == 0) - m.MEAN[channel]) / m.STD[channel]
            np.testing.assert_allclose(values[channel], expected, rtol=0, atol=1e-6)
        gray = m.preprocess(Image.new('L', (200, 500), 127))
        self.assertTrue(np.isfinite(gray).all())

    def test_fixed_first_ten_second_schedule(self):
        np.testing.assert_array_equal(m.sample_times(490.33), [1., 3., 5., 7., 9.])
        np.testing.assert_allclose(m.sample_times(2.), [.2, .6, 1., 1.4, 1.8], rtol=0, atol=1e-15)
        for bad in [0., -1., np.nan]:
            with self.assertRaises(ValueError):
                m.sample_times(bad)
        self.assertEqual(m.duration_from_header('Duration: 00:08:10.33, start: 0.000000'), 490.33)
        with self.assertRaises(ValueError):
            m.duration_from_header('Duration: N/A')

    def test_aggregate_rating_columns_rejected_before_row_processing(self):
        base = (m.OUT / 'unit_tmp').resolve()
        base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            self.assertEqual(Path(directory).resolve().parent, base)
            path = Path(directory) / 'metadata.csv'
            row = {'video': 'sample.mp4', 'path': 'videos/neutral/sample.mp4', 'duration_s': '10',
                'width': '320', 'height': '240', 'fps': '25', 'size_bytes': '123', 'sha256': 'a' * 64}
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row));writer.writeheader();writer.writerow(row)
            self.assertEqual(m.metadata(path)[0]['video'], 'sample.mp4')
            with path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row) + ['mean_arousal'])
                writer.writeheader();writer.writerow({**row, 'mean_arousal': 'must not parse'})
            with self.assertRaises(ValueError):
                m.metadata(path)


if __name__ == '__main__':
    unittest.main()
