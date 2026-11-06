import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import panns_audio_input as m


class PannsCacheChecks(unittest.TestCase):
    def test_valid_silence_missing_and_corrupt_resume(self):
        workspace = (m.ROOT / 'out').resolve()
        with tempfile.TemporaryDirectory(prefix='panns_cache_test_', dir=workspace) as directory:
            base = Path(directory).resolve()
            assert base.parent == workspace
            (base / 'clips').mkdir()
            protocol = base / 'input_protocol.json'; protocol.write_text('{}')
            with patch.object(m, 'OUT', base), patch.object(m, 'PROTOCOL', protocol):
                for i, available in enumerate([True, False]):
                    # A valid silent stream still has finite encoder outputs, including learned biases.
                    row = {'video': f'v{i}', 'available': available, 'waveform_cache_sha256': str(i)}
                    values = {key: np.full(size, .2 if available else np.nan, dtype=np.float32) for key, size in m.DIMS.items()}
                    path = m.cache_path(i)
                    np.savez_compressed(path, video=np.array(row['video']), available=np.array(available), **values)
                    stamp = {'protocol_sha256': m.feature.sha(protocol),
                        'input_waveform_cache_sha256': str(i), 'cache_sha256': m.feature.sha(path)}
                    path.with_suffix('.json').write_text(json.dumps(stamp))
                    result = m.checked_cache(i, row)
                    for key in values:
                        np.testing.assert_array_equal(result[key], values[key])
                # Reject changed bytes before accepting an otherwise well-shaped resume cache.
                with m.cache_path(1).open('ab') as file:
                    file.write(b'corrupt')
                with self.assertRaises(AssertionError):
                    m.checked_cache(1, row)


if __name__ == '__main__':
    unittest.main()
