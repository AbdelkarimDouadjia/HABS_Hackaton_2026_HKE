"""Corrected input-only protocol: same extractor, roundoff-aware pooling check."""
import argparse
import json
from pathlib import Path

import extract_cbramod as extractor

ROOT = extractor.ROOT
PREVIOUS = ROOT / 'cbramod_protocol.json'
SNAPSHOT = ROOT / 'out/cbramod_feasibility/protocol_v1_sources/test_cbramod_regional_features.py'
PROTOCOL = ROOT / 'cbramod_protocol_v2.json'
_original_hashes = extractor.hashes


def hashes():
    return {**_original_hashes(), **{str(path.relative_to(ROOT)): extractor.base.sha(path)
        for path in [Path(__file__).resolve(), PREVIOUS, SNAPSHOT]}}


def main(stage):
    previous = json.loads(PREVIOUS.read_text())
    assert extractor.base.sha(SNAPSHOT) == previous['source_hashes']['test_cbramod_regional_features.py']
    assert not previous['performance_evaluated'] and previous['target_columns_read'] == []
    # Bind the unchanged extraction functions to a new, fully hashed protocol.
    extractor.PROTOCOL = PROTOCOL
    extractor.hashes = hashes
    if stage == 'prepare':
        extractor.prepare()
        current = json.loads(PROTOCOL.read_text())
        assert current['raw_files'] == previous['raw_files']
        assert current['trial_manifest_sha256'] == previous['trial_manifest_sha256']
        assert current['model'] == previous['model'] and current['representations'] == previous['representations']
        record = {'reason': 'Original regional test required exactzero; constant-input std had2.78e-17roundoff. Assertion corrected to absolute1e-12; extractor/model/pooling/targetrules unchanged. No feature extraction or performance scoring occurred under v1.',
            'previous_protocol_sha256': extractor.base.sha(PREVIOUS), 'current_protocol_sha256': extractor.base.sha(PROTOCOL),
            'original_test_snapshot_sha256': extractor.base.sha(SNAPSHOT), 'corrected_test_sha256': extractor.base.sha(ROOT / 'test_cbramod_regional_features.py'),
            'raw_files_trial_manifest_and_model_identical': True, 'outcomes_exposed': False}
        (extractor.OUT / 'protocol_v2_supersession.json').write_text(json.dumps(record, indent=2))
    else:
        extractor.extract()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'extract'], required=True)
    main(parser.parse_args().stage)
