"""Freeze the small affect regression menu before real-fold error evaluation."""
import json
from pathlib import Path
import affect_mean_readout as model
import cohort4_personal_audio_study as parent
from verify_stimulus_affect import hashes as input_hashes, PROTOCOL

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/stimulus_affect/readout'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    proof = json.loads((OUT.parent / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['protocol_sha256'] == parent.sha(PROTOCOL)
    assert json.loads(PROTOCOL.read_text())['source_hashes'] == input_hashes()
    unit = (OUT / 'unit.log').read_text()
    assert 'Ran 1 test' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    sources = ['affect_mean_readout.py', 'test_affect_mean_readout.py',
        'out/cohort4/stimulus_affect/readout/unit.log', 'nominate_affect_readout.py']
    note = {'source_hashes': {name: parent.sha(ROOT / name) for name in sources},
        'means': model.MEANS, 'styles': model.STYLES,
        'parent_predictive_plan_sha256': parent.sha(parent.OUT / 'study_plan.json'),
        'parent_independent_proof_sha256': parent.sha(parent.OUT / 'independent_verification.json'),
        'parent_prediction_proof_sha256': parent.sha(parent.OUT / 'independent_prediction_verification.json'),
        'parent_control_binding_sha256': parent.sha(parent.OUT / 'control_binding.json'),
        'input_protocol_sha256': parent.sha(PROTOCOL), 'features_sha256': proof['features_sha256'],
        'hypothesis': 'Fixed affect text directions may preserve arousal-relevant video variation better than general 512D embeddings.',
        'normalization': '18summary/45phase views; training-trial column center/STD after all ID/video exclusions; STD<=1e-10 replaced by1. No query normalization fitting.',
        'model': 'Exact acoustic_mean_readout weighted-trial Ridge20/100/1000, population-median or semantic residual mean. Duplicate compression retains exact trial weights. Name-only adapter, no new solver.',
        'personal': 'Each full mean gets its own inner participant/every-video OOF residuals, original .1heteroscedastic intended and .1joint priors; population/half/intended/joint styles. Each procedure own10, unchanged queries.',
        'controls': 'All66400verified previous scores plus all new SEM styles; no weaker-baseline substitution.',
        'missing': 'Every trial retained; unavailable or insufficient-input raw model returns SEM; calibrated missing query returns matching SEM style exactly.',
        'limits': 'A stimulus-content prior, not neural decoding. Fixed first10seconds, unknown playback offset. Content/pretraining overlap unverified. Development-selected intervals descriptive. No prompt optimization on HABS targets. No reserved outcomes.'}
    parent.controls()
    assert json.loads((parent.OUT / 'independent_verification.json').read_text())['passed']
    with (OUT / 'prototype_nomination.json').open('x') as stream:
        json.dump(note, stream, indent=2)
    print('Frozen affect readout prototype', parent.sha(OUT / 'prototype_nomination.json'))


if __name__ == '__main__':
    main()
