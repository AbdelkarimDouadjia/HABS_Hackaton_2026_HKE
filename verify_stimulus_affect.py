"""Freeze and independently verify target-free text/image affect projections."""
import argparse
import gzip
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import stimulus_affect_features as f

ROOT, OUT, DEST = f.ROOT, f.OUT, f.DEST
PROTOCOL = ROOT / 'stimulus_affect_protocol.json'


def ascii_tokens(prompts):
    # Only the frozen letters/space/period prompts are supported; Unicode cleaning is irrelevant here.
    if not all(re.fullmatch(r'[A-Za-z .]+', prompt) for prompt in prompts):
        raise ValueError('Independent token oracle supports the fixed ASCII descriptions only')
    # Match the official reversible byte vocabulary, independently of the Rust tokenizer JSON.
    raw = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes = raw + [value for value in range(256) if value not in raw]
    characters = [chr(value) for value in raw] + [chr(256+i) for i in range(256-len(raw))]
    vocab = characters + [word + '</w>' for word in characters]
    merges = [tuple(line.split()) for line in gzip.decompress((OUT / 'clip/bpe_simple_vocab_16e6.txt.gz').read_bytes()).decode().splitlines()[1:48895]]
    vocab += [''.join(pair) for pair in merges] + ['<|startoftext|>', '<|endoftext|>']
    encoder = dict(zip(vocab, range(len(vocab))))
    assert len(codes) == 256 and len(encoder) == 49408
    assert encoder == json.loads((OUT / 'tokenizer.json').read_text(encoding='utf-8'))['model']['vocab']
    ranks = {pair: i for i, pair in enumerate(merges)}
    result = np.zeros((len(prompts), 77), dtype=np.int64)
    for row, prompt in enumerate(prompts):
        ids = [49406]
        for token in re.findall(r'[a-z]+|\.', prompt.lower()):
            parts = list(token[:-1]) + [token[-1] + '</w>']
            while len(parts) > 1:
                choices = [(ranks.get((a, b), len(ranks)), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
                rank, position = min(choices)
                if rank == len(ranks):
                    break
                parts[position:position+2] = [parts[position] + parts[position+1]]
            ids.extend(encoder[part] for part in parts)
        ids.append(49407)
        assert len(ids) <= 77
        result[row, :len(ids)] = ids
    return result


def hashes():
    names = ['prepare_stimulus_affect.py', 'tokenize_stimulus_affect.py', 'stimulus_affect_features.py',
        'verify_stimulus_affect.py', 'test_stimulus_affect.py', 'stimulus_visual_protocol.json',
        'out/cohort4/stimulus_visual/features.npz', 'out/cohort4/stimulus_visual/feature_verification.json',
        'out/stimulus_affect_feasibility/source_manifest.json', 'out/stimulus_affect_feasibility/tokens.npz',
        'out/stimulus_affect_feasibility/unit.log', 'out/stimulus_affect_feasibility/environment.json']
    names += [str(path.relative_to(ROOT)) for path in OUT.rglob('*') if path.is_file() and path.suffix in ['.gz']]
    names += ['out/stimulus_affect_feasibility/clip/simple_tokenizer.py', 'out/stimulus_affect_feasibility/LICENSE',
        'out/stimulus_affect_feasibility/tokenizer.json', 'out/stimulus_clip_feasibility/vendor/clip/model.py',
        'out/stimulus_clip_feasibility/weights/ViT-B-32.pt']
    parent = json.loads((ROOT / 'stimulus_visual_protocol.json').read_text())['source_hashes']
    assert parent == {name: f.sha(ROOT / name) for name in parent}
    return {**parent, **{name: f.sha(ROOT / name) for name in names}}


def freeze():
    note = json.loads((OUT / 'source_manifest.json').read_text())
    unit = (OUT / 'unit.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    with np.load(OUT / 'tokens.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['tokens'], ascii_tokens(note['prompts']))
    config = {'source_hashes': hashes(), 'source_visual_features_sha256': f.VISUAL_SHA,
        'pairs': note['pairs'], 'templates': note['templates'], 'prompts': note['prompts'],
        'hypothesis': note['hypothesis'], 'features': note['features'],
        'inputs': 'Existing244verified5x512imagevectors and54fixedpublictextdescriptions. No participant tables or aggregate video index.',
        'normalization': 'Each text vector L2, average three templates per polarity, L2 each ensemble, high-minus-low. Existing unit image vectors. Mean/std population across5frames; phase order fixed.',
        'verification': 'Allsource/weight/visual/tokenSHA; independentASCII-BPE againstall49408Rustvocabularyentries+all54tokens; strictallmodeltensors; repeatedofficialtextinference; independentlyrecomputedallfeatures.',
        'participant_outcome_columns_read': [], 'predictive_performance_computed': False,
        'limits': note['limits']}
    with PROTOCOL.open('x') as stream:
        json.dump(config, stream, indent=2)
    print('Frozen target-free affect input plan', f.sha(PROTOCOL))


def verify():
    import torch
    torch.set_num_threads(2)
    config = json.loads(PROTOCOL.read_text())
    assert config['source_hashes'] == hashes()
    extracted = json.loads((DEST / 'extraction.json').read_text())
    assert extracted['passed'] and f.sha(DEST / 'features.npz') == extracted['features_sha256']
    with np.load(OUT / 'tokens.npz', allow_pickle=False) as saved:
        tokens = saved['tokens'].copy()
        np.testing.assert_array_equal(tokens, ascii_tokens(config['prompts']))
    model, info = f.load_text_model()
    with np.load(DEST / 'features.npz', allow_pickle=False) as saved:
        data = {key: saved[key].copy() for key in saved.files}
    with torch.inference_mode():
        text = np.concatenate([model.encode_text(torch.from_numpy(tokens[i:i+6])).numpy() for i in range(0, 54, 6)])
    np.testing.assert_array_equal(text, data['text_embeddings'])
    unit = text.astype(float) / np.sqrt((text.astype(float) ** 2).sum(axis=1))[:, None]
    axes = []
    for i in range(9):
        high, low = unit[i*6:i*6+3].mean(axis=0), unit[i*6+3:i*6+6].mean(axis=0)
        axes.append(high / np.sqrt(high @ high) - low / np.sqrt(low @ low))
    axes = np.asarray(axes)
    np.testing.assert_allclose(axes, data['axes'], rtol=0, atol=2e-15)
    assert f.sha(f.INPUT / 'features.npz') == f.VISUAL_SHA
    with np.load(f.INPUT / 'features.npz', allow_pickle=False) as saved:
        names, frames, times = saved['video'], saved['frame_embeddings'].astype(float), saved['frame_times_s']
    np.testing.assert_array_equal(names, data['video'])
    np.testing.assert_array_equal(times, data['frame_times_s'])
    phase = np.asarray([[[float(vector @ axis) for axis in axes] for vector in clip] for clip in frames])
    means = phase.sum(axis=1) / 5
    std = np.sqrt(((phase - means[:, None, :]) ** 2).sum(axis=1) / 5)
    np.testing.assert_allclose(np.c_[means, std], data['mean'], rtol=0, atol=2e-15)
    np.testing.assert_allclose(phase.reshape(244, 45), data['sequence'], rtol=0, atol=2e-15)
    assert data['available'].dtype == bool and data['available'].all()
    assert np.isfinite(data['mean']).all() and np.isfinite(data['sequence']).all()
    assert config['source_hashes'] == hashes()
    report = {'passed': True, 'protocol_sha256': f.sha(PROTOCOL), 'features_sha256': f.sha(DEST / 'features.npz'),
        'all244rows_and_5phase18summary45sequence_features_independently_verified': True,
        'all49408vocabulary_entries_and54prompt_tokens_independently_verified': True,
        'all54official_text_vectors_exactly_replayed': True, 'strict_model': info,
        'sources_weights_and_environments_unchanged': True, 'participant_outcome_columns_read': [],
        'predictive_performance_computed': False}
    with (DEST / 'feature_verification.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['freeze', 'verify'], required=True)
    {'freeze': freeze, 'verify': verify}[parser.parse_args().stage]()
