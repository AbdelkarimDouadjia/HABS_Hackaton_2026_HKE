"""Run the installed Rust tokenizer in its existing isolated environment."""
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_affect_feasibility'


def main():
    manifest = json.loads((OUT / 'source_manifest.json').read_text())
    tokenizer = Tokenizer.from_file(str(OUT / 'tokenizer.json'))
    encoded = tokenizer.encode_batch(manifest['prompts'])
    tokens = np.zeros((len(encoded), 77), dtype=np.int64)
    for i, entry in enumerate(encoded):
        assert 2 <= len(entry.ids) <= 77 and entry.ids[0] == 49406 and entry.ids[-1] == 49407
        tokens[i, :len(entry.ids)] = entry.ids
    with (OUT / 'tokens.npz').open('xb') as stream:
        np.savez_compressed(stream, tokens=tokens, prompts=np.asarray(manifest['prompts']))
    print('Tokenized', len(encoded), 'fixed descriptions; no participant data read')


if __name__ == '__main__':
    main()
