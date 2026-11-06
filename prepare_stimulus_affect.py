"""Acquire public text-tokenizer assets without modifying existing environments."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_affect_feasibility'
REVISION = 'd05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
PAIRS = [('exciting', 'calm'), ('intense', 'peaceful'), ('alarming', 'reassuring'),
    ('shocking', 'ordinary'), ('energetic', 'still'), ('stimulating', 'boring'),
    ('overwhelming', 'neutral'), ('frightening', 'safe'), ('unpleasant', 'pleasant')]
TEMPLATES = ['This image is {}.', 'This scene feels {}.', 'A {} scene.']


def fetch(url):
    with urllib.request.urlopen(url, timeout=90) as response:
        return response.read()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'source_manifest.json').exists():
        raise FileExistsError('Assets and fixed descriptions must not be overwritten')
    revision = json.loads(fetch('https://huggingface.co/api/models/openai/clip-vit-base-patch32'))['sha']
    sources = {name: f'https://raw.githubusercontent.com/openai/CLIP/{REVISION}/{name}' for name in
        ['clip/simple_tokenizer.py', 'clip/bpe_simple_vocab_16e6.txt.gz', 'LICENSE']}
    sources['tokenizer.json'] = f'https://huggingface.co/openai/clip-vit-base-patch32/resolve/{revision}/tokenizer.json'
    manifest = {'clip_revision': REVISION, 'hf_tokenizer_revision': revision, 'files': {}}
    for name, url in sources.items():
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        value = fetch(url)
        with path.open('xb') as stream:
            stream.write(value)
        manifest['files'][name] = {'url': url, 'bytes': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
    prompts = [template.format(word) for pair in PAIRS for word in pair for template in TEMPLATES]
    manifest.update(pairs=PAIRS, templates=TEMPLATES, prompts=prompts,
        hypothesis='Fixed public affect descriptions project existing CLIP image embeddings into low-dimensional directions; no HABS prompt tuning.',
        features='Per frame cosine(high-template-ensemble)-cosine(low-template-ensemble); 9 means+9 population standard deviations and 5x9 phase values.',
        target_or_aggregate_columns_read=[], predictive_performance_computed=False,
        limits='Assigned first-ten-second stimulus prior; actual playback offset and pretraining clip overlap unknown. The unpleasant/pleasant axis is a valence control, not an arousal label.')
    with (OUT / 'source_manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps({'assets': len(sources), 'prompts': len(prompts), 'hf_revision': revision}))


if __name__ == '__main__':
    main()
