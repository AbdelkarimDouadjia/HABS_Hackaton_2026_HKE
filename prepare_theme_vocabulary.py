"""Collect development-only pre-task theme strings; no ratings are read."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/theme_embeddings'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    registry = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    allowed = registry['cohort3_allowed_development_ids'] + json.loads((ROOT / 'cohort4_protocol.json').read_text())['development_ids']
    forbidden = registry['cohort3_reserved_ids'] + registry['cohort2_closed_confirmation_ids'] + registry['cohort4_closed_confirmation_ids']
    assert set(allowed).isdisjoint(forbidden) and len(allowed) == 50
    table = pd.read_csv(ROOT / 'sample/labels_train.csv',
        usecols=['participant_id', 'day', 'video_theme'], dtype='string')
    table = table.loc[table.participant_id.isin(allowed) & pd.to_numeric(table.day).eq(1)]
    themes = sorted(table.video_theme.dropna().str.strip().str.lower().replace('', pd.NA).dropna().unique())
    assert themes and len(themes) == len(set(themes)) and '__missing__' not in themes
    manifest = {'themes': themes, 'allowed_development_ids': sorted(allowed), 'no_ratings_read': True,
        'source_hashes': {name: sha(ROOT / name) for name in ['prepare_theme_vocabulary.py',
            'out/research_holdouts_v3.json', 'cohort4_protocol.json', 'sample/labels_train.csv', 'theme_encoder_protocol.json']}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'vocabulary.json').write_text(json.dumps(manifest, indent=2))
    print('Development-only theme vocabulary:', len(themes), 'themes,', len(allowed), 'IDs; no rating columns read.')


if __name__ == '__main__':
    run()
