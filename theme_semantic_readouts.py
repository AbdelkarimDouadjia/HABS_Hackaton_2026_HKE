"""Frozen theme semantics versus equally weighted lexical and random controls."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

import cohort4_prestimulus_study as context

ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / 'out/theme_embeddings'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    names = ['theme_semantic_readouts.py', 'theme_encoder_protocol.json', 'out/theme_embeddings/embeddings.npz',
        'out/theme_embeddings/verification.json', 'out/theme_embeddings/vocabulary.json', 'requirements-text.lock.txt']
    return {**context.hashes(), **{name: sha(ROOT / name) for name in names}}


def load_embeddings():
    verification = json.loads((FEATURES / 'verification.json').read_text())
    assert verification['passed'] and verification['frozen_encoder']
    for name, digest in verification['source_hashes'].items():
        assert sha(ROOT / name) == digest, name
    assert sha(FEATURES / 'embeddings.npz') == verification['embeddings_sha256']
    protocol = json.loads((ROOT / 'theme_encoder_protocol.json').read_text())
    assert verification['model_files_sha256'] == protocol['files_sha256']
    for name, digest in protocol['files_sha256'].items():
        assert sha(ROOT / 'data/models/theme_minilm' / name) == digest
    with np.load(FEATURES / 'embeddings.npz', allow_pickle=False) as cache:
        themes, embeddings = cache['themes'], cache['embeddings'].astype(float)
    assert embeddings.shape == (len(themes), 384) and len(set(themes)) == len(themes)
    return dict(zip(themes.tolist(), embeddings))


def theme_values(frame, lookup, random=False):
    values = []
    for theme in frame.pre_theme.fillna('__missing__').astype(str):
        if theme == '__missing__':
            values.append(np.zeros(384))
        elif random:
            seed = int.from_bytes(hashlib.sha256(theme.encode()).digest()[:8], 'little')
            vector = np.random.default_rng(seed).normal(size=384)
            values.append(vector / np.linalg.norm(vector))
        else:
            if theme not in lookup:
                raise ValueError('Theme absent from frozen development-only embedding vocabulary')
            values.append(lookup[theme])
    return np.asarray(values)


def raw_predictions(train, valid, lookup):
    assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
    fields = list(context.FIELDS.values())
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x = encoder.fit_transform(train[fields].fillna('__missing__').astype(str))
    z = encoder.transform(valid[fields].fillna('__missing__').astype(str))
    base = context.context.median_prior(train, valid, 'intended_emotion')
    target = train.rating_arousal.to_numpy(dtype=float) - context.context.median_prior(train, train, 'intended_emotion')
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    designs = {'onehot': (x, z)}
    for kind in ['semantic', 'random']:
        a, b = theme_values(train, lookup, kind == 'random'), theme_values(valid, lookup, kind == 'random')
        designs[kind] = (np.c_[x, a], np.c_[z, b])
    texts_x = train.pre_theme.fillna('__missing__').astype(str).str.replace('_', ' ', regex=False)
    texts_z = valid.pre_theme.fillna('__missing__').astype(str).str.replace('_', ' ', regex=False)
    for kind, analyzer, ngram in [('word', 'word', (1, 2)), ('character', 'char_wb', (3, 5))]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, norm='l2', dtype=np.float64)
        a = vectorizer.fit_transform(texts_x).toarray()
        b = vectorizer.transform(texts_z).toarray()
        designs[kind] = (np.c_[x, a], np.c_[z, b])
    result = {}
    for kind, (a, b) in designs.items():
        for alpha in [20, 100]:
            estimator = Ridge(alpha=alpha, fit_intercept=False).fit(a, target, sample_weight=weights)
            result[f'{kind}_ridge{alpha}'] = base + estimator.predict(b)
    assert len(result) == 10
    return result


def calibrate(train, ordered, predictions):
    hierarchy = context.context.distribution.previous.hierarchy
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite calibration ratings required')
    result = {}
    for name, raw in predictions.items():
        result[name + '_population'] = np.clip(raw[10:], 1, 9)
        result[name + '_half_offset'] = np.clip(raw[10:] + .5 * np.median(known - raw[:10]), 1, 9)
        delta = hierarchy.conditional_adjustment(prior, ordered, known - raw[:10], True)
        result[name + '_hierarchical'] = np.clip(raw[10:] + delta, 1, 9)
    assert len(result) == 30
    return result


def is_candidate(name):
    return name.split('__')[-1].startswith('theme_semantic_')
