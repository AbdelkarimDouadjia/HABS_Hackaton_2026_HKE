"""Pinned CPU ONNX sentence encoder, separated from the research environment."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'data/models/theme_minilm'
OUT = ROOT / 'out/theme_embeddings'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pool(hidden, attention):
    mask = attention[:, :, None].astype(np.float32)
    values = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def run():
    protocol = json.loads((ROOT / 'theme_encoder_protocol.json').read_text())
    for name, digest in protocol['files_sha256'].items():
        assert sha(MODEL / name) == digest, name
    manifest = json.loads((OUT / 'vocabulary.json').read_text())
    for name, digest in manifest['source_hashes'].items():
        assert sha(ROOT / name) == digest, name
    tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL / 'onnx/model.onnx'), options, providers=['CPUExecutionProvider'])
    input_names = [item.name for item in session.get_inputs()]
    assert set(input_names) == {'input_ids', 'attention_mask', 'token_type_ids'}

    def encode(texts):
        tokens = tokenizer.encode_batch(texts)
        values = {'input_ids': np.array([token.ids for token in tokens], dtype=np.int64),
            'attention_mask': np.array([token.attention_mask for token in tokens], dtype=np.int64),
            'token_type_ids': np.array([token.type_ids for token in tokens], dtype=np.int64)}
        assert max(len(token.ids) for token in tokens) < 256
        output = session.run(None, {name: values[name] for name in input_names})
        assert len(output) == 1 and output[0].shape[:2] == values['input_ids'].shape
        return pool(output[0], values['attention_mask'])

    themes = manifest['themes']
    texts = ['I am watching a video about ' + theme.replace('_', ' ') + '.' for theme in themes]
    embeddings = np.concatenate([encode(texts[start:start + 16]) for start in range(0, len(texts), 16)])
    assert embeddings.shape == (len(themes), 384) and np.isfinite(embeddings).all()
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1., rtol=0, atol=1e-6)
    # Padding and batch composition must not materially alter an embedding.
    for index in [0, len(themes) // 2, len(themes) - 1]:
        np.testing.assert_allclose(encode([texts[index]])[0], embeddings[index], rtol=0, atol=1e-5)
    sanity = encode(['A dog is running.', 'A puppy is running.', 'An airplane is landing.'])
    assert sanity[0] @ sanity[1] > sanity[0] @ sanity[2]
    # Masked padding must never contribute to the sentence mean.
    synthetic = np.array([[[1., 0.], [0., 1.], [100., 100.]]], dtype=np.float32)
    np.testing.assert_allclose(pool(synthetic, np.array([[1, 1, 0]])), [[2 ** -.5, 2 ** -.5]], atol=1e-7)
    np.savez_compressed(OUT / 'embeddings.npz', themes=np.asarray(themes), embeddings=embeddings)
    stamp = {'passed': True, 'source_hashes': {name: sha(ROOT / name) for name in
        ['extract_theme_embeddings.py', 'theme_encoder_protocol.json', 'requirements-text.txt', 'out/theme_embeddings/vocabulary.json']},
        'model_files_sha256': protocol['files_sha256'], 'environment': {name: version(name) for name in ['numpy', 'onnxruntime', 'tokenizers']},
        'rows': len(themes), 'dimensions': 384, 'embeddings_sha256': sha(OUT / 'embeddings.npz'),
        'masked_pooling_check': True, 'batch_padding_parity': True, 'semantic_sanity': True,
        'no_ratings_or_ids_as_encoder_inputs': True, 'frozen_encoder': True}
    (OUT / 'verification.json').write_text(json.dumps(stamp, indent=2))
    print(json.dumps({key: value for key, value in stamp.items() if key not in ['source_hashes', 'model_files_sha256']}, indent=2))


if __name__ == '__main__':
    run()
