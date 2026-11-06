"""Development-only temporal-dependence diagnostic, not a prediction benchmark."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_data as data
import matched_residual_prior as semantic

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/temporal_diagnostic'
SEED, DRAWS = 20261110, 4999


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def centered(frame, values):
    """Remove person/category means to diagnose dependence beyond static preferences."""
    keys = [frame.participant_id, frame.intended_emotion]
    return values - pd.Series(values).groupby(keys).transform('mean').to_numpy()


def statistics(frame, values):
    rows = []
    for pid in sorted(frame.participant_id.unique()):
        take = np.flatnonzero(frame.participant_id.eq(pid))
        take = take[np.argsort(frame.start_s.iloc[take].to_numpy(), kind='stable')]
        v = values[take]
        variance = np.mean(v ** 2)
        # Fixed rank-lag one and three; no data-dependent lag choice.
        row = {'participant_id': pid}
        for lag in [1, 3]:
            row[f'lag{lag}'] = float(np.mean(v[lag:] * v[:-lag]) / max(variance, 1e-12))
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {**data.hashes(), **semantic.hashes(), 'temporal_residual_diagnostic.py': sha(Path(__file__))}
    plan = {'source_hashes': sources, 'development_ids': 18, 'reserved_ids_used': False,
        'scope': 'Descriptive C3development residual diagnostic, NOT nested outer prediction evaluation.',
        'residual': 'HeldID/all-video-disjoint combined semantic residual, then withinperson/category mean removal.',
        'statistics': 'Equal-person lag1/lag3 normalized covariance in chronological rank.',
        'null': '4999 fixedseed independent shuffles WITHIN person/category, preserving static category effects and group counts.',
        'hypothesis': 'Positive short-range dependence beyond static category effects motivates a separately validated temporal model.',
        'limits': 'Within-session drift may include recording order, state and report effects. No causal or independent performance claim.'}
    (OUT / 'diagnostic_plan.json').write_text(json.dumps(plan, indent=2))
    frame, verification = data.load_data()
    frame = frame.reset_index(drop=True)
    residual, inner = semantic.crossfit_residuals(frame, 'combined')
    values = centered(frame, residual)
    observed = statistics(frame, values)
    assert len(observed) == 18 and np.isfinite(observed[['lag1', 'lag3']]).all().all()
    groups = list(frame.groupby(['participant_id', 'intended_emotion'], observed=True).indices.values())
    rng = np.random.default_rng(SEED)
    # Fixed index pairs avoid repeated dataframe work during permutation.
    pairs = []
    for pid in sorted(frame.participant_id.unique()):
        indices = np.flatnonzero(frame.participant_id.eq(pid))
        indices = indices[np.argsort(frame.start_s.iloc[indices].to_numpy(), kind='stable')]
        pairs.append((indices, max(float(np.mean(values[indices] ** 2)), 1e-12)))
    null = np.empty((DRAWS, 2))
    for draw in range(DRAWS):
        permuted = values.copy()
        for group in groups:
            permuted[group] = rng.permutation(values[group])
        null[draw] = [np.mean([np.mean(permuted[idx[lag:]] * permuted[idx[:-lag]]) / var
            for idx, var in pairs]) for lag in [1, 3]]
    summary = {}
    for col, lag in enumerate([1, 3]):
        mean = float(observed[f'lag{lag}'].mean())
        summary[f'lag{lag}'] = {'macro_normalized_covariance': mean,
            'null_mean': float(null[:, col].mean()),
            'null_interval_95': np.quantile(null[:, col], [.025, .975]).tolist(),
            'one_sided_positive_p': float((1 + np.sum(null[:, col] >= mean)) / (DRAWS + 1)),
            'ids_positive': int(observed[f'lag{lag}'].gt(0).sum())}
    forbidden = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    assert set(frame.participant_id).isdisjoint(forbidden['cohort3_reserved_ids'])
    assert sources == {**data.hashes(), **semantic.hashes(), 'temporal_residual_diagnostic.py': sha(Path(__file__))}
    outputs = frame[['participant_id', 'start_marker', 'start_s', 'intended_emotion']].copy()
    outputs['semantic_oof_residual'] = residual
    outputs['within_category_centered_residual'] = values
    outputs.to_csv(OUT / 'residuals.csv', index=False)
    observed.to_csv(OUT / 'per_id.csv', index=False)
    result = {'passed': True, 'development_only': True, 'rows': len(frame), 'ids': 18,
        'source_hashes': sources, 'data_verification': verification, 'inner_folds': inner,
        'statistics': summary, 'reserved_ids_used': False, 'performance_claim': False}
    (OUT / 'diagnostic.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
