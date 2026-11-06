"""Outcome-free EEG variance diagnostics; never choose or alter a scored model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fast_alignment import normalize

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/cbramod'


def variance_split(values, people):
    values = np.asarray(values, dtype=float)
    center = values.mean(axis=0)
    total = float(np.sum((values - center) ** 2))
    within = sum(float(np.sum((values[people == pid] - values[people == pid].mean(axis=0)) ** 2))
        for pid in np.unique(people))
    if total <= 0:
        raise ValueError('Variable features required')
    assert -1e-8 <= within <= total + 1e-8
    return {'within_ID_fraction': within / total, 'between_ID_fraction': 1 - within / total}


def main():
    toy = np.array([[0., 1.], [2., 1.], [10., 1.], [12., 1.]])
    np.testing.assert_allclose(variance_split(toy, np.array(['a', 'a', 'b', 'b']))['within_ID_fraction'], 1 / 26)
    plan = json.loads((OUT / 'readout/study_plan.json').read_text())
    manifest = pd.read_csv(OUT / 'trial_manifest.csv')
    safe_path = ROOT / 'out/cohort4/signals_fixed10/development_features.csv'
    assert hashlib.sha256(safe_path.read_bytes()).hexdigest() == plan['source_hashes'][str(safe_path.relative_to(ROOT)).replace('\\', '/')]
    safe = pd.read_csv(safe_path, usecols=['participant_id', 'start_marker', 'fixed10_safe'])
    manifest = manifest.merge(safe, on=['participant_id', 'start_marker'], validate='one_to_one')
    registry = json.loads((ROOT / 'out/research_holdouts_v5.json').read_text())
    assert set(manifest.participant_id) == set(registry['cohort4_allowed_development_ids'])
    assert len(manifest) == 1427
    bundles = []
    people = []
    for pid, person in manifest.groupby('participant_id'):
        path = OUT / 'features' / (pid + '.npz')
        name = str(path.relative_to(ROOT))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == plan['source_hashes'][name]
        with np.load(path, allow_pickle=False) as cache:
            table = person.merge(pd.DataFrame({'start_marker': cache['marker'], 'cache_row': np.arange(len(cache['marker']))}),
                on='start_marker', validate='one_to_one')
            values = cache['features'][table.cache_row.to_numpy()]
            good = table.fixed10_safe.to_numpy() & np.isfinite(values).all(axis=1)
            bundles.append(values[good])
            people.extend([pid] * int(good.sum()))
    values, people = np.concatenate(bundles), np.asarray(people)
    assert values.shape == (1265, 2400)
    groups = {'global_mean': slice(0, 200), 'global_temporal_sd': slice(200, 400),
        'global_late_early_delta': slice(400, 600), 'global600': slice(0, 600), 'regional2400': slice(0, 2400)}
    diagnostics = {name: variance_split(values[:, columns], people) for name, columns in groups.items()}
    within = normalize(values, people)
    within -= within.mean(axis=0)
    singular = np.linalg.svd(within, compute_uv=False)
    fraction = singular ** 2 / np.sum(singular ** 2)
    positive = fraction[fraction > 0]
    spectrum = {'top1_fraction': float(fraction[0]), 'top10_fraction': float(fraction[:10].sum()),
        'components_for80pct': int(np.searchsorted(np.cumsum(fraction), .8) + 1),
        'components_for95pct': int(np.searchsorted(np.cumsum(fraction), .95) + 1),
        'entropy_effective_rank': float(np.exp(-np.sum(positive * np.log(positive))))}
    result = {'passed': True, 'development_IDs': 32, 'measured_eligible_windows': 1265,
        'outcome_columns_read': [], 'predictive_performance_computed': False, 'models_changed': False,
        'raw_variance_decomposition': diagnostics, 'offline_within_ID_normalized_spectrum': spectrum,
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'readout_plan_sha256': hashlib.sha256((OUT / 'readout/study_plan.json').read_bytes()).hexdigest(),
        'interpretation': 'Between-ID feature variance is not itself proof of confounding or inability to predict arousal. No outcome association or held-out improvement is established by these diagnostics.'}
    (OUT / 'variation_diagnostic.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
