"""Training-only geometry and hidden-outcome raw-mean replay, never query error."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import cohort4_panns_mean_study as run


def main():
    config = json.loads((run.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert run.prediction_proof()['passed']
    binding = json.loads((run.OUT / 'control_binding.json').read_text())
    assert binding['control_artifact_sha256'] == run.control_ledger()
    assert json.loads((run.OUT / 'independent_verification.json').read_text())['passed']
    frame, arrays, _, _ = run.load()
    original = json.loads((run.OUT / 'development_diagnostics.json').read_text())
    rows, raw_rows = [], []
    for pid in sorted(frame.participant_id.unique()):
        train, valid = run.linear.policy_data.fold(frame, pid)
        hidden = valid.drop(columns='rating_arousal')
        raw, _ = run.model.fit_means(train, hidden, arrays)
        for name, values in raw.items():
            assert run.model.personal.old.array_sha(values) == original[pid]['models'][name]['raw_sha256']
            raw_rows.append({'participant_id': pid, 'mean': name, 'raw_min': float(values.min()),
                'raw_max': float(values.max()), 'raw_std': float(values.std()),
                'raw_fraction_outside1to9': float(np.mean((values < 1) | (values > 9)))})
        tx, vx = train.audio_row.to_numpy(dtype=int), hidden.audio_row.to_numpy(dtype=int)
        unique, inverse = np.unique(tx, return_inverse=True)
        people = train.participant_id.to_numpy()
        _, index, counts = np.unique(people, return_inverse=True, return_counts=True)
        weight = 1 / counts[index]; weight /= weight.mean()
        grouped_weight = np.bincount(inverse, weights=weight)
        for view in ['embedding', 'tags']:
            values = arrays[view].astype(float)
            x_trial = values[tx]
            center, scale = x_trial.mean(axis=0), x_trial.std(axis=0)
            safe_scale = np.where(scale > 1e-10, scale, 1.)
            x, z = (values[unique] - center) / safe_scale, (values[vx] - center) / safe_scale
            kernel = (x @ x.T) * np.sqrt(np.outer(grouped_weight, grouped_weight))
            eigenvalues = np.maximum(np.linalg.eigvalsh(kernel), 0.)
            raw_norm = np.linalg.norm(values[vx], axis=1)
            row = {'participant_id': pid, 'view': view, 'training_trials': len(train),
                'unique_training_clips': len(unique), 'dimensions': values.shape[1],
                'training_keys_sha256': run.model.key_sha(train),
                'constant_columns': int((scale <= 1e-10).sum()),
                'columns_with_nonzero_std_below1e-4': int(((scale > 1e-10) & (scale < 1e-4)).sum()),
                'maximum_absolute_held_training_zscore': float(abs(z).max()),
                'held_fraction_coordinates_abs_z_above5': float(np.mean(abs(z) > 5)),
                'held_fraction_coordinates_abs_z_above10': float(np.mean(abs(z) > 10)),
                'maximum_held_row_norm_after_column_scaling': float(np.linalg.norm(z, axis=1).max()),
                'maximum_training_row_norm_after_column_scaling': float(np.linalg.norm(x, axis=1).max()),
                'minimum_held_unscaled_vector_norm': float(raw_norm.min()),
                'maximum_held_unscaled_vector_norm': float(raw_norm.max())}
            for alpha in [20., 100., 1000.]:
                row[f'effective_ridge_degrees_a{alpha:g}'] = float(np.sum(eigenvalues / (eigenvalues + alpha)))
            # A bounded input geometry for diagnosis only, never substituted into old predictions.
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            unit = values / np.maximum(norms, 1e-12)
            row['maximum_unscaled_cosine_similarity_to_training'] = float((unit[vx] @ unit[unique].T).max())
            row['minimum_held_nearest_training_cosine'] = float((unit[vx] @ unit[unique].T).max(axis=1).min())
            assert row['training_keys_sha256'] == original[pid]['training_keys_sha256']
            rows.append(row)
        print('PANNs input geometry and exact raw-mean replay', pid, flush=True)
    out = run.INPUT / 'geometry_diagnostic'
    out.mkdir(exist_ok=True)
    for name in ['folds.csv', 'raw_predictions_without_targets.csv', 'report.json']:
        if (out / name).exists():
            raise FileExistsError('Preserve the original diagnostic')
    table, raw_table = pd.DataFrame(rows), pd.DataFrame(raw_rows)
    table.to_csv(out / 'folds.csv', index=False)
    raw_table.to_csv(out / 'raw_predictions_without_targets.csv', index=False)
    summary = {}
    for view, group in table.groupby('view'):
        fields = ['maximum_absolute_held_training_zscore', 'held_fraction_coordinates_abs_z_above10',
            'effective_ridge_degrees_a1000', 'maximum_held_row_norm_after_column_scaling',
            'maximum_training_row_norm_after_column_scaling', 'minimum_held_nearest_training_cosine']
        summary[view] = {field: {'min': float(group[field].min()), 'median': float(group[field].median()),
            'max': float(group[field].max())} for field in fields}
    assert config['source_hashes'] == run.hashes() and run.prediction_proof()['passed']
    assert binding['control_artifact_sha256'] == run.control_ledger()
    report = {'source_sha256': run.sha(run.ROOT / 'diagnose_panns_geometry.py'),
        'parent_study_plan_sha256': run.sha(run.OUT / 'study_plan.json'),
        'all416_original_raw_mean_hashes_reproduced': len(raw_rows) == 416,
        'fold_view_count': len(rows), 'summary': summary,
        'held_outcome_columns_available_to_diagnostic_predictor': [],
        'query_error_statistics_computed': False, 'models_or_exclusions_changed': False,
        'closed_or_reserved_outcomes_opened': False,
        'interpretation': 'Descriptive train-only normalization/OOD and unscored raw-prediction replay. It can motivate a NEW model/protocol but cannot establish that a replacement improves accuracy.'}
    assert report['all416_original_raw_mean_hashes_reproduced'] and len(rows) == 64
    with (out / 'report.json').open('x') as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
