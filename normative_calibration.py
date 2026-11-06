"""Time-spread allocation and alternative pre-task category personalization."""
import hashlib
from pathlib import Path
import numpy as np
import calibration_policy as policy
import cohort4_prestimulus_study as context

HEADS = ['pre_assignment_response_b1_hierarchical', 'pre_combined_response_b1_hierarchical']


def hashes():
    root = Path(__file__).resolve().parent
    return {**context.hashes(), **{name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in
        ['normative_calibration.py', 'calibration_policy.py']}}


def time_spread(metadata):
    """Greedily cover the full session clock with ten distinct video identities."""
    t = metadata.start_s.to_numpy(dtype=float)
    if len(t) <= 10 or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('Chronological finite session times required')
    video = policy.video_keys(metadata.video)
    if len(np.unique(video)) < 10:
        raise ValueError('Ten distinct videos required')
    selected = []
    for target in np.linspace(t[0], t[-1], 10):
        distance = abs(t - target)
        distance[np.isin(video, video[selected])] = np.inf
        selected.append(int(np.argmin(distance)))
    return np.asarray(selected)


def predict(train, ordered):
    """All models see only this ordered frame's first ten rating values."""
    result = context.predict(train, ordered)['ten_ratings']
    a, b = train.copy(), ordered.copy()
    a['intended_emotion'] = a.pre_default.fillna(a.intended_emotion)
    b['intended_emotion'] = b.pre_default.fillna(b.intended_emotion)
    alternative = context.predict(a, b)['ten_ratings']
    query_mask = context.context.distribution.previous.hierarchy.style.query_mask(ordered, 10)
    present = ordered.pre_default.notna().to_numpy()[10:][query_mask]
    for head in HEADS:
        values = alternative[head].copy()
        values[~present] = result[head][~present]
        result['normative__' + head] = values
        for weight in [.25, .5, .75]:
            result[f'mixed{weight:g}__' + head] = (1 - weight) * result[head] + weight * values
    assert len(result) == 49
    return result
