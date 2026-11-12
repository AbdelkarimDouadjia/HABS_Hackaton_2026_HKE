"""Unchanged verified reference function, copied from the frozen training-expansion source."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
import marker_context

def reference_predict(train, valid):
    base = marker_context.median_prior(train, valid, 'intended_emotion')
    residual = train.rating_arousal.to_numpy(float) - marker_context.median_prior(train, train, 'intended_emotion')
    weight = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weight /= weight.mean()
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x = encoder.fit_transform(train[['pre_theme']].fillna('__missing__').astype(str))
    z = encoder.transform(valid[['pre_theme']].fillna('__missing__').astype(str))
    ridge = Ridge(alpha=20, fit_intercept=False).fit(x, residual, sample_weight=weight)
    delta = ridge.predict(z)
    present = valid.pre_theme.notna().to_numpy() & np.any(z != 0, axis=1)
    delta[~present] = 0
    return np.clip(base + delta, 1, 9)
