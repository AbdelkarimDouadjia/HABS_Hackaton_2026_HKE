"""Fit/infer separation for the existing category-median plus Ridge20 reference."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
import marker_context

KEYS=['participant_id','day','start_marker','video']
CONTEXT=['intended_emotion','pre_theme']
FORBIDDEN={'rating_arousal','rating_valence','rating_dominance','final_emotion_label',
           'self_reported_emotion_1','self_reported_emotion_2','self_reported_emotion_3'}


@dataclass
class ReferenceModel:
    prior_training: pd.DataFrame
    encoder: OneHotEncoder
    ridge: Ridge


def validate_keys(frame):
    if not set(KEYS+CONTEXT)<=set(frame):raise ValueError('Required trial keys/category/theme columns are missing')
    if frame[KEYS].isna().any().any() or frame[KEYS].duplicated().any():raise ValueError('Missing or duplicate query/training keys')
    if frame.intended_emotion.isna().any() or frame.intended_emotion.eq('missing_context').any():
        raise ValueError('Required public marker category unavailable')


def fit_reference(train):
    validate_keys(train)
    if 'rating_arousal' not in train or not len(train) or not train.rating_arousal.between(1,9).all():
        raise ValueError('Authorized finite training arousal values in1..9 are required')
    # These operations are copied directly from the verified reference implementation.
    residual=train.rating_arousal.to_numpy(float)-marker_context.median_prior(train,train,'intended_emotion')
    weight=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weight/=weight.mean()
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    x=encoder.fit_transform(train[['pre_theme']].fillna('__missing__').astype(str))
    ridge=Ridge(alpha=20,fit_intercept=False).fit(x,residual,sample_weight=weight)
    return ReferenceModel(train[['intended_emotion','rating_arousal']].copy(),encoder,ridge)


def infer_reference(model,query):
    if FORBIDDEN&set(query):raise ValueError('Query outcomes or post-response annotations are forbidden')
    if set(query)!=set(KEYS+CONTEXT):raise ValueError('Only declared target-free keys/category/theme may enter inference')
    validate_keys(query)
    base=marker_context.median_prior(model.prior_training,query,'intended_emotion')
    z=model.encoder.transform(query[['pre_theme']].fillna('__missing__').astype(str))
    delta=model.ridge.predict(z)
    present=query.pre_theme.notna().to_numpy()&np.any(z!=0,axis=1)
    delta[~present]=0
    prediction=np.clip(base+delta,1,9)
    if prediction.shape!=(len(query),) or not np.isfinite(prediction).all():raise ValueError('Incomplete/nonfinite predictions')
    return prediction
