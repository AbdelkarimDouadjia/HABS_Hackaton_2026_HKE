"""Recover pretask intended-emotion context from the organizer's public event lookup."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent


def intended_context(frame):
    markers=pd.read_csv(ROOT/'sample/markers.csv');markers=markers.loc[markers['Start Marker']>=10100]
    assert not markers['Start Marker'].duplicated().any(),'Ambiguous marker-to-task lookup'
    names=markers['Emotion or task'].str.lower().replace({'excitation':'excitement','blame':'guilt'})
    lookup=dict(zip(markers['Start Marker'],names))
    return pd.to_numeric(frame.start_marker,errors='coerce').map(lookup).fillna('missing_context')


def median_prior(train,test,column):
    stats=train.groupby(column).rating_arousal.agg(['median','count']);base=float(train.rating_arousal.median())
    count=test[column].map(stats['count']).fillna(0).to_numpy()
    value=test[column].map(stats['median']).fillna(base).to_numpy()
    return base+count/(count+5)*(value-base)
