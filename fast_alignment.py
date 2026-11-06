"""Equivalent median/IQR batch alignment with vectorized quantiles for complete columns."""
import warnings
import numpy as np


def normalize(x,persons):
    result=np.asarray(x,dtype=float).copy();persons=np.asarray(persons)
    if result.ndim!=2 or len(result)!=len(persons):raise ValueError('One participant ID per feature row is required')
    for person in np.unique(persons):
        ix=np.flatnonzero(persons==person);v=result[ix]
        work=v[~np.isnan(v).all(axis=1)]
        if not len(work):continue
        complete=~np.isnan(work).any(axis=0);med=np.empty(v.shape[1]);quantiles=np.empty((2,v.shape[1]))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            if complete.any():
                med[complete]=np.median(work[:,complete],axis=0)
                quantiles[:,complete]=np.quantile(work[:,complete],[.25,.75],axis=0)
            if (~complete).any():
                med[~complete]=np.nanmedian(work[:,~complete],axis=0)
                quantiles[:,~complete]=np.nanquantile(work[:,~complete],[.25,.75],axis=0)
            scale=quantiles[1]-quantiles[0]
            scale=np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)
            result[ix]=np.clip((v-med)/scale,-5,5)
    return result
