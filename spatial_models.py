"""Covariance alignment, matrix-log features and supervised SPoC spatial filters."""
import numpy as np
from scipy.linalg import eigh


def symmetric_function(matrices,function):
    matrices=(matrices+np.swapaxes(matrices,-1,-2))/2
    values,vectors=np.linalg.eigh(matrices)
    floor=np.maximum(np.max(values,axis=-1,keepdims=True)*1e-8,1e-12)
    values=np.maximum(values,floor)
    return (vectors*function(values)[...,None,:])@np.swapaxes(vectors,-1,-2)


def prepare_covariances(cov,persons,align):
    """Independent label-free within-ID recentering; caller supplies fold-permitted rows."""
    cov=np.asarray(cov,dtype=float);valid=np.isfinite(cov).all(axis=(1,2,3,4))
    result=np.empty_like(cov)
    for person in np.unique(persons):
        ix=np.flatnonzero(persons==person);good=ix[valid[ix]]
        reference=np.mean(cov[good,0],axis=0) if len(good) else np.broadcast_to(np.eye(cov.shape[-1]),cov.shape[2:])
        values=cov[ix].copy();values[~valid[ix]]=reference
        if align:
            whitening=symmetric_function(reference,lambda x:x**-.5)
            values=whitening[None,None]@values@whitening[None,None]
        result[ix]=values
    return result,valid


def spoc_filters(cov,target,valid,weights,n_components=4,dynamic=False):
    if valid.sum()<10:raise ValueError('Not enough valid covariance windows for supervised spatial filtering')
    x=cov[valid];y=np.asarray(target)[valid].copy();w=np.asarray(weights)[valid];w=w/w.sum()
    y-=np.sum(w*y);y/=max(float(np.sqrt(np.sum(w*y*y))),1e-8)
    average=np.einsum('n,nbij->bij',w,x[:,0])
    response=x[:,2]-x[:,1] if dynamic else x[:,0]
    contrast=np.einsum('n,n,nbij->bij',w,y,response)
    filters=[]
    for mean,cross in zip(average,contrast):
        mean=(mean+mean.T)/2;cross=(cross+cross.T)/2
        mean+=np.eye(len(mean))*max(float(np.trace(mean)/len(mean)),1e-9)*1e-6
        values,vectors=eigh(cross,mean)
        filters.append(vectors[:,np.argsort(abs(values))[::-1][:n_components]])
    return np.asarray(filters)


def spoc_features(cov,filters,valid):
    power=np.einsum('bik,nsbij,bjk->nsbk',filters,cov,filters,optimize=True)
    logged=np.log(np.maximum(power,1e-12))
    result=np.concatenate([logged[:,0].reshape(len(cov),-1),(logged[:,2]-logged[:,1]).reshape(len(cov),-1)],axis=1)
    result[~valid]=np.nan
    return result


def log_features(cov,valid):
    logged=symmetric_function(cov,np.log)
    i,j=np.triu_indices(cov.shape[-1]);weight=np.where(i==j,1.,np.sqrt(2.))
    full=(logged[:,0,:,:, :][...,i,j]*weight).reshape(len(cov),-1)
    change=((logged[:,2]-logged[:,1])[...,i,j]*weight).reshape(len(cov),-1)
    full[~valid]=np.nan;change[~valid]=np.nan
    return full,change
