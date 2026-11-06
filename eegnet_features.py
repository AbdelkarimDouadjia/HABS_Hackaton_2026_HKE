"""Six-second EEG tensors for a trainable decoder, with no post-window samples."""
from fractions import Fraction
import numpy as np
from scipy.signal import butter,resample_poly,sosfiltfilt
from spatial_features import CHANNELS

SECONDS=6
RATE=250


def preprocess(signal,fs):
    empty=np.zeros((len(CHANNELS),SECONDS*RATE),dtype=np.float32)
    if signal.ndim!=2 or signal.shape[0]!=len(CHANNELS) or signal.shape[1]<round(SECONDS*fs):return empty,0.
    signal=np.asarray(signal[:,:round(SECONDS*fs)],dtype=float)
    finite=np.isfinite(signal).all(axis=1);x=np.where(np.isfinite(signal),signal,0.)
    good=finite&(x.std(axis=1)>=.1)&(x.std(axis=1)<=80)&(np.ptp(x,axis=1)<=250)
    quality=float(good.mean())
    if quality<.75:return empty,0.
    x-=np.median(x,axis=1,keepdims=True)
    scale=np.maximum(1.4826*np.median(abs(x),axis=1,keepdims=True),1.)
    x=np.clip(x,-6*scale,6*scale);x[~good]=0.
    ratio=Fraction(RATE/fs).limit_denominator(10000)
    x=resample_poly(x,ratio.numerator,ratio.denominator,axis=1,padtype='line')[:,:SECONDS*RATE]
    x=sosfiltfilt(butter(4,40,fs=RATE,output='sos'),x,axis=1)
    x-=x[good].mean(axis=0,keepdims=True);x[~good]=0.
    return (x/100).astype(np.float32),quality
