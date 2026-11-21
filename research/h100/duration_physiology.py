"""Existing physiological feature definitions generalized to measured video duration."""
from fractions import Fraction
import warnings
import numpy as np
from scipy.signal import butter,detrend,find_peaks,resample_poly,sosfiltfilt,welch
from . import definitions as old_eeg
from . import definitions as old_cardio
from . import definitions as old_body


def samples(signal,fs,start,duration):
    a=round(start*fs);n=round(duration*fs)
    if a<0 or a+n>signal.shape[-1]:return np.asarray(signal)[...,0:0]
    return np.asarray(signal)[...,a:a+n]


def eeg(signal,names,fs,duration):
    missing=np.full(len(old_eeg.E_COLS),np.nan)
    if duration<4 or signal.shape!=(len(names),round(duration*fs)):return missing,0.
    ratio=Fraction(250/fs).limit_denominator(10000)
    x=resample_poly(signal,ratio.numerator,ratio.denominator,axis=1)[:,:round(duration*250)]
    if not np.isfinite(x).all():return missing,0.
    x=sosfiltfilt(butter(4,(1,40),fs=250,btype='bandpass',output='sos'),x,axis=1)
    starts=range(1,int(np.floor(duration-.5)))
    blocks=np.stack([x[:,s*250:(s+1)*250] for s in starts]);std=blocks.std(axis=2)
    med=np.median(std,axis=1,keepdims=True)
    good=(std>=.5)&(std<=80)&(np.ptp(blocks,axis=2)<=150)&(std>=.1*med)&(std<=10*med)
    good[good.mean(axis=1)<.5]=False;quality=float(good.mean())
    if good.any(axis=1).sum()<min(4,len(blocks)):return missing,quality
    reference=np.stack([np.median(b[g],axis=0) if g.any() else np.zeros(250) for b,g in zip(blocks,good)])
    blocks=blocks-reference[:,None,:];freq,power=welch(blocks,fs=250,nperseg=250,axis=2)
    total_mask=(freq>=1)&(freq<=40);total=np.trapezoid(power[:,:,total_mask],freq[total_mask],axis=2)
    bp=np.stack([np.trapezoid(power[:,:,(freq>=lo)&(freq<hi)],freq[(freq>=lo)&(freq<hi)],axis=2) for lo,hi in old_eeg.BANDS],axis=2)
    absolute=np.log10(np.maximum(bp,1e-12));relative=np.log10(np.maximum(bp/np.maximum(total[:,:,None],1e-12),1e-12))
    absolute[~good]=np.nan;relative[~good]=np.nan
    def median_finite(v):
        v=np.asarray(v).ravel();return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
    values=[];split=len(blocks)//2
    for region in old_eeg.REGIONS:
        use=np.array([name in region for name in names])
        for band in range(5):
            a,r=absolute[:,use,band],relative[:,use,band]
            values.extend([median_finite(a),median_finite(r),median_finite(a[split:])-median_finite(a[:split])])
    for name in old_eeg.ELECTRODES:
        for band in (2,3):values.append(median_finite(relative[:,np.array([n==name for n in names]),band]))
    return np.asarray(values),quality


def eda(window_uv,fs,duration):
    missing=np.full(len(old_eeg.G_COLS),np.nan);v=np.asarray(window_uv,dtype=float)
    if duration<4 or len(v)!=round((duration+2)*fs) or not np.isfinite(v).all():return missing,0.
    video=v[round(2*fs):]
    outside=((video/1e6<old_eeg.CALIBRATION_V[0])|(video/1e6>old_eeg.CALIBRATION_V[-1])).mean()
    if outside>.01 or np.mean(np.diff(video)==0)>.5 or np.ptp(old_eeg.conductance(video))<1e-6:return missing,0.
    ratio=Fraction(20/fs).limit_denominator(10000)
    n=round(duration*20);c=resample_poly(old_eeg.conductance(v),ratio.numerator,ratio.denominator)[40:40+n]
    if len(c)!=n:return missing,0.
    c=sosfiltfilt(butter(2,2,fs=20,output='sos'),c);t=np.arange(n)/20
    response=c-np.median(c[:40]);slope=np.polyfit(t,c,1);residual=c-np.polyval(slope,t)
    noise=max(float(1.4826*np.median(abs(np.diff(c)-np.median(np.diff(c))))),1e-6)
    positive,pp=find_peaks(residual,distance=20,prominence=3*noise)
    negative,pn=find_peaks(-residual,distance=20,prominence=3*noise)
    scale=max(float(np.quantile(c,.95)-np.quantile(c,.05)),1e-6);stop=round((duration-1)*20)
    late=float(np.mean(c[100:stop])-np.mean(c[40:min(100,stop)])) if stop>100 else np.nan
    region=response[40:stop]
    values=[np.median(c[:40]),np.mean(region),np.max(region),late,slope[0],np.std(c),
        np.maximum(np.diff(c),0).sum(),np.maximum(-np.diff(c),0).sum(),np.std(residual),len(positive),len(negative),
        np.max(pp['prominences'],initial=0),np.max(pn['prominences'],initial=0),np.argmax(region)/len(region),
        np.mean(region)/scale,late/scale,np.std(residual)/scale,noise]
    return np.sign(values)*np.log1p(np.abs(values)),1.


def ecg(signal,fs,duration):
    missing=np.full(len(old_cardio.ECG_COLS),np.nan);n=round(duration*250)
    if duration<4 or len(signal)!=round(duration*fs) or not np.isfinite(signal).all() or np.std(signal)<1e-8:return missing,0.
    ratio=Fraction(250/fs).limit_denominator(10000)
    x=resample_poly(signal-np.median(signal),ratio.numerator,ratio.denominator,padtype='line')[:n]
    filtered=sosfiltfilt(butter(3,(5,20),fs=250,btype='bandpass',output='sos'),x)
    envelope=np.convolve(filtered**2,np.ones(25)/25,mode='same')
    peaks,_=find_peaks(envelope,distance=round(.33*250),prominence=.5*np.std(envelope[125:-125]))
    peaks=peaks[(peaks>62)&(peaks<n-62)]
    peaks=np.unique(np.asarray([p-20+np.argmax(abs(filtered[p-20:p+21])) for p in peaks],dtype=int))
    rr=np.diff(peaks)/250;good=(rr>=.33)&(rr<=1.8)
    if len(rr)<5 or good.mean()<.8:return missing,0.
    rr=rr[good];times=peaks[1:][good]/250;hr=60/rr;early=times<duration/2;late=times>=duration/2
    if not early.any() or not late.any():return missing,0.
    amp=abs(filtered[peaks]);med=np.median(rr)
    values=[np.median(hr),np.median(hr[late])-np.median(hr[early]),np.median(abs(rr-med)),
            np.quantile(rr,.9)-np.quantile(rr,.1),np.median(abs(np.diff(rr))),np.std(amp)/max(np.mean(amp),1e-12)]
    return np.asarray(values),float(good.mean())


def pupil(times,eyes,start,duration):
    n=int(np.floor(duration*20));grid=np.arange(n)/20;traces=[];cover=[]
    if duration<4:return np.full(len(old_cardio.PUPIL_COLS),np.nan),0.
    for eye in eyes:
        t=times-start;keep=(t>=0)&(t<duration);tt=t[keep];v=eye[keep].copy();valid=np.isfinite(v)&(v>=1)&(v<=9)
        bins=np.full(n,np.nan)
        for i in range(n):
            values=v[valid&(tt>=grid[i])&(tt<grid[i]+.05)]
            if len(values)>=2:bins[i]=np.median(values)
        jumps=np.flatnonzero(abs(np.diff(bins))*20>10)
        for j in jumps:bins[max(0,j-1):min(n,j+3)]=np.nan
        coverage=float(np.isfinite(bins).mean())
        if coverage<.6 or np.isfinite(bins[:40]).sum()<20 or np.nanstd(bins)<.005:bins[:]=np.nan;coverage=0.
        traces.append(bins);cover.append(coverage)
    quality=float(np.mean(cover));usable=[x for x in traces if np.isfinite(x).any()]
    if not usable:return np.full(len(old_cardio.PUPIL_COLS),np.nan),0.
    values=[];stop=duration-1
    for x in usable:
        valid=np.isfinite(x);base=float(np.nanmedian(x[:40]));change=x-base
        response=(grid>=2)&(grid<stop)&valid;late=(grid>=5)&(grid<stop)&valid;early=(grid>=2)&(grid<5)&valid
        slope=np.polyfit(grid[response],x[response],1)[0]
        late_change=np.mean(change[late])-np.mean(change[early]) if late.any() and early.any() else np.nan
        values.append([np.nanmedian(x),np.mean(change[response]),np.quantile(change[response],.9),late_change,slope,np.nanstd(x),
                       np.mean(change[response])/base,slope/base])
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);combined=np.nanmedian(np.asarray(values),axis=0)
    agreement=np.nan;both=np.isfinite(traces[0])&np.isfinite(traces[1])
    if both.sum()>=round(.4*n) and min(np.std(traces[0][both]),np.std(traces[1][both]))>.005:
        agreement=float(np.corrcoef(traces[0][both],traces[1][both])[0,1])
    return np.r_[combined,agreement,1-quality],quality


def respiration(signal,fs,duration):
    missing=np.full(len(old_body.RESP_COLS),np.nan);signal=np.asarray(signal,dtype=float)
    if duration<6 or len(signal)!=round(duration*fs) or not np.isfinite(signal).all() or np.std(signal)<1e-8:return missing,0.
    if np.mean(np.diff(signal)==0)>.8:return missing,0.
    n=round(duration*20);ratio=Fraction(20/fs).limit_denominator(10000)
    x=resample_poly(signal-np.median(signal),ratio.numerator,ratio.denominator,padtype='line')[:n]
    amplitude=max(float(np.quantile(x,.9)-np.quantile(x,.1)),1e-8);t=np.arange(n)/20;slope=np.polyfit(t,x,1)[0]
    y=sosfiltfilt(butter(2,(.05,1.),btype='bandpass',fs=20,output='sos'),detrend(x),padlen=min(100,n-1))
    spread=max(float(np.quantile(y,.9)-np.quantile(y,.1)),1e-8)
    peaks,_=find_peaks(y,distance=16,prominence=.25*spread);intervals=np.diff(peaks)/20
    cycle_cv=float(np.std(intervals)/np.mean(intervals)) if len(intervals)>=2 else np.nan
    f,p=welch(y,fs=20,nperseg=n);band=(f>=.1)&(f<=1.);power=p[band]
    rate=f[band][np.argmax(power)]*60;concentration=float(power.max()/max(power.sum(),1e-12))
    a,b,c,d=[round(n*fraction) for fraction in [.1,.45,.55,.9]]
    early=np.quantile(y[a:b],.9)-np.quantile(y[a:b],.1);late=np.quantile(y[c:d],.9)-np.quantile(y[c:d],.1)
    middle=round(.5*n)
    values=[np.log1p(amplitude),slope/amplitude,(np.mean(x[middle:d])-np.mean(x[a:middle]))/amplitude,
        np.log((late+1e-8)/(early+1e-8)),np.mean(abs(np.diff(y)))*20/spread,len(peaks)*60/duration,rate,
        concentration,cycle_cv,np.mean(np.diff(y)[:-1]*np.diff(y)[1:]<0)]
    return np.asarray(values),1.


def eye(times,coordinates,pupils,directions,start,duration):
    missing=np.full(len(old_body.EYE_COLS),np.nan);keep=(times>=start)&(times<start+duration);n=int(np.floor(duration*20))
    if duration<4 or keep.sum()<200:return missing,0.
    t=times[keep]-start;xy=np.asarray(coordinates)[:,keep].T;pupil=np.asarray(pupils)[:,keep]
    direction=np.asarray(directions)[:,keep,:];norm=np.linalg.norm(direction,axis=2)
    good=np.isfinite(pupil)&(pupil>=1)&(pupil<=9)&np.isfinite(direction).all(axis=2)&(norm>=.5)&(norm<=1.5)
    bins=np.minimum((t*20).astype(int),n-1);speeds=[];dispersions=[];coverage=[];threshold=round(.4*n)
    for side in range(2):
        trace=np.full((n,3),np.nan)
        for b in np.unique(bins):
            use=(bins==b)&good[side]
            if use.sum()>=2:
                v=np.median(direction[side,use],axis=0);length=np.linalg.norm(v)
                if length>.1:trace[b]=v/length
        valid=np.isfinite(trace).all(axis=1);quality=float(valid.mean());coverage.append(quality)
        if quality<.6:trace[:]=np.nan;valid[:]=False
        speed=np.full(n-1,np.nan);adjacent=valid[:-1]&valid[1:]
        speed[adjacent]=np.degrees(np.arccos(np.clip(np.sum(trace[:-1][adjacent]*trace[1:][adjacent],axis=1),-1,1)))*20
        if valid.any():
            center=np.median(trace[valid],axis=0);center/=np.linalg.norm(center)
            dispersions.append(float(np.median(np.degrees(np.arccos(np.clip(trace[valid]@center,-1,1))))))
        speeds.append(speed)
    usable=[s for s in speeds if np.isfinite(s).sum()>=threshold]
    if not usable:return missing,0.
    stack=np.asarray(usable);count=np.isfinite(stack).sum(axis=0)
    combined=np.divide(np.nansum(stack,axis=0),count,out=np.full(n-1,np.nan),where=count>0)
    valid=np.isfinite(combined);sample=combined[valid];clock=(np.arange(n-1)+.5)/20
    early=valid&(clock>=.1*duration)&(clock<.45*duration);late=valid&(clock>=.5*duration)&(clock<.9*duration)
    change=float(np.mean(combined[late])-np.mean(combined[early])) if early.any() and late.any() else np.nan
    dispersion=float(np.median(dispersions));adjacent=np.isfinite(combined[:-1])&np.isfinite(combined[1:])
    acceleration=float(np.median(abs(np.diff(combined)[adjacent]))*20) if adjacent.any() else np.nan
    agreement=np.nan;both=np.isfinite(speeds[0])&np.isfinite(speeds[1])
    if both.sum()>=threshold and min(np.std(speeds[0][both]),np.std(speeds[1][both]))>1e-6:
        agreement=float(np.corrcoef(speeds[0][both],speeds[1][both])[0,1])
    grid=np.full((n,2),np.nan);gaze_good=good.any(axis=0)&np.isfinite(xy).all(axis=1)
    for b in np.unique(bins):
        use=(bins==b)&gaze_good
        if use.sum()>=2:grid[b]=np.median(xy[use],axis=0)
    available=np.isfinite(grid).all(axis=1);spread=np.full(2,np.nan);path=np.nan
    if available.sum()>=round(.6*n):
        spread=np.quantile(grid[available],.75,axis=0)-np.quantile(grid[available],.25,axis=0)
        same=available[:-1]&available[1:];path=float(np.linalg.norm(np.diff(grid,axis=0)[same],axis=1).sum()/max(np.linalg.norm(spread),1e-8))
    values=[np.median(sample),np.quantile(sample,.9),change,np.mean(sample>30),dispersion,sample.sum()/20/max(dispersion,.1),
        acceleration,agreement,*spread,path,1-float(good.any(axis=0).mean())]
    return np.asarray(values),float(np.mean(coverage))
