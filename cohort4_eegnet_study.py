"""Train a compact EEG waveform decoder under held-ID/video exclusion."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import warnings
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import cohort4_duration_data as data
import cohort4_signal_study as scalar
from multitask_latent_study import centered_target

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort4/eegnet'
SEED=20261109
EPOCHS=30
BATCH=16
MODES=['state','response','multitask']


def hashes():
    return {**data.hashes(),**{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
        ['cohort4_eegnet_study.py','cohort4_signal_study.py','multitask_latent_study.py','requirements-eegfm-cuda.lock.txt']}}


LOADED_HASHES=hashes()


def load_data():
    frame,info,tensors=data.load_data(load_tensors=True)
    labels=pd.read_csv(ROOT/'sample/labels_train.csv',na_values=['TESTSUBJECT'])
    labels=labels.loc[labels.day.eq(1)&labels.participant_id.isin(frame.participant_id),
        ['participant_id','day','start_marker','rating_valence']].rename(columns={'rating_valence':'aux_valence'})
    labels.aux_valence=pd.to_numeric(labels.aux_valence,errors='coerce')
    labels.loc[~labels.aux_valence.between(1,9),'aux_valence']=np.nan
    frame=frame.merge(labels,on=['participant_id','day','start_marker'],validate='one_to_one')
    assert len(frame)==1427
    return frame,info,tensors


def waveform_batch(frame,tensors):
    x=np.asarray(tensors[frame.tensor_index.to_numpy()],dtype=np.float32).copy();available=frame.tensor_quality.gt(0).to_numpy()
    people=frame.participant_id.to_numpy()
    for person in np.unique(people):
        group=people==person;good=group&available
        if good.any():
            rms=np.sqrt(np.mean(x[good].astype(float)**2,axis=(1,2)));factor=np.clip(.1/max(float(np.median(rms)),.005),.25,4.)
            x[group]*=np.float32(factor)
    x[~available]=0.
    return x,available


def targets(train,mode):
    context=data.fixed.context
    primary=centered_target(train,train.rating_arousal.to_numpy()) if mode!='response' else (
        train.rating_arousal.to_numpy()-context.median_prior(train,train,'intended_emotion'))
    values=[primary]
    if mode=='multitask':
        valence=train.aux_valence.to_numpy()
        for v in [valence,abs(valence-5)]:
            good=np.isfinite(v);target=np.full(len(train),np.nan)
            if good.any():target[good]=centered_target(train.loc[good],v[good])
            values.append(target)
    y=np.column_stack(values)
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);scale=np.nanstd(y,axis=0)
    scale=np.where(np.isfinite(scale)&(scale>.1),scale,1.)
    assert np.isfinite(y[:,0]).all()
    return y/scale,scale


def configure():
    import torch
    torch.set_num_threads(1);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def model_for(channels,times,outputs,device):
    import torch
    from braindecode.models import EEGNet
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message="Parameter 'final_layer_with_constraint=False'.*",category=DeprecationWarning)
        model=EEGNet(n_chans=channels,n_outputs=outputs,n_times=times,sfreq=250,F1=8,D=2,F2=16,
            kernel_length=64,depthwise_kernel_length=16,drop_prob=.5).to(device)
    torch.nn.init.zeros_(model.final_layer.conv_classifier.weight);torch.nn.init.zeros_(model.final_layer.conv_classifier.bias)
    return model


def recalibrate_batch_norm(model,training,device):
    """Estimate each layer's global input moments with final weights and dropout off."""
    import torch
    model.eval()
    for layer in [m for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d)]:
        moments={'count':0,'mean':None,'m2':None,'batches':0}
        def collect(module,args):
            x=args[0].detach();dims=tuple(i for i in range(x.ndim) if i!=1);n=x.numel()//x.shape[1]
            mean=x.mean(dim=dims).cpu().double().numpy();m2=x.var(dim=dims,unbiased=False).cpu().double().numpy()*n
            if moments['count']==0:moments.update(count=n,mean=mean,m2=m2)
            else:
                previous=moments['count'];total=previous+n;delta=mean-moments['mean']
                moments['m2']+=m2+delta**2*previous*n/total
                moments['mean']+=delta*n/total;moments['count']=total
            moments['batches']+=1
        handle=layer.register_forward_pre_hook(collect)
        with torch.no_grad():
            for start in range(0,len(training),BATCH):model(training[start:start+BATCH].to(device))
        handle.remove();assert moments['count']>1
        layer.running_mean.copy_(torch.as_tensor(moments['mean'],dtype=layer.running_mean.dtype,device=device))
        layer.running_var.copy_(torch.as_tensor(moments['m2']/(moments['count']-1),dtype=layer.running_var.dtype,device=device))
        layer.num_batches_tracked.fill_(moments['batches'])


def infer(model,x,device):
    import torch
    model.eval();results=[]
    with torch.no_grad():
        for start in range(0,len(x),BATCH):
            batch=torch.as_tensor(x[start:start+BATCH],dtype=torch.float32,device=device)
            results.append(model(batch).reshape(len(batch),-1).cpu().numpy())
    return np.concatenate(results)


def fit_network(x,z,y,weights,epochs=EPOCHS,device='cuda',progress_label=None):
    import torch
    configure()
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Registered waveform study requires CUDA')
    model=model_for(x.shape[1],x.shape[2],y.shape[1],device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    tx=torch.as_tensor(x,dtype=torch.float32);ty=torch.as_tensor(np.nan_to_num(y),dtype=torch.float32,device=device)
    mask=torch.as_tensor(np.isfinite(y),dtype=torch.float32,device=device);w=torch.as_tensor(weights,dtype=torch.float32,device=device)
    task=torch.tensor([1.]+[.25]*(y.shape[1]-1),device=device);losses=[]
    criterion=torch.nn.SmoothL1Loss(beta=.5,reduction='none')
    for epoch in range(epochs):
        model.train();total=0.
        for batch in torch.randperm(len(tx)).split(BATCH):
            optimizer.zero_grad(set_to_none=True);gpu=batch.to(device)
            prediction=model(tx[batch].to(device)).reshape(len(batch),y.shape[1])
            loss=((criterion(prediction,ty[gpu])*mask[gpu]*task).sum(dim=1)*w[gpu]).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(batch)
        losses.append(total/len(tx))
        if progress_label is not None and (epoch+1)%10==0:print('EEGNet training',progress_label,'epoch',epoch+1,'loss',round(losses[-1],6),flush=True)
    recalibrate_batch_norm(model,tx,device)
    # Save the pre-inference state: the library's spatial max-norm layer can update weights during forward.
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    prediction=infer(model,z,device)
    assert np.isfinite(prediction).all() and np.isfinite(losses).all()
    return prediction,losses,state


def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def fit_deltas(train,valid,tensors,epochs=EPOCHS,device='cuda'):
    x,good=waveform_batch(train,tensors);z,available=waveform_batch(valid,tensors)
    if good.sum()<30 or train.loc[good,'participant_id'].nunique()<3:raise ValueError('Insufficient usable training EEG')
    weights=1/train.loc[good,'participant_id'].map(train.loc[good,'participant_id'].value_counts()).to_numpy();weights/=weights.mean()
    result={};payload={};keys=['participant_id','day','start_marker','video']
    for mode in MODES:
        y,scale=targets(train,mode)
        label=str(valid.participant_id.iloc[0])+' '+mode if epochs==EPOCHS else None
        p,losses,state=fit_network(x[good],z,y[good],weights,epochs,device,progress_label=label)
        delta=p[:,0]*scale[0];delta[~available]=0.;result['eegnet_'+mode]=delta
        manifest={'mode':mode,'epochs':epochs,'seed':SEED,'train_rows':int(good.sum()),
            'train_trial_keys':train.loc[good,[k for k in keys if k in train]].to_dict('records'),
            'waveforms_sha256':checksum(x[good]),'targets_sha256':checksum(y[good]),'weights_sha256':checksum(weights),
            'target_scale':scale.tolist(),'loss':losses,'channels':x.shape[1],'times':x.shape[2],'outputs':y.shape[1]}
        payload[mode]={'state':state,'manifest':manifest}
    return result,available,payload


def metadata_deltas(train,valid):
    columns=scalar.GROUPS['metadata'];target=centered_target(train,train.rating_arousal.to_numpy())
    weights=1/train.participant_id.map(train.participant_id.value_counts()).to_numpy();weights/=weights.mean();result={}
    for kind in ['ridge','hgb']:
        estimator=Ridge(alpha=100,fit_intercept=False) if kind=='ridge' else HistGradientBoostingRegressor(
            loss='absolute_error',learning_rate=.05,max_iter=150,max_leaf_nodes=7,max_bins=32,min_samples_leaf=40,
            l2_regularization=10,early_stopping=False,random_state=20261109)
        model=make_pipeline(SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True,add_indicator=True),StandardScaler(),estimator)
        key='ridge' if kind=='ridge' else 'histgradientboostingregressor'
        model.fit(train[columns],target,**{key+'__sample_weight':weights});result['metadata_'+kind]=model.predict(valid[columns])
    return result


def assemble(train,valid,deltas,available):
    context=data.fixed.context;hierarchy=context.distribution.previous.hierarchy;n=10
    base=context.median_prior(train,valid,'intended_emotion');known=valid.rating_arousal.iloc[:n].to_numpy()
    mask=hierarchy.style.query_mask(valid,n);cal=context.predict(train,valid)
    zero={'intended_median':base,'population_median':np.full(len(valid),float(train.rating_arousal.median()))}
    prior=hierarchy.fit_prior(train,'latent_0.5')
    for name,delta in {**deltas,**metadata_deltas(train,valid)}.items():
        for blend in [.25,1.]:
            key=f'{name}_b{blend:g}';p=base+blend*delta;zero[key]=np.clip(p,1,9)
            half=np.clip(p[n:]+.5*np.median(known-p[:n]),1,9)[mask]
            h=np.clip(p[n:]+hierarchy.conditional_adjustment(prior,valid,known-p[:n],True),1,9)[mask]
            if name.startswith('eegnet_'):
                present=available[n:][mask];half[~present]=cal['offset_0.5'][~present];h[~present]=cal['hierarchical_style'][~present]
            cal[key+'_half_offset']=half;cal[key+'_hierarchical']=h
    return {'zero':zero,'ten_ratings':cal}


def predict(train,valid,tensors,epochs=EPOCHS,device='cuda'):
    deltas,available,payload=fit_deltas(train,valid,tensors,epochs,device)
    return assemble(train,valid,deltas,available),payload


def development():
    import torch
    assert hashes()==LOADED_HASHES;data.wait_for_caches();frame,verified,tensors=load_data()
    OUT.mkdir(parents=True,exist_ok=True);checkpoints=OUT/'checkpoints';checkpoints.mkdir(exist_ok=True)
    config={'source_hashes':hashes(),'development_ids':32,'development_trials':len(frame),'feature_verification':verified,
        'architecture':'Braindecode EEGNet 8 temporal filters, depth2, 16 separable filters, kernels64/16, dropout0.5; trainable from scratch on six-second organizer-preprocessed EEG waveforms',
        'epochs':EPOCHS,'batch':BATCH,'optimizer':'AdamW lr0.001 weight_decay0.001, participant-balanced SmoothL1 beta0.5, gradient clip1.0',
        'modes':MODES,'targets':'Category/person-centered state residual; uncentered category response residual; state arousal with training-only valence and abs(valence-5) auxiliary losses0.25',
        'normalization':'Per-ID median waveform RMS from available feature-only batches; training statistics after held-ID/video exclusion; offline unlabeled validation-batch alignment',
        'scope':'Cohort4 only; unchanged1427 target rows and first-ten arousal calibration budget; unavailable EEG query rows return the exact context prior',
        'stopping':'Fixed30 epochs, never selected/stopped using outer query labels',
        'batch_norm':'Sequential training-waveform-only global moment recalibration with final weights and dropout disabled, after optimization and before inference; includes between-batch variation',
        'environment':{n:importlib.metadata.version(n) for n in ['torch','braindecode','numpy','scipy','pandas','scikit-learn']},
        'device':torch.cuda.get_device_name(0),'fresh_test_opened':False,
        'fresh_gate':{'minimum_absolute_gain':.01,'minimum_fraction_improved_ids':.6,'require_descriptive_ci_above_zero':True},'large_gain_target_relative':.2}
    (OUT/'study_plan.json').write_text(json.dumps(config,indent=2));frame.to_csv(OUT/'development_trials.csv',index=False);rows=[];records=[]
    for pid in sorted(frame.participant_id.unique()):
        assert hashes()==LOADED_HASHES
        valid=data.fixed.context.chronological(frame.loc[frame.participant_id.eq(pid)]);train=data.fixed.context.strict_training(frame,valid)
        query=valid.iloc[10:].loc[data.fixed.context.distribution.previous.hierarchy.style.query_mask(valid,10)]
        result,payload=predict(train,valid,tensors)
        for mode,item in payload.items():
            path=checkpoints/f'{pid}__{mode}.pt';torch.save(item['state'],path)
            manifest={**item['manifest'],'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            path.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
        for setting,models in result.items():
            table=valid if setting=='zero' else query
            for name,pred in models.items():
                rows.append({'participant_id':pid,'setting':setting,'model':name,'mae':float(np.mean(abs(table.rating_arousal.to_numpy()-pred))),
                             'train_rows':len(train),'query_rows':len(table)})
                for (_,trial),value in zip(table.iterrows(),pred):records.append({'participant_id':pid,'setting':setting,'model':name,
                    'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        pd.DataFrame(rows).to_csv(OUT/'partial_cv.csv',index=False)
        print('Waveform EEGNet development',pid,flush=True)
    assert hashes()==LOADED_HASHES
    scores=pd.DataFrame(rows);scores.to_csv(OUT/'development_cv.csv',index=False);pd.DataFrame(records).to_csv(OUT/'development_predictions.csv',index=False)
    summary=scores.groupby(['setting','model'],as_index=False).mae.mean();summary.to_csv(OUT/'development_summary.csv',index=False)
    (OUT/'development_config.json').write_text(json.dumps(config,indent=2))
    print(summary.sort_values(['setting','mae']).groupby('setting').head(8).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):development()
