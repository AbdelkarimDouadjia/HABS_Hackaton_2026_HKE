"""Input-only extension for the eight missing development-cohort video assets."""
import argparse
from contextlib import contextmanager
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image
import stimulus_visual_features as visual
import stimulus_affect_features as affect

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/development_stimulus_extension'
PROTOCOL=ROOT/'stimulus_development_extension_protocol.json'
MANIFEST=ROOT/'out/dataset_release_20261110/additional_development_stimuli.csv'
OLD_VISUAL=ROOT/'out/cohort4/stimulus_visual'
OLD_AFFECT=ROOT/'out/cohort4/stimulus_affect'


def hashes():
    files=['extend_stimulus_affect_inputs.py','test_stimulus_development_extension.py',
        'out/development_stimulus_extension/unit.log',
        'stimulus_visual_protocol.json','stimulus_affect_protocol.json',
        'out/dataset_release_20261110/additional_development_stimuli.csv',
        'out/dataset_release_20261110/development_cohort_stimulus_coverage.json',
        'out/cohort4/stimulus_visual/features.npz','out/cohort4/stimulus_visual/feature_verification.json',
        'out/cohort4/stimulus_affect/features.npz','out/cohort4/stimulus_affect/feature_verification.json',
        'preflight_stimulus_visual.py']
    inherited={}
    for name in ['stimulus_visual_protocol.json','stimulus_affect_protocol.json']:
        plan=json.loads((ROOT/name).read_text())
        actual={path:visual.sha(ROOT/path) for path in plan['source_hashes']}
        assert actual==plan['source_hashes']
        inherited.update(actual)
    return {**inherited,**{name:visual.sha(ROOT/name) for name in files}}


def old_inputs():
    proof=json.loads((OLD_VISUAL/'feature_verification.json').read_text())
    assert proof['passed'] and proof['features_sha256']==visual.sha(OLD_VISUAL/'features.npz')==affect.VISUAL_SHA
    proof=json.loads((OLD_AFFECT/'feature_verification.json').read_text())
    assert proof['passed'] and proof['features_sha256']==visual.sha(OLD_AFFECT/'features.npz')
    with np.load(OLD_VISUAL/'features.npz',allow_pickle=False) as saved:
        v={name:saved[name].copy() for name in saved.files}
    with np.load(OLD_AFFECT/'features.npz',allow_pickle=False) as saved:
        a={name:saved[name].copy() for name in saved.files}
    np.testing.assert_array_equal(v['video'],a['video'])
    assert len(v['video'])==244
    return v,a


def combine(old_visual,old_affect,names,frames,times):
    names=np.asarray(names)
    np.testing.assert_array_equal(old_visual['video'],old_affect['video'])
    all_names=np.concatenate([old_visual['video'],names])
    if len({str(name).casefold() for name in all_names})!=len(all_names):
        raise ValueError('New and legacy video identities must be distinct')
    if len(names)!=len(frames) or np.asarray(times).shape!=(len(names),5):
        raise ValueError('Aligned new names, five frames and five times required')
    mean,sequence=affect.project(frames,old_affect['axes'])
    return {'video':all_names,'frame_embeddings':np.concatenate([old_visual['frame_embeddings'],frames]),
        'frame_times_s':np.concatenate([old_visual['frame_times_s'],times]),
        'mean':np.concatenate([old_affect['mean'],mean]),'sequence':np.concatenate([old_affect['sequence'],sequence]),
        'axes':old_affect['axes'].copy(),'available':np.ones(len(all_names),dtype=bool)}


def prepare():
    rows=visual.metadata(MANIFEST);v,a=old_inputs()
    assert len(rows)==8 and {row['video'].casefold() for row in rows}.isdisjoint(str(name).casefold() for name in v['video'])
    unit=(OUT/'unit.log').read_text()
    assert 'Ran 2 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
    plan={'source_hashes':hashes(),'dataset_revision':visual.REVISION,'new_assets':8,'total_assets':252,
        'new_bytes':sum(int(row['size_bytes']) for row in rows),
        'purpose':'Complete fixed content inputs for already-allowed C2dev68/C3dev18. No participant outcome tables are read, no model is fitted and no independent confirmation is authorized.',
        'features':'Exact frozen visual encoder/preprocessing,5midpointframes of firstmin(assetduration,10s); same54fixedtextdirections/9contrasts;18summary/45phase. Legacy244rows retained bit-exactly; append8sortedcasefoldnames.',
        'verification':'AllpublishedfullcontainerSHA/size,8cacheSHA,252identity/shape/norm/times/availability; exactlegacy244parity; manual252affectprojections; all8videos/40frames freshaccurate-seek/single-frame replays within1e-5; allmodelparams andsources unchanged.',
        'transient_policy':'Downloadoneasset atatime into verifiedworkspacechild TemporaryDirectory; validatepublishedSHA; removecontainer/frames. Retain feature caches only.',
        'participant_outcome_columns_read':[],'predictive_performance_computed':False,
        'limits':'Assignedfirst10secondvideo prior, unknownplaybackoffset andpretrainingcontentoverlap. C2/C3 remain separate cohorts; no humanoverlap inference or globallynew-person claim. Any performance study needs NEWfrozenprotocol andoriginalverifiedtrialframes;55closed/16protected/14reserved outcomes remain untouched.'}
    with PROTOCOL.open('x') as stream:json.dump(plan,stream,indent=2)
    print('Frozen development stimulus extension',visual.sha(PROTOCOL),'assets',8,'bytes',plan['new_bytes'],flush=True)


def load():
    plan=json.loads(PROTOCOL.read_text());assert plan['source_hashes']==hashes()
    rows=sorted(visual.metadata(MANIFEST),key=lambda row:row['video'].casefold())
    assert len(rows)==plan['new_assets']==8
    return plan,rows


@contextmanager
def transient(row,prefix):
    from huggingface_hub import hf_hub_download
    base=(OUT/'temporary').resolve()
    assert base.is_relative_to(OUT.resolve()) and OUT.resolve().is_relative_to((ROOT/'out').resolve())
    base.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(base).free>int(row['size_bytes'])+100_000_000
    temporary=tempfile.TemporaryDirectory(prefix=prefix,dir=base)
    folder=Path(temporary.name).resolve();assert folder.parent==base
    try:
        path=Path(hf_hub_download('HABSteam/multimodal-eeg-emotion',filename=row['path'],repo_type='dataset',
            revision=visual.REVISION,local_dir=str(folder),token=True)).resolve()
        assert path.is_relative_to(folder)
        assert path.stat().st_size==int(row['size_bytes']) and visual.sha(path)==row['sha256']
        yield path
    finally:
        assert Path(temporary.name).resolve().parent==base and folder.is_relative_to(OUT.resolve())
        temporary.cleanup()


def extract():
    import torch
    from preflight_stimulus_visual import parameter_hashes
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    plan,rows=load();v,a=old_inputs()
    if (OUT/'features.npz').exists():raise FileExistsError('Never overwrite completed input features')
    model,encoder=visual.load_model();before=parameter_hashes(model)
    (OUT/'clips').mkdir(exist_ok=True)
    vectors,times=[],[]
    for i,row in enumerate(rows):
        path=OUT/'clips'/f'{i:02d}.npz'
        expected={'video':row['video'],'published_sha256':row['sha256'],'protocol_sha256':visual.sha(PROTOCOL)}
        if path.exists():
            stamp=json.loads(path.with_suffix('.json').read_text())
            assert all(stamp[k]==value for k,value in expected.items()) and visual.sha(path)==stamp['cache_sha256']
        else:
            with transient(row,'extract_') as clip:
                duration=visual.inspect_duration(clip)
                assert abs(duration-float(row['duration_s']))<=.05
                t=visual.sample_times(duration)
                value=visual.encode(model,visual.decode_frames(clip,t))
                with path.open('xb') as stream:
                    np.savez_compressed(stream,video=np.array(row['video']),frame_embeddings=value,frame_times_s=t,decoded_duration_s=np.array(duration))
            with path.with_suffix('.json').open('x') as stream:json.dump({**expected,'cache_sha256':visual.sha(path)},stream,indent=2)
        with np.load(path,allow_pickle=False) as saved:
            assert saved['video'].item()==row['video']
            vectors.append(saved['frame_embeddings'].copy());times.append(saved['frame_times_s'].copy())
        print('Extended stimulus',i+1,'/8',row['video'],flush=True)
    combined=combine(v,a,[row['video'] for row in rows],np.stack(vectors),np.stack(times))
    assert combined['mean'].shape==(252,18) and combined['sequence'].shape==(252,45)
    assert parameter_hashes(model)==before and plan['source_hashes']==hashes()
    with (OUT/'features.npz').open('xb') as stream:np.savez_compressed(stream,**combined)
    with (OUT/'feature_stamp.json').open('x') as stream:
        json.dump({'protocol_sha256':visual.sha(PROTOCOL),'features_sha256':visual.sha(OUT/'features.npz'),'encoder':encoder},stream,indent=2)


def verify():
    import torch
    from preflight_stimulus_visual import parameter_hashes
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    plan,rows=load();v,a=old_inputs();stamp=json.loads((OUT/'feature_stamp.json').read_text())
    assert stamp['protocol_sha256']==visual.sha(PROTOCOL) and stamp['features_sha256']==visual.sha(OUT/'features.npz')
    with np.load(OUT/'features.npz',allow_pickle=False) as saved:data={name:saved[name].copy() for name in saved.files}
    assert len(set(data['video']))==252 and data['frame_embeddings'].shape==(252,5,512)
    np.testing.assert_array_equal(data['video'][:244],v['video'])
    for name in ['frame_embeddings','frame_times_s']:np.testing.assert_array_equal(data[name][:244],v[name])
    for name in ['mean','sequence']:np.testing.assert_array_equal(data[name][:244],a[name])
    np.testing.assert_array_equal(data['axes'],a['axes'])
    assert data['available'].dtype==bool and data['available'].all()
    np.testing.assert_allclose(np.sqrt(np.square(data['frame_embeddings'].astype(float)).sum(axis=-1)),1,rtol=0,atol=1e-6)
    phase=np.asarray([[[float(vector@axis) for axis in data['axes']] for vector in frames.astype(float)] for frames in data['frame_embeddings']])
    mean=phase.sum(axis=1)/5;sd=np.sqrt(((phase-mean[:,None,:])**2).sum(axis=1)/5)
    np.testing.assert_allclose(data['mean'],np.c_[mean,sd],rtol=0,atol=2e-15)
    np.testing.assert_allclose(data['sequence'],phase.reshape(252,45),rtol=0,atol=2e-15)
    model,encoder=visual.load_model();before=parameter_hashes(model)
    assert encoder==stamp['encoder']
    binary=visual.OUT/'decoder/ffmpeg.exe'
    for i,row in enumerate(rows):
        path=OUT/'clips'/f'{i:02d}.npz';record=json.loads(path.with_suffix('.json').read_text())
        assert record['video']==row['video'] and record['published_sha256']==row['sha256']
        assert record['protocol_sha256']==visual.sha(PROTOCOL) and record['cache_sha256']==visual.sha(path)
        with np.load(path,allow_pickle=False) as saved:
            assert saved['video'].item()==data['video'][244+i]==row['video']
            duration=float(saved['decoded_duration_s']);assert abs(duration-float(row['duration_s']))<=.05
            t=saved['frame_times_s'];values=saved['frame_embeddings']
            np.testing.assert_allclose(t,np.linspace(0,min(duration,10),11)[1::2],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(t,data['frame_times_s'][244+i])
            np.testing.assert_array_equal(values,data['frame_embeddings'][244+i])
        with transient(row,'verify_') as clip:
            for time,value in zip(t,values):
                command=[str(binary.resolve()),'-hide_banner','-loglevel','error','-nostdin','-i',str(clip),
                    '-ss',f'{time:.9f}','-an','-sn','-dn','-frames:v','1','-f','image2pipe','-vcodec','png','-pix_fmt','rgb24','pipe:1']
                decoded=subprocess.run(command,stdin=subprocess.DEVNULL,capture_output=True,timeout=60,check=True)
                with Image.open(io.BytesIO(decoded.stdout)) as image:replay=visual.encode(model,[image.convert('RGB')])[0]
                np.testing.assert_allclose(replay,value,rtol=0,atol=1e-5)
        print('Independently replayed extension',i+1,'/8',flush=True)
    assert parameter_hashes(model)==before and plan['source_hashes']==hashes()
    assert not list((OUT/'temporary').iterdir())
    result={'passed':True,'protocol_sha256':visual.sha(PROTOCOL),'features_sha256':visual.sha(OUT/'features.npz'),
        'legacy244rows_allfields_exactly_retained':True,'new8published_assets_hashverified':True,
        'all252features_identities_shapes_norms_times_availability_and_manual_projections_verified':True,
        'all8newvideos40frames_freshaccurate_seek_singleframe_replay_atol1e_minus5':True,
        'all_encoder_parameters_and_sources_unchanged':True,'participant_outcome_columns_read':[],
        'predictive_performance_computed':False,'raw_footage_or_frames_retained':False}
    with (OUT/'feature_verification.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','extract','verify'],required=True)
    {'prepare':prepare,'extract':extract,'verify':verify}[parser.parse_args().stage]()
