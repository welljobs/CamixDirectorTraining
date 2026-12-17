"""Synthetic controls: no face assets, network, or AMI originals needed."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director import shared_asd_v2 as asd, shared_mix_v2 as mix
from camix_director.ami_pretrain_v2 import weak_pass
from camix_director.ami_shared_v2 import speaker_prior
from camix_director.corpus_v2 import load_corpus
from camix_director.decision_v2 import speaker_supported
from camix_director.export_v2 import example_inputs
from camix_director.features_v2 import iter_features,cache_header
from camix_director.model_v2 import FeatureDirector,PolicyConfig
from camix_director.policy_replay_v2 import feature_packet,replay_policy
from camix_director.policy_runtime_v2 import StreamingDirector
from camix_director.stages_api_v2 import make_job,catalogue
from camix_director.stages_v2 import enhance_event
from camix_director.train_v2 import train
from stages_v2_helpers import stage_fixture


def test_shared_waveform_cancels_before_rms_and_missing_input_abstains():
    x=np.ones((2,3,16000),np.float32)*.25
    x[1,0]*=-1
    mask=np.ones((2,3))
    mask[1,2]=0
    pcm,valid=asd.mix_pcm(x,mask)
    assert valid.tolist()==[True,True,False]
    assert np.array_equal(pcm[:,0],[0.,.25,0.])
    x[0,1,0]=np.nan
    with pytest.raises(ValueError):
        asd.mix_pcm(x,mask)


def test_unique_audio_hash_only_once_and_offset_conflict(tmp_path,monkeypatch):
    calls=[]
    def decode(path,offset,ends,config):
        calls.append(path)
        return np.zeros((len(ends),16000)),np.ones(len(ends))
    monkeypatch.setattr(asd,'audio_samples',decode)
    c=dict(audio='one',audio_sha256='a'*64,audio_offset_s=0.)
    asd.mixed_audio(tmp_path,[c,dict(c,audio='copy'),dict(audio=None)],[1.])
    assert calls==[tmp_path/'one']
    with pytest.raises(ValueError,match='Conflicting'):
        asd.mixed_audio(tmp_path,[c,dict(c,audio_offset_s=.1)],[1.])
    with pytest.raises(ValueError,match='required'):
        asd.mixed_audio(tmp_path,[dict(audio=None)],[1.])


def test_shared_clock_never_publishes_future_or_partial_window():
    engine=object.__new__(asd.SharedSpeaker)
    calls=[]
    engine._batch=lambda cams,ends,*a:calls.extend(ends)
    cams=[dict(audio=True,audio_delay_s=.24,video_delay_s=.1),dict(audio=None,video_delay_s=.36)]
    cutoff=np.array([.5,1.35,1.36,1.399,2.,4.36])
    r=engine.extract(cams,cutoff,4.)
    assert np.allclose(calls,[1.,1.,1.64])
    assert np.all(r['available_s']<=cutoff+1e-6)
    with pytest.raises(ValueError,match='clock'):
        engine.extract(cams,cutoff[::-1],4.)


def test_ambiguous_faces_and_long_tracking_holes_discarded():
    b=np.array([45.,50.,70.,85.,.9])
    frames={i:[b] for i in range(0,25,4)}
    frames[12]=[]
    assert len(list(asd.tracks(frames)))==1
    frames[16]=[]
    assert not list(asd.tracks(frames))
    frames[16]=[b,b]
    assert not list(asd.tracks(frames))


def sample():
    t=np.arange(1.,3.,.5)
    m=np.ones((4,2),np.float32)
    x=np.zeros((4,2,16))
    x[:,:,-6:]=[.2,.1,-.2,.3,.95,1.]
    return dict(times=t,visual=x,video_mask=m,audio_rms=m*.03,audio_mask=m.copy(),
                audio_end_s=m*t[:,None],audio_available_s=m*t[:,None])


@pytest.mark.parametrize('field',['audio_mask','audio_rms','audio_end_s','audio_available_s'])
def test_reject_per_camera_audio_leaks(field):
    a=sample()
    mix.validate_shared(a,a['times'][:,None])
    a[field][0,1]=0.
    with pytest.raises(ValueError,match='single shared'):
        mix.validate_shared(a,a['times'][:,None])


def test_reject_future_shared_or_unbacked_scores():
    a=sample()
    with pytest.raises(ValueError,match='timing'):
        mix.validate_shared(a,a['times'][:,None]-.001)
    for i,value in [(-1,0.),(-1,.5),(-2,.4),(-3,np.nan),(-6,13)]:
        a=sample()
        a['visual'][2,1,i]=value
        with pytest.raises(ValueError,match='face'):
            mix.validate_shared(a,a['times'][:,None])


def test_speaker_guard_rejects_ambiguity_silence_and_invalid_sources():
    x=torch.tensor(sample()['visual'][...,-6:]).float()
    v=a=torch.ones((len(x),2))
    rms=torch.ones_like(a)*.01
    choice=torch.ones(len(x),dtype=torch.long)
    x[1:,1,:4]=-2
    x[2,0,5]=0.
    rms[3]=0.
    assert speaker_supported(x,v,a,rms,choice).tolist()==[False,True,False,False]
    assert not speaker_supported(x,v,a*0,rms,choice).any()


def test_disjoint_config_masked_scores_and_gradient():
    cfg=PolicyConfig(visual_dim=22,hidden_dim=16,layers=1,max_cameras=4,shared_mix=True)
    for change in [dict(aligned_mics=True),dict(perception=True,visual_dim=2000),dict(shared_mix=1),
                   dict(visual_dim=6),dict(speaker_prior=[1.,0.,0.,0.,float('nan')])]:
        with pytest.raises(ValueError):
            replace(cfg,**change)
    model=FeatureDirector(cfg).eval()
    args=list(example_inputs(cfg))
    args[0][...,-1]=1.
    model(*args)[1].sum().backward()
    assert model.speaker_encoder.weight.grad.abs().sum()>0
    assert model.speaker_weights.grad.abs().sum()>0
    args[3].zero_()
    a=model(*args)
    args[0][...,-6:]=0.
    assert all(torch.equal(l,r) for l,r in zip(a,model(*args)))


def test_untracked_targets_not_training_loss_but_retained_in_validation():
    n=10
    x=np.zeros((n,4,22),np.float32)
    x[:,:,-6:]=[-2.,-2.,-1.,-1.,.9,1.]
    x[:,0,-6:-2]=.2
    x[0,0,-6:]=0.
    y=np.eye(4)[np.zeros(n,dtype=int)]
    times=1+np.arange(n)/2
    m=np.ones_like(y)
    s=dict(visual=x,weak_speaker=y,times=times,audio_mask=m,video_mask=m,audio_rms=m*.01,
           video_end_s=m*times[:,None],audio_end_s=m*times[:,None])
    prior,audit=speaker_prior([s])
    assert audit['retained']==9 and audit['unverified']==1
    model=FeatureDirector(PolicyConfig(visual_dim=22,hidden_dim=16,layers=1,max_cameras=4,
                                       shared_mix=True,speaker_prior=prior))
    loss,training=weak_pass(model,[s],epoch=1)
    loss.backward()
    assert training['labelled_ticks']==9
    assert weak_pass(model.eval(),[s])[1]['labelled_ticks']==10
    assert y[:,0].sum()==10


def test_shared_cache_training_and_recovery(tmp_path,monkeypatch):
    root,corpus,cfg,_=stage_fixture(tmp_path)
    base_entries=deepcopy(corpus['entries'])
    spec=dict(version=1,assets=asd.ASSETS,fields=list(asd.FIELDS),fps=25,window_s=1.)
    monkeypatch.setattr(mix,'identity',lambda:spec)
    monkeypatch.setattr(mix,'asset_folder',lambda root:root)
    def encode(cameras,t,duration,stop_file=None):
        valid=t>=1.
        return dict(asd=np.zeros((len(t),len(cameras),6),np.float32),valid=valid,
                    rms=.03*valid,end_s=t,available_s=t,elapsed_s=.01)
    fake=SimpleNamespace(root=root,extract=encode)
    out=root/'runs/v2'
    for i,entry in enumerate(corpus['entries']):
        report=enhance_event(root,entry['index'],entry['cache_id'],'auto',out/str(i)/'feature-report.json',
                             backend=fake,shared_mix=True)
        assert report['shared_mix'] and not report['perception'] and report['feature_dim']==22
        assert 'shared_mix' not in cache_header(root,entry['cache_id'])['identity']
        entry['cache_id']=report['cache_id']
    assert all(m['shared_mix'] for m in catalogue(root)['members'])
    mixed=deepcopy(corpus)
    mixed['entries'][0]=base_entries[0]
    with pytest.raises(ValueError,match='Mixed encoder'):
        load_corpus(root,mixed,True)
    with pytest.raises(ValueError,match='shared speaker'):
        train(root,corpus,out/'wrong',replace(cfg,visual_dim=22),epochs=1,allow_synthetic=True)
    cp,_=train(root,corpus,out/'train',replace(cfg,visual_dim=22,shared_mix=True),epochs=1,allow_synthetic=True)
    event=load_corpus(root,corpus,True)[0]
    report=replay_policy(root,cp,event.index,event.cache_id,out/'replay')
    assert report['unverified_program_runs_2s']==1 and report['cut_count']==0
    exercise_scene_replay(root,cp,event,out,monkeypatch)
    actor=StreamingDirector(cp)
    _,arrays=list(iter_features(root,event.cache_id))[1]
    packet=feature_packet(event.index,event.header,arrays,0,'cam_a',4,'gen')
    bad=deepcopy(packet)
    bad['audio_rms'][0]=.4
    with pytest.raises(ValueError,match='single shared'):
        actor.step(bad)
    with torch.no_grad():
        actor.model.switch[-1].bias.fill_(100)
    result=actor.step(packet)
    assert result['reason']=='shared_speaker_unconfirmed' and result['selected_camera']=='cam_a'
    assert result['selected_track_missing'] and not result['execute_allowed']
    packet['generation']='next'
    packet['video_mask'][0]=0
    packet['visual'][0]=[0.]*22
    result=actor.step(packet,backup_camera='cam_b')
    assert result['reason']=='signal_fallback' and result['selected_camera']=='cam_b'
    assert actor.step(dict(packet,generation='operator'),operator_override=True)['selected_camera'] is None


def exercise_scene_replay(root,cp,event,out,monkeypatch):
    # Test with a scripted no-person event, without installing any CV assets.
    from camix_director import scene_probe_v2,scene_guard_v2
    from camix_director.shadow_v2 import packets_from_event,run_shadow
    from camix_director.corrections_v2 import create_correction
    class EmptyProbe:
        spec={'version':'fixture'}
        def __init__(self,root):
            pass
        def observe(self,cams,arrays,delay,stop):
            return [dict(format=scene_probe_v2.FORMAT,cameras={
                c['id']:dict(frame_s=float(arrays['video_end_s'][i,j]),available_s=float(arrays['video_available_s'][i,j]),
                             quality='ok',face=0.,person=0.) for j,c in enumerate(cams)})
                    for i in range(len(arrays['times']))]
    monkeypatch.setattr(scene_probe_v2,'SceneProbe',EmptyProbe)
    monkeypatch.setattr(scene_guard_v2,'identity',lambda:EmptyProbe.spec)
    plan=scene_guard_v2.ScenePlan('cam_b')
    r=replay_policy(root,cp,event.index,event.cache_id,out/'protected',scene_plan=plan)
    assert r['scene_counts']['manual_ticks']==9
    assert r['variant'] is None and r['rough_cut'] is None
    assert r['absolute_abstentions']==9 and r['absolute_ticks']==12 and r['absolute_camera_rate']==.25
    with pytest.raises(ValueError,match='Correction'):
        create_correction(root,event.index,out/'protected/replay-report.json')
    source=root/'data/guarded.jsonl'
    packets_from_event(root,event.index,event.cache_id,source,scene_guard=True)
    with pytest.raises(ValueError):
        run_shadow(root,cp,source,out/'unprotected')
    shadow=run_shadow(root,cp,source,out/'shadow',scene_plan=plan)
    assert shadow['scene_counts']['manual_ticks']==9 and not shadow['execute_allowed']
    assert shadow['scene_guard']==r['scene_guard']
    assert r['rhythm'] is None and shadow['rhythm'] is None
    from camix_director import reaction_v2
    class EmptyMotion:
        def __init__(self,root):
            pass
        def observe(self,cams,arrays,delay,stop):
            return [{} for _ in arrays['times']]
    monkeypatch.setattr(reaction_v2,'ReactionProbe',EmptyMotion)
    replay=replay_policy(root,cp,event.index,event.cache_id,out/'timed',scene_plan=plan,rhythm=True)
    timed=run_shadow(root,cp,source,out/'timed-shadow',scene_plan=plan,rhythm=True)
    assert timed['rhythm']['motion_code'] is None and replay['rhythm']['motion_code']
    assert timed['rhythm']['counts']['ticks']==12
    assert timed['scene_counts']==replay['scene_counts']==r['scene_counts']
    assert replay['rough_cut'] is None and replay['variant'] is None
    with pytest.raises(ValueError,match='scene protection'):
        replay_policy(root,cp,event.index,event.cache_id,out/'no-guard',rhythm=True)


def test_shared_worker_requires_opt_in(tmp_path):
    manager=SimpleNamespace(root=tmp_path)
    index=tmp_path/'runs/v2/index.json'
    index.parent.mkdir(parents=True)
    index.write_text('{}')
    payload=dict(kind='v2_stage_enrich',index=str(index),cache_id='a'*64,shared_mix=True)
    with pytest.raises(ValueError,match='Confirm'):
        make_job(manager,payload,tmp_path/'worker')
    payload['processing_confirmed']=True
    assert '--shared-mix' in make_job(manager,payload,tmp_path/'worker')['args']
    with pytest.raises(ValueError):
        make_job(manager,dict(payload,shared_mix='true'),tmp_path/'worker')
