"""P4.3 causal context, matched training control, permission and no-decision boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director.episode_model_v2 import EpisodeAudit, EpisodeHead, fit, masked, train_reviewed
from camix_director.episode_v2 import AGES, BIN, EVENTS, WIDTH, EpisodeMemory
from camix_director.narrative_model_v2 import SIZE, ROLES
from camix_director.narrative_speech_v2 import SPEECH
from camix_director.stages_api_v2 import catalogue, make_job


def step(memory,t,kind=None,*,end=None,valid=(True,True),visitor=None,prop=0.,topic=False):
    state = np.zeros((2,SIZE),np.float32)
    state[:,0] = .5
    state[:,10] = prop
    if visitor is not None:
        state[visitor,3] = state[visitor,6] = 1.
    cue = np.zeros(len(SPEECH),np.float32)
    if kind:
        cue[0] = 1.
        cue[SPEECH.index(kind)] = .8
        if topic:
            cue[1:3] = 1.
    vector,info = memory.step(float(t),state,np.array(valid),cue,t-.5 if end is None else end)
    return vector[:,SIZE:].reshape(2,len(AGES),BIN),info


def test_episode_bounded_over_90_seconds_and_only_uses_past_evidence():
    m = EpisodeMemory()
    early = []
    for i in range(240):
        t = 4.5+i*.5
        bank,r = step(m,t,'question' if not i else None)
        if i<20:
            early.append(bank)
        if t==50.5:
            assert bank[0,3,-len(EVENTS)]==1
        assert r['episode_span_s']<=90. and len(m.samples)<=46
    assert bank[:,:,0].all() and not bank[:,:,-len(EVENTS):].any()
    assert not r['question_pending']
    prefix = EpisodeMemory()
    for i,expected in enumerate(early):
        actual,_ = step(prefix,4.5+i*.5,'question' if not i else None)
        assert np.array_equal(actual,expected)


def test_publication_dedup_and_nonoverlap_for_question_reply():
    m = EpisodeMemory()
    assert step(m,4.5,'question')[1]['episode_event']=='question'
    assert not step(m,5.,'question',end=4.)[1]['episode_event']
    step(m,5.5)
    step(m,6.)
    assert not step(m,6.5,'response')[1]['episode_event']
    for t in [7.5,8.5,9.5]:
        step(m,t)
    info = step(m,10.5,'response')[1]
    assert info['episode_event']=='reply_candidate' and info['episode_anchor_s']==4.
    assert not info['question_pending']
    assert not step(m,11.,'response',end=10.)[1]['episode_event']
    with pytest.raises(ValueError,match='window'):
        step(m,11.5,'question',end=12.)


def test_topic_and_clock_breaks_clear_links_even_across_camera_cuts():
    m = EpisodeMemory()
    step(m,4.5,'question')
    step(m,5.5)
    bank,info = step(m,6.5,'transition',topic=True)
    assert info['episode_event']=='topic' and not info['question_pending']
    assert not bank[:,:,0].any() and not bank[:,:,-len(EVENTS)].any()
    step(m,7.5)
    step(m,8.5,'question')
    bank,info = step(m,15.,'response',end=14.)
    assert not bank.any() and not info['episode_event']
    with pytest.raises(ValueError,match='clock'):
        step(m,15.)


@pytest.mark.parametrize('second,drop,expected',[(0,False,'detail_candidate'),(1,False,None),(0,True,None)])
def test_show_detail_needs_same_uninterrupted_view(second,drop,expected):
    m = EpisodeMemory()
    assert step(m,4.5,'show',visitor=0)[1]['episode_event']=='show'
    for n in range(1,6):
        step(m,4.5+n,valid=(not (drop and n==3),True),visitor=0)
    bank,info = step(m,10.5,'detail',visitor=second)
    assert info['episode_event']==expected
    if drop:
        assert bank[0,0,0] and bank[0,0,1]==.5


def test_camera_loss_resets_only_local_samples_static_props_are_not_a_show():
    m = EpisodeMemory()
    for i in range(12):
        step(m,i+.5,prop=.9)
    bank,info = step(m,12.5,'show',prop=.9)
    assert not info['episode_event'] and bank[:,1,0].all()
    step(m,13.5,valid=(False,True))
    bank,_ = step(m,14.5)
    assert not bank[0].any() and bank[1,:,0].any()
    m = EpisodeMemory()
    for i in range(12):
        step(m,i+.5,prop=.9 if i>=8 else 0.)
    assert step(m,12.5,'show',prop=.9)[1]['episode_event']=='show'


def test_episode_model_slot_equivariance_and_history_ablation():
    x = torch.randn(3,4,WIDTH)
    valid = torch.tensor([[True,True,True,False]]*3)
    roles = torch.tensor([True,True,False,False])
    head = EpisodeHead().eval()
    perm = [3,0,2,1]
    out = head(x,valid,roles)
    x[~valid] = -123.
    assert torch.allclose(out[:,perm],head(x[:,perm],valid[:,perm],roles),atol=1e-6)
    assert (out[~valid]<-1000).all() and (out[...,2:]<-1000).all()
    bands = torch.ones(len(AGES),dtype=torch.bool)
    assert not masked(x,bands,'no_far')[...,SIZE+2*BIN:].any()
    assert not masked(x,bands,'short_only')[...,SIZE:].any()
    assert not masked(x,bands,'no_events')[...,SIZE:].reshape(3,4,4,BIN)[...,-len(EVENTS):].any()
    assert torch.equal(masked(x,~bands,'full'),masked(x,bands,'short_only'))


def examples():
    rows = []
    for i in range(20):
        vector = np.zeros((2,WIDTH),np.float32)
        vector[:,SIZE] = 1.
        y = np.zeros((2,len(ROLES)),bool)
        y[i%2,i%2] = True
        rows.append((vector,np.ones(2,bool),y))
    return dict(train=rows,validation=rows[::-1])


def test_train_control_checkpoint_and_no_permission_fallback(tmp_path):
    args = examples(),tmp_path,'synthetic_smoke_only',dict(training_media=['a'*64])
    report = fit(*args,epochs=2)
    assert report['bands']==[True,False,False,False]
    assert report['paired_over_18s']==dict(ticks=0,gains=0,losses=0)
    assert 'no_long_examples' in report['comparison']['blockers']
    assert report['validation']['short_only']['ticks']==report['validation']['full']['ticks']==20
    assert not report['execute_allowed']
    with pytest.raises(ValueError,match='empty'):
        fit(*args)
    path = tmp_path/'episode.pt'
    m = dict(source='synthetic',split='validation',cameras=[dict(video_sha256='b'*64,audio_sha256=None)])
    audit = EpisodeAudit(path,'en',m)
    vector,valid,_ = examples()['train'][0]
    result = audit.predict(vector,valid,list('AB'),set('AB'))
    denied = set('AB')-{result['future_view']}
    assert not audit.predict(vector,valid,list('AB'),denied)
    assert not audit.predict(vector,~valid,list('AB'),set('AB'))
    assert audit.report()['scored_ticks']==1
    with pytest.raises(ValueError,match='language'):
        EpisodeAudit(path,'zh',m)
    with pytest.raises(ValueError,match='Synthetic'):
        EpisodeAudit(path,'en',dict(m,source='real'))
    with pytest.raises(ValueError,match='training source'):
        EpisodeAudit(path,'en',dict(m,cameras=[dict(audio_sha256='a'*64,video_sha256=None)]))
    cp = torch.load(path,weights_only=True)
    cp['execute_allowed'] = True
    torch.save(cp,path)
    with pytest.raises(ValueError,match='Incompatible'):
        EpisodeAudit(path,'en',m)
    with pytest.raises(ValueError,match='changed'):
        audit.report()


def test_episode_stop_sealed_and_stage_permissions(tmp_path):
    root = tmp_path/'runs/v2'
    root.mkdir(parents=True)
    marker = root/'stop'
    marker.touch()
    with pytest.raises(InterruptedError):
        fit(examples(),root/'training','synthetic_smoke_only',dict(training_media=['a'*64]),stop_file=marker)
    assert not catalogue(tmp_path)['episodes']
    (root/'index.json').write_text('{"document":{"manifest":{"split":"test"}}}')
    path = root/'corpus.json'
    path.write_text('{"entries":[{"index":"runs/v2/index.json"}]}')
    with pytest.raises(ValueError,match='sealed'):
        train_reviewed(tmp_path,path,root/'new')
    def job(**payload):
        return make_job(SimpleNamespace(root=tmp_path),payload,tmp_path/'job')['args']
    p = dict(kind='v2_stage_episode-train',corpus=str(path))
    with pytest.raises(ValueError,match='Confirm'):
        job(**p)
    args = job(**p,confirm_narrative=True)
    assert 'episode-train' in args and args[args.index('--epochs')+1]=='50'
    for command in ('replay','shadow','train'):
        with pytest.raises(ValueError,match='Confirm P4'):
            job(kind='v2_stage_'+command,episode_checkpoint=str(path))


def test_replay_forecast_scoring_counts_abstentions_once_and_excludes_gaps():
    from camix_director.ami_narrative_v2 import forecast_diagnostic
    windows = {'c':[(1.,3.,'AB'),(3.,4.,'')]}
    labels = {('c',t):'B' for t in (2.,3.,4.)}
    rows = [dict(clip='c',time_s=t) for t in (0.,1.,2.)]
    rows[0].update(future_view='A',future_role='action',future_time_s=2.)
    r = forecast_diagnostic(rows*4,labels,windows,2.)
    assert r==dict(unique_ticks=3,labelled=2,scored=1,abstained=1,joint_hits=1)
    with pytest.raises(ValueError,match='starting cameras'):
        forecast_diagnostic(rows+[dict(rows[0],future_view='B')],labels,windows,2.)
