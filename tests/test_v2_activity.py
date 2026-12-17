"""Activity ranking, continuity, permission and non-regression checks."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director.action_probe_v2 import ActionProbe,detections
from camix_director.action_tracks_v2 import ActionTracks,FIELDS
from camix_director.activity_model_v2 import (ActivityHead,ActivityHistory,fit,load_head,objective,
                                              sequences,targets)
from camix_director.activity_v2 import ActivityReview,EventCoverage,check_cameras
from camix_director.stages_api_v2 import make_job


def body(extra=False,colour=0):
    vector=np.eye(3)[colour]
    return ((.71,.35,.89,.80) if extra else (.08,.28,.53,.88),.91,vector)


def obs(t,*persons):
    return t,list(persons),.25,np.zeros((80,80),np.float32)


def test_vacancy_is_not_identity_and_colour_requires_observed_source():
    tracker=ActionTracks(['A','B'])
    for t in (1.,1.5,2.,2.5):
        x,m,links=tracker.step(t,dict(A=obs(t),B=obs(t,body(colour=1),body(True))))
    assert links['B']==dict(kind='vacancy_context',vacant_camera='A')
    assert m.all() and x[1,6]>0 and x[1,12]==0
    tracker.step(3.,dict(A=obs(3.,body()),B=obs(3.,body(colour=1))))
    for t in (3.5,4.,4.5,5.):
        _,_,links=tracker.step(t,dict(A=obs(t),B=obs(t,body(colour=1),body(True))))
    assert links['B']['kind']=='possible_transfer'
    _,_,links=tracker.step(5.5,dict(A=obs(5.5),B=obs(5.5,body(colour=1),body(True,2))))
    assert links['B']['kind']=='vacancy_context'
    _,_,links=tracker.step(7.5,dict(A=obs(7.5),B=obs(7.5,body(),body(True))))
    assert not links


def test_multiple_empty_seats_and_lost_sources_are_not_matches():
    tr=ActionTracks(['A','B','C'])
    for t in (1.,1.5,2.,2.5):
        _,_,links=tr.step(t,dict(A=obs(t),C=obs(t),B=obs(t,body(),body(True))))
    assert links==dict(B=dict(kind='ambiguous'))
    _,valid,links=tr.step(3.,dict(B=obs(2.5,body(),body(True))))
    assert not valid.any() and not links
    with pytest.raises(ValueError,match='Reversed'):
        tr.step(3.5,dict(B=obs(1.)))


def test_nested_person_detection_not_a_second_body():
    pred=dict(scores=torch.tensor([.95,.8,.7]),labels=torch.tensor([1,1,73]),
              boxes=torch.tensor([[60,60,230,300],[65,70,190,267],[5,30,100,90]]))
    people,prop,_=detections(np.zeros((320,320,3),np.uint8),pred)
    assert len(people)==1 and prop==pytest.approx(.7)


def test_reject_changed_or_unpublished_observation_frame(tmp_path,monkeypatch):
    from camix_director import action_probe_v2
    probe=object.__new__(ActionProbe)
    probe.root=tmp_path
    def decode(path,start,times,size):
        return [],np.ones(1),np.zeros(1)
    monkeypatch.setattr(action_probe_v2,'video_samples',decode)
    cams=[dict(id='c',video='tmp',video_delay_s=.5,video_offset_s=0.)]
    a=dict(times=np.array([2.]),video_end_s=np.array([[1.5]]),video_mask=np.ones((1,1)),video_available_s=np.array([[2.1]]))
    with pytest.raises(ValueError,match='clock'):
        list(probe.observe(cams,a,0.))
    a.update(video_available_s=np.array([[2.]]),video_end_s=np.array([[1.4]]))
    with pytest.raises(ValueError,match='clock'):
        list(probe.observe(cams,a,0.))


def event(cams,w=1.,name='e'):
    return dict(id=name,importance=w,visible_cameras=list(cams),start_s=1.,end_s=3.)


def test_multiple_views_importance_and_missing_labels():
    ids=list('ABC')
    mask=np.ones(3,bool)
    y,w=targets(ids,[event('AB'),event('C',.25)],mask)
    assert y.tolist()==[1.,1.,.25] and w==1.
    assert targets(ids,[],mask)[1]==0
    empty,w=targets(ids,[event('')],mask)
    assert not empty.any() and w==1.
    assert targets(ids,[event('B')],np.array([True,False,True]))[1]==0


def test_model_equivariant_padded_and_valid_cameras_only():
    head=ActivityHead()
    x=torch.randn(2,4,len(FIELDS)*2)
    valid=torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool)
    before=head(x,valid)
    p=[1,2,0,3]
    assert torch.allclose(before[:,p],head(x[:,p],valid[:,p]),atol=1e-6)
    x[~valid]=1234.
    assert torch.allclose(before,head(x,valid))
    assert (before[~valid].sigmoid()<1e-6).all()


def test_future_and_unlabelled_ticks_do_not_leak_into_model_features():
    sample=np.ones((2,len(FIELDS)),np.float32)
    mask=np.ones(2,bool)
    stream=[(i,(sample*i/4,mask,{})) for i in range(4)]
    a=list(sequences(list('AB'),stream,[event('B')]))
    b=list(sequences(list('AB'),stream[:3],[event('A')]))
    assert len(a)==len(b)==2
    for u,v in zip(a,b):
        assert np.allclose(u[0],v[0]) and not np.array_equal(u[2],v[2])
    memory=ActivityHistory()
    memory.step(0.,sample,mask)
    memory.step(.5,sample,~mask)
    assert not memory.step(1.,sample*0,mask).any()
    with pytest.raises(ValueError):
        memory.step(.5,sample,mask)


def test_activity_loss_prefers_all_positive_views_and_ignores_missing_camera():
    z=torch.zeros(1,4,requires_grad=True)
    y=torch.tensor([[1.,1.,0.,0.]])
    objective(z,torch.tensor([[True,True,True,False]]),y,torch.ones(1),torch.tensor(1.)).backward()
    assert z.grad[0,0]<0 and z.grad[0,1]<0 and z.grad[0,2]>0 and z.grad[0,3]==0


def test_real_optimizer_checkpoint_roundtrip_and_no_overwrite(tmp_path):
    rows=[]
    for i in range(40):
        k=i%2
        x=np.zeros((2,len(FIELDS)*2),np.float32)
        x[k,3]=1.
        rows.append((x,np.ones(2,bool),np.eye(2,dtype='float32')[k],1.))
    args=(rows[:32],rows[32:],tmp_path,'synthetic_smoke_only',dict(training_media=[]))
    r=fit(*args,epochs=12)
    head,info=load_head(tmp_path/'activity.pt')
    assert info['execute_allowed'] is False and r['validation']['top1_hits']==8
    assert not head.training
    with pytest.raises(ValueError,match='empty'):
        fit(*args)
    info['execute_allowed']=True
    torch.save(info,tmp_path/'bad.pt')
    with pytest.raises(ValueError,match='matching'):
        load_head(tmp_path/'bad.pt')


def step(review,t,*,score=.95,held=5.,pgm='A',capture=None,**updates):
    ids=list('ABC')
    r=dict(eligible_video=ids,selected_camera=pgm,reason='learned_suggestion',
           scene_states={c:'occupied' for c in ids},scene_intervention=False,rhythm_intervention=False,
           possible_overlap=False,voice_tail=False,rhythm_score=-.2,dynamic_hold_s=2.,decision_time_s=t,
           scene_observations={c:dict(frame_s=t if capture is None else capture) for c in ids},reset_reason=None)
    r.update(updates)
    p=dict(current_program=pgm,event_time_s=t,generation='g',camera_ids=ids,held_seconds=held,
           visual=[[1.],[0.],[0.]])
    x=np.zeros((3,len(FIELDS)),np.float32)
    x[1,3]=score
    return review.apply(p,r,(x,np.ones(3,bool),{}))


def layer(approved='B'):
    return ActivityReview(None,list('ABC'),list(approved),'second_person')


def test_alternative_needs_persistence_and_recomputes_expiry():
    g=layer()
    assert step(g,5.)['selected_camera']=='A'
    assert step(g,5.5)['selected_camera']=='A'
    r=step(g,6.)
    assert r['selected_camera']=='B' and r['valid_until_s']==6.5 and r['selected_track_missing']
    assert r['pre_activity_camera']=='A' and r['activity_intervention'] and not r['execute_allowed']
    assert not step(g,6.5,score=.1)['activity_candidate']


@pytest.mark.parametrize('condition',[
    dict(possible_overlap=True),dict(voice_tail=True),dict(rhythm_score=.3),dict(held=3.),
    dict(scene_intervention=True),dict(rhythm_intervention=True),dict(eligible_video=['A','C']),
    dict(reason='scene_recovery_hold'),dict(held=4.,dynamic_hold_s=5.),
    dict(scene_states={'A':'occupied','B':'uncertain','C':'occupied'})])
def test_never_bypasses_speech_scene_or_timing(condition):
    g=layer()
    for t in (5.,5.5,6.):
        r=step(g,t,**condition)
    assert not r['activity_intervention'] and r['selected_camera']=='A'


@pytest.mark.parametrize('reason,target',[('operator_override',None),('manual_intervention_scene',None),
                                         ('scene_safe_wide','C'),('scene_approved_cover','C'),('learned_suggestion','C')])
def test_actually_selected_recovery_or_manual_output_is_unchanged(reason,target):
    g=layer()
    for t in (5.,5.5,6.):
        r=step(g,t,reason=reason,selected_camera=target)
    assert r['reason']==reason and r['selected_camera']==target


def test_replay_no_implicit_permission_or_duplicate_capture_votes():
    g=layer('C')
    repeated=layer()
    for t in (5.,5.5,6.):
        assert not step(g,t)['activity_intervention']
        assert not step(repeated,t,capture=5.)['activity_intervention']
    for names in ([],['A','A'],['D'],'ABC'):
        with pytest.raises(ValueError):
            check_cameras(names,list('ABC'))


def test_weighted_event_coverage_includes_abstentions_and_source_loss():
    c=EventCoverage([event('AB'),event('C',.5,'detail')])
    c.add(1.,'A',['A','B','C'])
    c.add(1.5,None,[])
    c.add(2.,'C',['C'])
    c.add(2.5,'B',['B'])
    c.add(3.,'A',['A'])
    r=c.report()
    assert r['weighted_tick_rate']==pytest.approx(2.5/6)
    assert r['by_event']['detail']==dict(ticks=4,available=2,hits=1,first_hit_s=1.)


def test_worker_rejects_implicit_processing_or_camera_permissions(tmp_path):
    path=tmp_path/'runs/v2/c.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    def job(payload):
        return make_job(SimpleNamespace(root=tmp_path),payload,tmp_path/'job')['args']
    payload=dict(kind='v2_stage_activity-train',corpus=str(path))
    with pytest.raises(ValueError,match='Confirm'):
        job(payload)
    assert '--confirm-activity' in job(dict(payload,confirm_activity=True))
    p=dict(kind='v2_stage_replay',index=str(path),checkpoint=str(path),cache_id='a'*64,
           scene_guard=True,scene_confirmed=True,rhythm=True,activity_checkpoint=str(path),
           activity_confirmed=True,activity_cameras=['A'])
    assert '--activity-camera=A' in job(p)
    for update in [dict(activity_confirmed=False),dict(rhythm=False),dict(activity_cameras=[]),
                   dict(kind='v2_stage_shadow'),dict(min_probability=.5)]:
        with pytest.raises(ValueError):
            job(dict(p,**update))


def test_temporal_score_cannot_cut_after_visitor_walked_out():
    g=layer()
    g.score=lambda *args:np.array([.01,.99,.01])
    for t in (5.,5.5,6.):
        r=step(g,t,score=0. if t==6. else .9)
    assert r['activity_candidate']=='B' and not r['activity_intervention']
    assert g.counts['blocked_no_current_visitor']==1


def test_insert_ends_on_sustained_absence_only_and_source_must_be_approved():
    for approved in ('AB','B'):
        g=layer(approved)
        for t in (5.,5.5,6.):
            r=step(g,t)
        assert r['selected_camera']=='B'
        for t in (6.5,7.,7.5,8.,8.5,9.,9.5):
            r=step(g,t,pgm='B',held=t-6.,score=.9 if t<=8. else 0.)
            assert r['selected_camera']=='B'
        assert step(g,10.,pgm='B',score=0.,voice_tail=True)['selected_camera']=='B'
        r=step(g,10.5,pgm='B',score=0.)
        if approved=='AB':
            assert r['selected_camera']=='A' and r['reason']=='activity_review_return'
        else:
            assert not r['activity_intervention']


def test_declined_activity_cut_is_not_a_future_return_request():
    g=layer('AB')
    for t in (5.,5.5,6.):
        r=step(g,t)
    assert r['selected_camera']=='B'
    # The operator stays on A, switches to B later for independent reasons.
    step(g,6.5,pgm='A',score=0.)
    for t in (7.,7.5,8.,8.5,9.):
        assert not step(g,t,pgm='B',score=0.)['activity_intervention']


def test_expired_return_reports_manual_review_instead_of_late_cut():
    g=layer('AB')
    for t in (5.,5.5,6.):
        step(g,t)
    queue=[]
    for t in np.arange(6.5,12.,.5):
        r=step(g,t,score=0.,pgm='B',voice_tail=True)
        if r['activity_return_review']:
            queue.append(r['activity_return_review'])
    assert queue==['A'] and g.counts['manual_returns']==1
    assert step(g,12.,pgm='B',score=0.)['selected_camera']=='B'
