"""P4 continuity review stays causal, offline, and downstream from P2."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director.action_tracks_v2 import FIELDS
from camix_director.narrative_model_v2 import ROLES, SIZE, StoryMemory, ablate
from camix_director.narrative_speech_v2 import LATENCY, PROMPTS, SPEECH, SpeechClock
from camix_director.narrative_v2 import NarrativeReview
from camix_director.stages_api_v2 import make_job


class FixedStory(torch.nn.Module):
    def forward(self,x,valid,roles):
        out=torch.full((*x.shape[:-1],len(ROLES)),-8.,dtype=x.dtype)
        # The present PGM is the strongest action/detail candidate.  P4 may
        # only hold an already proposed ordinary cut; it never picks a view.
        out[...,0,ROLES.index('action')]=4.
        return out


def packet():
    ids=['A','B']
    p=dict(camera_ids=ids,generation='g',event_time_s=6.,current_program='A',held_seconds=3.,
           visual=np.ones((2,6),np.float32))
    r=dict(decision_time_s=6.5,selected_camera='B',reason='learned_suggestion',reset_reason=None,
           eligible_video=ids,eligible_audio=ids,scene_states=dict.fromkeys(ids,'occupied'),
           scene_observations={c:dict(frame_s=6.5) for c in ids},scene_intervention=False,
           rhythm_intervention=False,clean_handoff=False,possible_overlap=False,rhythm_leader='B',
           rhythm_score=1.,positive_support_s=0.,dynamic_hold_s=2.,reaction_cue=None,
           activity_source='B',activity_return_ready=True)
    body=np.zeros((2,len(FIELDS)),np.float32)
    body[:,3]=.5
    body[:,6]=.6
    return p,r,(body,np.ones(2,bool),{})


def cue():
    value=np.zeros(len(SPEECH),np.float32)
    value[0]=1.
    value[3+list(PROMPTS).index('show')]=.9
    return value


def test_story_memory_and_history_ablation_have_no_future_state():
    memory=StoryMemory()
    body=np.zeros((2,len(FIELDS)),np.float32)
    asd=np.zeros((2,6),np.float32)
    spoken=np.zeros(len(SPEECH),np.float32)
    first=memory.step(1.,body,asd,spoken,np.ones(2,bool))
    second=memory.step(1.5,body+.2,asd,spoken,np.ones(2,bool))
    assert first.shape==(2,SIZE) and second.shape==(2,SIZE)
    no_history=ablate(torch.from_numpy(second),'no_history').reshape(2,3,-1)
    assert torch.equal(no_history[:,0],no_history[:,1])
    assert torch.equal(no_history[:,0],no_history[:,2])
    with pytest.raises(ValueError,match='Reversed'):
        memory.step(1.5,body,asd,spoken,np.ones(2,bool))


def test_speech_clock_publishes_only_completed_trailing_audio_windows():
    vector=np.array([1.,0.],np.float32)
    probe=SimpleNamespace(read=lambda cameras,end:vector,
                          anchors=np.tile(np.array([[[1.,0.],[0.,1.]]],np.float32),(len(PROMPTS),1,1)))
    clock=SpeechClock(probe,[dict(audio='mix.wav',audio_delay_s=0.,video_delay_s=0.)])
    value,end=clock.step(6.5,60.,6.5,True)
    assert end==6. and value[0]==1.
    assert end+clock.lag+LATENCY<=6.5
    # The same published window is reused without an additional speech read.
    again,same=clock.step(7.,60.,7.,True)
    assert same==end and np.array_equal(again,value)


def test_p4_can_delay_only_the_remaining_ordinary_p2_suggestion():
    p,r,sample=packet()
    review=NarrativeReview(FixedStory(),[True]*len(ROLES),p['camera_ids'],p['camera_ids'])
    review.apply(p,r,sample,cue(),6.)
    assert r['reason']=='narrative_hold' and r['selected_camera']=='A'
    assert r['narrative']['held'] and r['narrative']['before']=='B'
    # An approved P2 activity choice is already final for this tick; P4 cannot
    # replace or defer it, regardless of its own score.
    p,r,sample=packet()
    r['reason']='activity_review_cut'
    review=NarrativeReview(FixedStory(),[True]*len(ROLES),p['camera_ids'],p['camera_ids'])
    review.apply(p,r,sample,cue(),6.)
    assert r['reason']=='activity_review_cut' and r['selected_camera']=='B'
    assert not r['narrative']['held']


@pytest.mark.parametrize('source,ready',[(None,False),('C',True),('B',False)])
def test_hold_requires_observed_insert_and_exact_approved_return(source,ready):
    p,r,sample=packet()
    r.update(activity_source=source,activity_return_ready=ready)
    review=NarrativeReview(FixedStory(),[True]*len(ROLES),p['camera_ids'],p['camera_ids'])
    review.apply(p,r,sample,cue(),6.)
    assert r['selected_camera']=='B' and r['narrative']['blocked_reason']


def test_p4_hold_preserves_p2_return_until_actual_camera_change():
    from camix_director.activity_v2 import ActivityReview
    ids=['A','B']
    p2=ActivityReview(None,ids,ids,'second_person')
    p4=NarrativeReview(FixedStory(),[True]*len(ROLES),ids,ids)
    def tick(t,pgm,target,visitor,score=-.1):
        p,r,sample=packet()
        p.update(current_program=pgm,event_time_s=t,held_seconds=5.)
        r.update(decision_time_s=t+.5,selected_camera=target,voice_tail=False,rhythm_score=score,
                 scene_observations={c:dict(frame_s=t+.5) for c in ids})
        sample[0][:,3]=[visitor,0.]
        p2.apply(p,r,sample)
        p4.apply(p,r,sample,cue(),t)
        return r
    for t in (4.5,5.,5.5):
        r=tick(t,'B','B',.95)
    assert r['reason']=='activity_review_cut'
    assert tick(6.,'A','B',.95,1.)['reason']=='narrative_hold'
    for t in (6.5,7.,7.5,8.):
        r=tick(t,'A','A',0.)
    assert r['reason']=='activity_review_return' and r['selected_camera']=='B'
    assert tick(8.5,'B','B',0.)['activity_source'] is None
    assert tick(9.,'A','A',0.)['activity_source'] is None


def test_high_return_score_cannot_change_a_narrative_decision():
    calls=[]
    def predict(state,valid,current):
        calls.append(current)
        return dict(remaining_s=.1,within_2s={'return':1.})
    results=[]
    for timing in (None,SimpleNamespace(predict=predict)):
        p,r,sample=packet()
        review=NarrativeReview(FixedStory(),[True]*len(ROLES),p['camera_ids'],['A'],timing=timing)
        review.apply(p,r,sample,cue(),6.)
        if timing:
            assert r['narrative'].pop('timing')['remaining_s']==.1
        results.append(r)
    assert results[0]==results[1] and calls==[0]


def test_episode_forecast_is_read_only_with_no_tail_prediction_or_cross_generation_link():
    def predict(vector,valid,ids,approved):
        return dict(future_view='B',future_role='subject',future_score=1.)
    model=SimpleNamespace(info={'horizon_s':2.},predict=predict)
    story=NarrativeReview(FixedStory(),[True]*len(ROLES),list('AB'),list('AB'),episode=model)
    p,r,sample=packet()
    story.apply(p,r,sample,cue(),6.,duration=10.)
    assert r['narrative']['future_view']=='B' and r['narrative']['future_time_s']==8.5
    assert r['selected_camera']=='A' and r['reason']=='narrative_hold'
    assert r['narrative']['show_pending'] and not r['execute_allowed']
    for i in range(1,4):
        p,r,sample=packet()
        p.update(event_time_s=6.+i*.5,current_program='B',generation='g' if i<3 else 'new')
        r['decision_time_s']=p['event_time_s']+.5
        r['scene_observations']={c:dict(frame_s=r['decision_time_s']) for c in p['camera_ids']}
        story.apply(p,r,sample,np.zeros_like(cue()),0.,duration=9.)
        assert 'future_view' not in r['narrative']
        assert r['narrative']['show_pending']==(i<3)


def test_paired_diagnostic_does_not_hide_a_losing_start_or_duplicate_evidence():
    from camix_director.ami_narrative_v2 import paired_diagnostic
    stats=dict(unsafe_cuts=0,manual_ticks=0,mean_rapid_returns=0,vacant_ticks=0)
    rows=[dict(clip='same',time_s=1.,initial=c,p2=old,actual=new,weak_speaker='A',
               activity_target='B',held=True,changed=1) for c,old,new in [('A','A','B'),('B','B','A')]]
    report=paired_diagnostic(rows,dict(stats,unsafe_cuts=1),stats,[],[])
    assert report['unique_held']==report['unique_changed']==1
    assert not report['non_regression']
    assert set(report['regressions'])=={'speaker_delta','activity_delta','unsafe_cuts'}


def test_stage_requires_explicit_p2_plus_p4_permission(tmp_path):
    path=tmp_path/'runs/v2/input.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    manager=SimpleNamespace(root=tmp_path)
    payload=dict(kind='v2_stage_replay',index=str(path),checkpoint=str(path),cache_id='a'*64,
                 scene_guard=True,scene_confirmed=True,rhythm=True,min_probability=0.,
                 activity_checkpoint=str(path),activity_cameras=['A'],activity_confirmed=True,
                 narrative_checkpoint=str(path),narrative_cameras=['A'],narrative_confirmed=True)
    args=make_job(manager,payload,tmp_path/'job')['args']
    assert '--narrative-checkpoint' in args and '--narrative-camera=A' in args
    assert args.count('--confirm-narrative')==1
    args=make_job(manager,dict(payload,timing_checkpoint=str(path)),tmp_path/'job')['args']
    assert '--timing-checkpoint' in args and args.count('--confirm-narrative')==1
    args=make_job(manager,dict(payload,episode_checkpoint=str(path)),tmp_path/'job')['args']
    assert '--episode-checkpoint' in args and args.count('--confirm-narrative')==1
    for update in (dict(narrative_confirmed=False),dict(activity_cameras=[]),dict(rhythm=False),
                   dict(min_probability=.1)):
        with pytest.raises(ValueError):
            make_job(manager,dict(payload,**update),tmp_path/'job')
    trained=make_job(manager,dict(kind='v2_stage_narrative-train',corpus=str(path),
                                  confirm_narrative=True),tmp_path/'train')['args']
    assert 'narrative-train' in trained and '--confirm-narrative' in trained
