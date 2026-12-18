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
           rhythm_score=1.,positive_support_s=0.,dynamic_hold_s=2.,reaction_cue=None)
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
    for update in (dict(narrative_confirmed=False),dict(activity_cameras=[]),dict(rhythm=False),
                   dict(min_probability=.1)):
        with pytest.raises(ValueError):
            make_job(manager,dict(payload,**update),tmp_path/'job')
    trained=make_job(manager,dict(kind='v2_stage_narrative-train',corpus=str(path),
                                  confirm_narrative=True),tmp_path/'train')['args']
    assert 'narrative-train' in trained and '--confirm-narrative' in trained
