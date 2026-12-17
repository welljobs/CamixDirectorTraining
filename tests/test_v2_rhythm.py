"""Causal hand-offs, abstentions, intervention priority and offline-only review hints."""
from types import SimpleNamespace

import numpy as np
import pytest

from camix_director.ami_rhythm_v2 import turns,matched_turns
from camix_director.reaction_v2 import motion_amplitude,ReactionProbe
from camix_director.rhythm_v2 import InterviewRhythm,optional_rhythm
from camix_director.stages_api_v2 import make_job


def tick(t,scores=(-2.,.5,-2.),current='A',target='B',held=5.,reason='learned_suggestion',pace=0.,
         generation='test',video=None,audio=None):
    ids=list('ABC')
    p=dict(event_time_s=t,generation=generation,camera_ids=ids,current_program=current,held_seconds=held,
           style_features=[pace,0.,0.],audio_rms=[.1]*3,
           visual=[[s,s,s,s,1.,1.] if s is not None else [0.]*6 for s in scores],
           video_end_s=[t if video is None else video]*3,audio_end_s=[t if audio is None else audio]*3)
    r=dict(reason=reason,reset_reason=None,selected_camera=target,decision_time_s=t,
           valid_until_s=None if target is None else t+.5,eligible_audio=ids.copy(),eligible_video=ids.copy(),
           scene_states={c:'occupied' for c in ids},
           scene_observations={c:dict(person=.9,face=.9,frame_s=p['video_end_s'][i]) for i,c in enumerate(ids)})
    return p,r


def test_brief_and_sustained_challenges_do_not_queue_a_future_cut():
    g=InterviewRhythm()
    r=g.apply(*tick(5.))
    assert r['reason']=='rhythm_brief' and r['rhythm_review'] and r['pre_rhythm_camera']=='B'
    assert r['selected_camera']=='A' and not r['execute_allowed']
    r=g.apply(*tick(5.5,(-2.,-2.,-2.),target='A'))
    assert r['selected_camera']=='A' and not r['rhythm_intervention']
    assert g.apply(*tick(6.))['selected_camera']=='A'
    assert g.apply(*tick(6.5,video=6.48))['selected_camera']=='B'
    assert g.counts['held_episodes']==2


@pytest.mark.parametrize('modified',[dict(video=5.),dict(audio=5.),dict(generation='new')])
def test_repeated_capture_or_new_generation_is_not_a_second_vote(modified):
    g=InterviewRhythm()
    g.apply(*tick(5.))
    r=g.apply(*tick(5.5,**modified))
    assert r['leader_support_s']==0 and r['selected_camera']=='A'
    assert g.apply(*tick(7.))['selected_camera']=='A'


def test_leading_with_a_negative_score_is_not_positive_speech():
    g=InterviewRhythm()
    g.apply(*tick(5.,(-2.,-.25,-2.)))
    r=g.apply(*tick(5.5))
    assert r['leader_support_s']==.5 and r['positive_support_s']==0
    assert r['reason']=='rhythm_brief'
    assert g.apply(*tick(6.))['selected_camera']=='B'


def test_handoff_tail_and_fast_entry():
    g=InterviewRhythm()
    g.apply(*tick(4.,(1.,-2.,-2.),target='A'))
    assert g.apply(*tick(4.5))['reason']=='rhythm_tail'
    # Neither the original voice nor another plausible rival is active.
    g=InterviewRhythm()
    g.apply(*tick(4.,(1.,-2.,-2.),target='A'))
    g.apply(*tick(4.5,(-2.,-2.,-2.),target='A'))
    r=g.apply(*tick(5.))
    assert r['clean_handoff'] and r['selected_camera']=='B' and not r['leader_support_s']
    assert InterviewRhythm().apply(*tick(5.,(-2.,2.,-.1)))['selected_camera']=='B'


def test_competing_voices_need_a_persistent_clear_lead():
    g=InterviewRhythm()
    for t in (5.,5.5,6.):
        r=g.apply(*tick(t,(.2,1.8,-2.)))
        assert r['possible_overlap'] and r['reason']=='rhythm_overlap'
    assert g.apply(*tick(6.5,(.2,1.8,-2.)))['selected_camera']=='B'
    assert g.apply(*tick(7.,(.8,1.,-2.)))['reason']=='rhythm_overlap'


def test_only_actual_program_changes_enable_return_brake():
    g=InterviewRhythm()
    assert g.apply(*tick(5.,(-2.,2.,-2.)))['selected_camera']=='B'
    # The shadow operator ignores the suggestion, so it is not an actual switch.
    assert g.apply(*tick(5.5,(-2.,2.,-2.)))['selected_camera']=='B'
    assert not g.cuts
    for t in (6.,7.,8.,9.):
        r=g.apply(*tick(t,(2.,-2.,-2.),current='B',target='A',held=t-6.))
        assert r['reason']=='rhythm_return'
    assert g.apply(*tick(9.5,(2.,-2.,-2.),current='B',target='A',held=3.5))['selected_camera']=='A'


def test_pace_and_repeated_switches_never_undercut_operator_floor():
    slow=InterviewRhythm().apply(*tick(5.,held=2.25,pace=-1.))
    fast=InterviewRhythm().apply(*tick(5.,held=2.25,pace=1.))
    assert slow['dynamic_hold_s']>fast['dynamic_hold_s']
    assert InterviewRhythm(min_hold=6.).apply(*tick(5.,(-1.,2.,-2.),pace=1.))['reason']=='rhythm_pace'
    g=InterviewRhythm()
    for i,c in enumerate('ABCA'):
        r=g.apply(*tick(5.+i,current=c,target=c,held=.5))
    assert r['dynamic_hold_s']==3.


@pytest.mark.parametrize('state',['likely_departed','likely_empty','unusable','recovering','uncertain'])
def test_ordinary_looking_emergency_outranks_rhythm(state):
    g=InterviewRhythm()
    p,r=tick(5.,held=0.)
    r['scene_states']['A']=state
    assert g.apply(p,r)['selected_camera']=='B' and not r['rhythm_intervention']


def test_operator_override_and_fallback_have_priority():
    g=InterviewRhythm()
    g.apply(*tick(5.))
    r=g.apply(*tick(5.25,target=None,reason='operator_override'))
    assert r['selected_camera'] is None and r['valid_until_s'] is None
    assert g.apply(*tick(5.5))['selected_camera']=='A'
    for reason in ('scene_approved_cover','scene_safe_wide'):
        r=g.apply(*tick(6.,held=0.,reason=reason))
        assert r['selected_camera']=='B' and r['reason']==reason
    assert g.apply(*tick(6.5,target=None,reason='manual_intervention_scene'))['selected_camera'] is None


def test_held_program_expiry_and_missing_audio():
    g=InterviewRhythm()
    p,r=tick(5.,(None,1.8,-2.))
    r['eligible_audio'].remove('B')
    r['scene_observations']['A']['frame_s']=4.25
    g.apply(p,r)
    assert r['reason']=='rhythm_unconfirmed' and r['selected_track_missing']
    assert r['valid_until_s']==5.25


def test_no_automatic_reaction_and_review_cooldown():
    g=InterviewRhythm()
    def read(t,scores=(1.,-2.,-2.)):
        p,r=tick(t,scores,target='A')
        g.apply(p,r,{'B':.2})
        assert r['selected_camera']=='A' and not r['execute_allowed']
        return r['reaction_cue']
    g.apply(*tick(5.,(1.,-2.,-2.),target='A'))
    assert read(5.5)['kind']=='possible_head_response'
    assert not read(6.)
    assert read(8.,(.2,-2.,1.))['kind']=='head_motion_only'
    assert not read(10.,(.2,1.,-2.))


def test_sustained_uncertainty_is_reviewed_once_without_cut():
    g=InterviewRhythm()
    rows=[g.apply(*tick(t,(-2.,-2.,-2.),target='A')) for t in range(5,12)]
    assert sum(r['unsupported_hold'] for r in rows)==1 and all(r['selected_camera']=='A' for r in rows)


def test_motion_rejects_translation_dropped_frames_and_duplicate_capture():
    def window(v):
        return [(i/8,50.,70.+d*20.,20.,0.,.6+d*v) for i,d in enumerate([0.,.03,.09,.1,.08,.04,0.])]
    assert motion_amplitude(window(1.))==.1
    assert motion_amplitude(window(0.))==0.
    bad=window(1.)
    bad[3]=bad[2]
    assert motion_amplitude(bad) is None
    bad[3]=None
    assert motion_amplitude(bad) is None


def test_motion_ends_at_cached_frame_and_never_before_valid_source(tmp_path,monkeypatch):
    from camix_director import reaction_v2
    probe=object.__new__(ReactionProbe)
    probe.root=tmp_path
    seen=[]
    def samples(path,start,times,size):
        seen.extend(start+times)
        return list(times),np.ones(len(times)),np.zeros(len(times))
    monkeypatch.setattr(reaction_v2,'video_samples',samples)
    probe.point=lambda img,end:(end,50.,70.,20.,0.,.6)
    cams=[dict(id='A',video='f.mp4',video_offset_s=5.,video_delay_s=.25)]
    a=dict(times=np.array([.5,1.5]),video_end_s=np.array([[.25],[1.25]]),video_mask=np.ones((2,1)))
    assert probe.observe(cams,a,0.)==[{},dict(A=0.)]
    assert min(seen)==5.5 and max(seen)==6.25
    a['video_end_s'][1,0]=1.3
    with pytest.raises(ValueError,match='cached video'):
        probe.observe(cams,a,0.)


def test_weak_run_scoring_separates_starts_misses_and_late_acquisition():
    rows=[dict(clip='c',initial='A',weak_speaker=s,time_s=i/2,pgm='A',actual=c)
          for i,(s,c) in enumerate([('B','A'),('B','B'),('','A'),('B','A'),('A','A')])]
    segments=list(turns(rows))
    assert len(segments)==3 and segments[0]['acquired'] and segments[0]['delay_or_miss_s']==.5
    assert not segments[1]['covered'] and segments[1]['delay_or_miss_s']==.5
    assert segments[2]['already'] and not segments[2]['acquired']
    changed=[dict(segments[0],covered=False),dict(segments[1],covered=True),segments[2]]
    result=matched_turns(segments,changed)['short']
    assert result['gained']==1 and result['lost']==1
    with pytest.raises(ValueError):
        matched_turns(segments,segments[::-1])


def test_rhythm_requires_guard_and_explicit_worker_request(tmp_path):
    manager=SimpleNamespace(root=tmp_path)
    path=tmp_path/'runs/v2/index.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    payload=dict(kind='v2_stage_replay',index=str(path),checkpoint=str(path),cache_id='a'*64,
                 scene_guard=True,scene_confirmed=True,rhythm=True)
    args=make_job(manager,payload,tmp_path/'job')['args']
    assert '--rhythm' in args
    for update in (dict(scene_guard=False),dict(rhythm=1),dict(kind='v2_stage_packets')):
        with pytest.raises(ValueError):
            make_job(manager,dict(payload,**update),tmp_path/'job')
    with pytest.raises(ValueError):
        optional_rhythm(True,None,None)
