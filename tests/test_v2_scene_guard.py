"""No external media, face model, or human annotation required for these fault fixtures."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from camix_director.scene_guard_v2 import (SceneGuard, ScenePlan, GuardedDirector,
                                           validate_scene, MANUAL)
from camix_director.scene_probe_v2 import FORMAT, inspect_frame, SceneProbe
from camix_director.stages_api_v2 import make_job
from camix_director import scene_probe_v2

IDS=['a','wide','cover']


def frame(t,current='a',target='a',people=(.9,.9,.9),faces=(.9,.9,.9),held=4.,generation='g'):
    packet=dict(event_time_s=t,clock={'delay_s':0.},camera_ids=IDS.copy(),generation=generation,
                current_program=current,held_seconds=held,video_mask=[1]*3,
                video_end_s=[t]*3,video_available_s=[t]*3,visual=[[0.],[0.],[0.]])
    scene=dict(format=FORMAT,cameras={c:dict(quality='ok',person=p,face=f,frame_s=t,available_s=t)
                                      for c,p,f in zip(IDS,people,faces)})
    result=dict(reason='learned_suggestion',eligible_video=IDS.copy(),selected_camera=target,
                decision_time_s=t,reset_reason=None,valid_until_s=t+.5,execute_allowed=False,
                production_approved=False,selected_track_missing=True)
    return packet,scene,result


def test_no_cut_when_someone_turns_away_or_audio_is_silent():
    g=SceneGuard(ScenePlan('wide'))
    for t in np.arange(0.,6.,.5):
        r=g.apply(*frame(t,faces=(0.,0.,0.)))
        assert r['selected_camera']=='a' and not r['scene_intervention']
    assert r['scene_states']['a']=='occupied'


def test_confirmed_departure_prefers_wide_then_rearms_after_recovery():
    g=SceneGuard(ScenePlan('wide',['cover']))
    for t in (0.,.5):
        g.apply(*frame(t))
    for t in (1.,1.5,2.,2.5):
        r=g.apply(*frame(t,people=(.05,.85,.9),faces=(0.,0.,.9)))
        if t<2.5:
            assert r['selected_camera']=='a'
    assert r['scene_states']['a']=='likely_departed'
    assert r['selected_camera']=='wide' and r['reason']=='scene_safe_wide'
    assert not r['execute_allowed'] and r['valid_until_s']==3.
    assert g.apply(*frame(3.,current='wide',held=.5))['reason']=='scene_target_blocked'
    assert g.apply(*frame(3.5,current='wide',held=1.))['reason']=='scene_recovery_hold'
    assert g.apply(*frame(4.5,current='wide',held=2.))['selected_camera']=='a'


def test_unavailable_wide_requires_authorized_visible_cover_not_any_model_fallback():
    for covers,visible,want in [([],True,None),(['cover'],False,None),(['cover'],True,'cover')]:
        g=SceneGuard(ScenePlan('wide',covers))
        for t in (0.,.5):
            g.apply(*frame(t))
        p,s,r=frame(1.,target='cover',faces=(0.,.9,.9 if visible else 0.))
        r.update(reason='signal_fallback',eligible_video=['cover'])
        z=g.apply(p,s,r)
        assert z['selected_camera']==want
        if want is None:
            assert z['reason']==MANUAL and z['valid_until_s'] is None
        else:
            assert z['reason']=='scene_approved_cover'


def test_blackout_wide_cannot_be_selected_and_all_sources_lost():
    g=SceneGuard(ScenePlan('wide'))
    for t in (0.,.5):
        g.apply(*frame(t))
    p,s,r=frame(1.)
    for c in ('a','wide'):
        s['cameras'][c].update(quality='black',person=0.,face=0.)
    assert g.apply(p,s,r)['reason']==MANUAL
    p,s,r=frame(1.5)
    r.update(eligible_video=[],selected_camera=None,reason='manual_intervention_no_video')
    assert g.apply(p,s,r)['selected_camera'] is None


def test_empty_start_debounces_and_no_evidence_does_not_invent_cover():
    g=SceneGuard(ScenePlan())
    for t in (0.,.5,1.,1.5):
        r=g.apply(*frame(t,people=(0.,.9,.9),faces=(0.,.9,.9)))
    assert r['reason']==MANUAL and r['scene_states']['a']=='likely_empty'
    assert r['selected_camera'] is None and not r['execute_allowed']


def test_uncertainty_and_repeated_frame_cannot_confirm_camera():
    g=SceneGuard(ScenePlan('wide'))
    g.apply(*frame(0.))
    p,s,r=frame(.5,target='wide')
    s['cameras']['wide']['frame_s']=0.
    assert g.apply(p,s,r)['reason']=='scene_target_blocked'
    p,s,r=frame(1.,target='wide',people=(.9,.35,.9),faces=(.9,.6,.9))
    assert g.apply(p,s,r)['selected_camera']=='a'
    p,s,r=frame(1.5,target='wide')
    assert g.apply(p,s,r)['selected_camera']=='a'
    assert g.apply(*frame(2.,target='wide'))['selected_camera']=='wide'


def test_operator_takeover_clears_history_and_has_priority_over_recovery():
    g=SceneGuard(ScenePlan('wide'))
    for t in (0.,.5):
        g.apply(*frame(t))
    p,s,r=frame(1.)
    r.update(eligible_video=['wide'],reason='operator_override',selected_camera=None,valid_until_s=None)
    z=g.apply(p,s,r)
    assert z['selected_camera'] is None and z['reason']=='operator_override'
    assert g.apply(*frame(1.5,target='wide'))['reason']=='scene_target_blocked'


@pytest.mark.parametrize('change',[{'frame_s':.4},{'available_s':2.},{'person':float('nan')},
                                    {'quality':'missing'},{'face':1.2},{'quality':'black'},{'speaker_id':'a'}])
def test_observation_bound_to_frame_not_arbitrary_detector_input(change):
    p,s,_=frame(1.)
    validate_scene(p,s)
    s['cameras']['a'].update(change)
    with pytest.raises(ValueError):
        validate_scene(p,s)


def test_validate_before_advancing_actor_and_reconfirm_on_new_generation():
    calls=[]
    def step(p,**kw):
        calls.append(p)
        return frame(p['event_time_s'])[2]
    actor=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(shared_mix=True)),step=step)
    g=GuardedDirector(actor,ScenePlan('wide'))
    p,s,_=frame(1.)
    bad=deepcopy(s)
    del bad['cameras']['wide']
    with pytest.raises(ValueError):
        g.step(p,bad)
    assert not calls
    g.step(p,s)
    with pytest.raises(ValueError,match='generation'):
        g.step(dict(p,generation='new'),s)
    assert len(calls)==1


def test_scene_probe_validates_video_frame_and_skips_missing_inputs(monkeypatch,tmp_path):
    calls=[]
    def decode(path,start,times,size):
        calls.append((start,times))
        return np.zeros((len(times),size,size,3),np.uint8),np.ones(len(times)),np.zeros(len(times))
    monkeypatch.setattr(scene_probe_v2,'video_samples',decode)
    engine=object.__new__(SceneProbe)
    engine.root=tmp_path
    cams=[dict(id='a',video='video.mp4',video_offset_s=30.,video_delay_s=.25)]
    data=dict(times=np.array([0.,1.]),video_mask=np.array([[0.],[1.]]),
              video_end_s=np.array([[-1.],[.75]]),video_available_s=np.array([[-1.],[1.]]))
    observed=engine.observe(cams,data,0.)
    assert calls[0][0]==30.75
    assert [r['cameras']['a']['quality'] for r in observed]==['missing','black']
    data['video_end_s'][1,0]=.7
    with pytest.raises(ValueError,match='frame'):
        engine.observe(cams,data,0.)
    assert inspect_frame(np.full((320,320,3),255,np.uint8))=='white'
    assert inspect_frame(np.full((320,320,3),114,np.uint8))=='low_detail'


def test_worker_camera_roles_are_explicit_and_opt_in(tmp_path):
    manager=SimpleNamespace(root=tmp_path)
    path=tmp_path/'runs/v2/index.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    payload=dict(kind='v2_stage_replay',index=str(path),checkpoint=str(path),cache_id='a'*64,
                 scene_guard=True,scene_confirmed=True,safe_wide='wide',cover_cameras=['cover'])
    args=make_job(manager,payload,tmp_path/'worker')['args']
    assert '--scene-guard' in args and '--safe-wide=wide' in args and '--cover-camera=cover' in args
    for update in [dict(scene_guard=False),dict(scene_confirmed=False),dict(cover_cameras=['wide']),
                   dict(cover_cameras='all'),dict(safe_wide='')]:
        with pytest.raises(ValueError):
            make_job(manager,dict(payload,**update),tmp_path/'worker')
    with pytest.raises(ValueError,match='Unknown'):
        ScenePlan('wide').check(['a','b'])
