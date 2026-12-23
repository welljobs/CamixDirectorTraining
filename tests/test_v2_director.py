from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director import fusion_confidence_v2 as confidence
from camix_director.ami_narrative_v2 import review_intervals
from camix_director.director_training_v2 import Availability, EvidenceHistory, auxiliary_loss, priority, segment_scores
from camix_director.director_trial_v2 import SimulatedEdit
from camix_director.fusion_model_v2 import Example, INPUT, ROLES, train_reviewed
from camix_director.scene_probe_v2 import FORMAT
from camix_director.stages_api_v2 import make_job


def test_training_scene_mask_waits_for_recovery_and_does_not_change_inputs():
    state = Availability('AB')
    def tick(t,empty=False):
        ones = np.ones((1,2))
        ends = t*ones
        a = dict(times=np.array([t]),video_mask=ones,video_end_s=ends,video_available_s=ends,
                 visual=np.full((1,2,10),t),audio_mask=ones,audio_end_s=ends,audio_rms=ones)
        scene = dict(format=FORMAT,cameras={k:dict(frame_s=t,available_s=t,quality='ok',face=0.,
                     person=0. if empty and k=='A' else .95) for k in 'AB'})
        result = state.step(scene,a,0,np.ones(2,bool),np.zeros((2,6),np.float32))[0]
        assert ones.all() and (a['visual']==t).all()
        return result.tolist()
    assert tick(1.)==[False,False]
    assert tick(1.5)==[True,True]
    assert tick(2.,True)==[False,True]
    assert tick(2.5)==[False,True]
    assert tick(3.)==[True,True]
    assert tick(3.)==[False,False]
    assert tick(6.)==[False,False]


def test_training_prior_includes_unlabelled_ticks_and_excludes_future_or_missing_views():
    history = EvidenceHistory()
    valid = np.ones(3,bool)
    x = np.zeros((3,INPUT),np.float32)
    assert not history.step(1.,x,valid)
    prior = history.step(1.5,x+1.,valid)
    assert len(prior)==1 and prior[0][0]==.5 and prior[0][1] is x
    assert not history.step(2.,x,np.array([True,False,True]))
    assert not history.step(5.,x,valid)
    p = torch.tensor([[.90,.1],[.81,.19],[.90,.1]],dtype=torch.double).log()
    z = torch.tensor([.85,.15],dtype=torch.double).log()
    support = confidence.support(p,1.,[[(.5,z)],[(.5,z)],[]])
    assert support[.5].tolist()==pytest.approx([.85,0,0])
    assert support[1.].tolist()==[0,0,0]
    assert support[0.].tolist()==pytest.approx([.90,.81,.90])


def test_temporal_threshold_rejects_fading_or_changed_coverage():
    cfg = dict(spec=confidence.spec(),temperature=1.,thresholds={'2':.8},window_s={'2':.5})
    gate = confidence.Stability(cfg)
    r = dict(reason='learned_suggestion',reset_reason=None,scene_intervention=False,voice_tail=False,
             rhythm_intervention=False,activity_intervention=False,narrative=dict(held=False),
             possible_overlap=False,clean_handoff=False)
    def tick(t,prob,valid=(0,1)):
        p = dict(camera_ids=list('ABC'),current_program='A',generation='g',event_time_s=t)
        d = dict(view='B',confidence=prob,valid_views=len(valid),valid_slots=valid,role='subject',status='review')
        gate.annotate(p,r,d)
        return d
    assert not tick(1.,.82)['confident']
    assert tick(1.5,.87)['stability']=='await_confirmation'
    assert tick(2.,.9)['status']=='review'
    assert not tick(2.5,.85)['confident']
    assert not tick(3.,.98,(1,2))['confident']
    assert not tick(3.5,.99,(0,1,2))['confident']
    with pytest.raises(ValueError,match='window'):
        confidence.validate(dict(cfg,window_s={'3':.5}))


def test_short_subject_weight_and_dropout_do_not_invent_targets():
    rows = []
    for i in range(10):
        y = np.zeros((2,len(ROLES)),bool)
        y[int(i>=8),0] = True
        rows.append(Example(np.zeros((2,INPUT)),np.ones(2,bool),y,event='e',clip='c',t=i*.5,period=.5))
    w,info = priority(rows)
    assert w[8]>w[1] and info['short_segments']==1 and info['adjacent_changes']==1
    assert segment_scores(rows,torch.zeros(10,dtype=torch.bool))['short']['wait_or_miss_s']==1.
    z = torch.zeros(1,2,INPUT)
    assert auxiliary_loss(None,z,torch.ones(1,2,dtype=torch.bool),None,None,
                          torch.from_numpy(rows[0].accepted[None]),w[:1])==0


def test_handoff_never_overrules_protection_missing_authorization_or_existing_cuts():
    p = dict(camera_ids=list('ABC'),generation='g',held_seconds=4.,event_time_s=5.,
             current_program='A',visual=[[1]]*3)
    r = dict(reason='learned_suggestion',selected_camera='A',decision_time_s=5.,positive_support_s=2.,
             reset_reason=None,scene_intervention=False,rhythm_intervention=False,possible_overlap=False,
             voice_tail=False,clean_handoff=False,activity_intervention=False,narrative=dict(held=False),
             dynamic_hold_s=2.,eligible_audio='ABC',eligible_video='ABC',scene_states=dict.fromkeys('ABC','occupied'),
             rhythm_leader='B',rhythm_score=1.,rhythm_margin=1.,scene_observations={'B':dict(frame_s=5.)})
    score = dict(view='B',role='subject',status='review',stability='stable',confident=True)
    for changes in (dict(activity_candidate='C'),dict(rhythm_margin=.1),dict(positive_support_s=.5),
                    dict(eligible_video='AC'),dict(voice_tail=True),dict(reason='operator_override'),
                    dict(selected_camera='C'),dict(activity_intervention=True),dict(media_faults=['freeze'])):
        result = dict(r,**changes)
        SimulatedEdit('ABC').apply(p,result,score)
        assert result==dict(r,**changes)
    SimulatedEdit('AC').apply(p,r,score)
    assert r['selected_camera']=='A'
    SimulatedEdit('ABC').apply(p,r,score)
    assert r['selected_camera']=='B' and r['reason']=='simulation_subject_handoff' and not r['execute_allowed']


def test_review_intervals_deduplicate_starts_but_keep_losses():
    rows = [dict(clip='a',initial=c,pgm='A',time_s=t,weak_speaker='B',actual='B' if c=='B' and t==1.5 else 'A')
            for c in 'AB' for t in (1.,1.5)]
    assert review_intervals(rows)==[dict(clip='a',start_s=1.,end_s=2.,weak_seat='B',missed_starts='A',
                                         delayed_starts='B',longest_wait_s=1.)]


def test_integrated_job_requires_separate_consents(tmp_path):
    path = tmp_path/'runs/v2/corpus.json'
    path.parent.mkdir(parents=True)
    path.write_text('{}')
    payload = dict(kind='v2_stage_fusion-train',corpus=str(path),director=True,confirm_narrative=True,
                   confirm_activity=True,confirm_aesthetic=True)
    def args(**changes):
        return make_job(SimpleNamespace(root=tmp_path),dict(payload,**changes),tmp_path/'job')['args']
    assert '--director' in args() and '--confirm-activity' in args()
    for option in ('confirm_narrative','confirm_activity','confirm_aesthetic'):
        with pytest.raises(ValueError,match='Confirm'):
            args(**{option:False})
    for changes in (dict(kind='v2_stage_replay'),dict(director=1)):
        with pytest.raises(ValueError):
            args(**changes)


def test_integrated_synthetic_train_and_isolated_validation(tmp_path,monkeypatch):
    from camix_director import (action_probe_v2, aesthetic_probe_v2, narrative_speech_v2, narrative_v2,
                                reaction_v2, scene_probe_v2, shared_mix_v2)
    from camix_director.corpus_v2 import load_corpus
    from camix_director.policy_replay_v2 import replay_policy
    from camix_director.runtime import atomic_json
    from camix_director.scene_guard_v2 import ScenePlan
    from camix_director.stages_v2 import enhance_event
    from camix_director.train_v2 import train
    from stages_v2_helpers import stage_fixture
    root,corpus,cfg,_ = stage_fixture(tmp_path,insert_intent='action',subject_change=True,extra_training=True)
    out = root/'runs/v2'
    monkeypatch.setattr(shared_mix_v2,'asset_folder',lambda root:root)
    def encode(cameras,t,duration,stop_file=None):
        valid = t>=1.
        asd = np.zeros((len(t),len(cameras),6),np.float32)
        asd[valid,:,4:] = (.9,1.)
        asd[valid,0,0] = .4
        return dict(asd=asd,valid=valid,rms=.03*valid,end_s=t,available_s=t,elapsed_s=.01)
    for i,entry in enumerate(corpus['entries']):
        report = enhance_event(root,entry['index'],entry['cache_id'],'auto',out/str(i)/'feature-report.json',
                               backend=SimpleNamespace(root=root,extract=encode),shared_mix=True)
        entry['cache_id'] = report['cache_id']
    atomic_json(out/'corpus.json',corpus)
    def scenes(cams,a,delay,stop):
        return [dict(format=FORMAT,cameras={c['id']:dict(frame_s=float(a['video_end_s'][i,j]),
                available_s=float(a['video_available_s'][i,j]),quality='ok',person=.95,face=.9)
                for j,c in enumerate(cams)}) for i in range(len(a['times']))]
    def blocks(cams,a,delay,stop):
        for t in a['times']:
            yield {c['id']:(t,[],0.,np.zeros((80,80),np.float32)) for c in cams}
    def pictures(cams,a,delay,stop):
        for _ in a['times']:
            yield {c['id']:dict.fromkeys(aesthetic_probe_v2.FRAME,0.) for c in cams}
    monkeypatch.setattr(action_probe_v2,'ActionProbe',lambda *args:SimpleNamespace(observe=blocks))
    monkeypatch.setattr(aesthetic_probe_v2,'AestheticProbe',lambda root:SimpleNamespace(observe=pictures))
    for module in (narrative_speech_v2,narrative_v2):
        monkeypatch.setattr(module,'SpeechProbe',lambda root,language:SimpleNamespace(read=lambda *args:None))
    monkeypatch.setattr(scene_probe_v2,'SceneProbe',lambda root:SimpleNamespace(observe=scenes,people=None))
    monkeypatch.setattr(reaction_v2,'ReactionProbe',lambda root:SimpleNamespace(observe=lambda c,a,d,s:[{} for _ in a['times']]))
    bundle = out/'director'
    trained = train_reviewed(root,out/'corpus.json',bundle,epochs=2,allow_synthetic=True,director=True)
    assert set(trained['heads'])=={'activity','narrative'} and trained['director']
    cp,_ = train(root,corpus,out/'main',replace(cfg,visual_dim=22,shared_mix=True),epochs=1,allow_synthetic=True)
    event = next(e for e in load_corpus(root,corpus,True) if e.manifest['split']=='validation')
    ids = ['cam_a','cam_b']
    args = dict(scene_plan=ScenePlan(covers=ids),rhythm=True,activity_checkpoint=bundle/'activity/activity.pt',
                activity_cameras=ids,narrative_checkpoint=bundle/'story/narrative.pt',narrative_cameras=ids)
    baseline = replay_policy(root,cp,event.index,event.cache_id,out/'baseline',**args)
    checked = replay_policy(root,cp,event.index,event.cache_id,out/'checked',fusion_checkpoint=bundle/'fusion.pt',**args)
    assert checked['director_trial']['stats']['ticks']==12
    assert not checked['director_trial']['execute_allowed']
    assert checked['variant']==baseline['variant'] and checked['rough_cut']==baseline['rough_cut']
    # Rehearse from the copied bundle, retaining approvals and the offline-only trial.
    from camix_director.rehearsal_v2 import rehearse, open_rehearsal
    from camix_director.monitor_v2 import Monitor
    result = rehearse(root,cp,event.index,event.cache_id,out/'sealed',index_path=event.index_path,
                       fusion_checkpoint=bundle/'fusion.pt',**args)
    assert set(result['offline_heads'])=={'activity','narrative','fusion'}
    path = 'runs/v2/sealed/rehearsal.json'
    assert open_rehearsal(root,path)[3]['variant']==checked['variant']
    monitor = Monitor(root)
    with pytest.raises(ValueError):
        monitor.post('open',dict(path=path))
    session = monitor.post('open',dict(path=path,confirm_scene=True))
    step = monitor.post('step',dict(session=session['session'],tick=0,program=ids[0],
                                    program_since=0.,operator_override=False,unavailable=ids))
    assert step['selected_camera'] is None and not step['execute_allowed']
    monitor.close()
