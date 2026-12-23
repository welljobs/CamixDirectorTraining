from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director import fusion_confidence_v2 as confidence
from camix_director.ami_narrative_v2 import IsolatedTrial, compare_fusion, trial_summary
from camix_director.fusion_model_v2 import INPUT, ROLES, Example, batch, fit
from camix_director.fusion_v2 import Comparison, FusionAudit
from camix_director.stages_api_v2 import make_job


def samples(event,n=20):
    rows = []
    for i in range(n):
        x = np.zeros((2,INPUT),np.float32)
        x[i%2,0] = 1.
        y = np.zeros((2,len(ROLES)),bool)
        y[i%2,(i//2)%2] = True
        rows.append(Example(x,np.ones(2,bool),y,clip=event+'_'+str(i//10),event=event,t=i*.5,period=.5))
    return rows


def test_folds_keep_every_clip_and_trajectory_of_an_event_together():
    rows = [r for name in 'abcdef' for r in samples(name)]
    folds = list(confidence.folds(rows))
    assert len(folds)==4
    assert sorted(id(r) for _,test in folds for r in test)==sorted(map(id,rows))
    for train,test in folds:
        assert not {r.event for r in train}&{r.event for r in test}
    with pytest.raises(ValueError,match='two independent'):
        list(confidence.folds(samples('a')))
    rows[0].event = 'renamed'
    with pytest.raises(ValueError,match='identity'):
        list(confidence.folds(rows))


def test_training_only_calibration_and_matched_reload(tmp_path):
    groups = dict(train=samples('one')+samples('two'),validation=samples('three'))
    def run(name):
        return fit(groups,tmp_path/name,'synthetic_smoke_only',dict(training_media=['a'*64]),
                   epochs=3,calibrate=True)
    before = run('first')
    for r in groups['validation']:
        r.accepted = r.accepted[::-1].copy()
    after = run('second')
    assert before['confidence']==after['confidence']
    assert before['calibration']['training_folds']==after['calibration']['training_folds']
    assert len(before['provenance']['calibration_events'])==2
    assert before['calibration']['validation']!=after['calibration']['validation']
    path = tmp_path/'first/fusion.pt'
    other = torch.load(tmp_path/'second/fusion.pt',weights_only=True)
    assert all(torch.equal(v,other['state'][k]) for k,v in torch.load(path,weights_only=True)['state'].items())
    manifest = dict(source='synthetic',split='validation',original_event_id='three',
                    cameras=[dict(video_sha256='b'*64,audio_sha256=None)])
    audit = FusionAudit(path,'en','AB',manifest)
    assert audit.report()['confidence']==before['confidence'] and not audit.report()['execute_allowed']
    with pytest.raises(ValueError,match='calibration event'):
        FusionAudit(path,'en','AB',dict(manifest,original_event_id='one'))
    groups['validation'][0].event = 'one'
    with pytest.raises(ValueError,match='overlap'):
        run('overlap')
    groups['validation'] = samples('three')
    for r in groups['train']:
        if r.event=='two':
            r.accepted[:,0] = r.accepted.any(1)
            r.accepted[:,1] = False
    with pytest.raises(ValueError,match='each|Each'):
        run('missing-intent')


def test_thresholds_require_independent_support_and_precision_in_every_event():
    good = (torch.tensor([[10.,0.]]*20),torch.zeros(20,dtype=torch.long),torch.full((20,),2))
    observations = dict(a=good,b=good)
    config = confidence.fit(observations)
    assert config['temperature']==1. and config['thresholds']=={'2':.8}
    report = confidence.summarize(observations,config)[0]
    assert report['raw']==report['calibrated'] and report['kept']['hits']==20
    assert report['by_target']==[dict(slot=0,ticks=20,kept=20,hits=20)]
    unsupported = (torch.tensor([[10.,0.,0.]]*20),good[1],torch.full((20,),3))
    assert not confidence.fit(dict(a=good,b=unsupported))['thresholds']
    wrong = (good[0],torch.ones(20,dtype=torch.long),good[2])
    softened = confidence.fit(dict(a=good,b=wrong))
    assert softened['temperature']>1. and not softened['thresholds']
    assert confidence.summarize(dict(a=good),softened)[0]['kept']['ece'] is None
    with pytest.raises(ValueError,match='ten'):
        confidence.fit(dict(a=good,b=tuple(x[:9] for x in good)))
    for change in (dict(temperature=True),dict(temperature=float('nan')),dict(thresholds={'1':.8}),
                   dict(thresholds={'2':.777}),dict(spec={})):
        with pytest.raises(ValueError,match='confidence'):
            confidence.Stability(dict(config,**change))


def test_observation_excludes_ties_and_hidden_alternatives():
    rows = samples('event',4)
    for r in rows:
        r.vector = np.vstack([r.vector,r.vector[0]*0])
        r.valid = np.array([True,True,False])
        r.accepted = np.vstack([r.accepted,np.zeros(len(ROLES),bool)])
    rows[0].accepted[2,0] = True
    def model(x,valid,roles,d):
        out = torch.zeros(4,3,len(ROLES))
        out[:,0,0] = 10.
        out[1] = 0.
        return out.masked_fill(~valid[...,None],-1e6),None,None
    z,y,counts = confidence.observe(model,batch(rows),rows,None,torch.ones(4,dtype=torch.bool))['event']
    assert y.tolist()==[0,1] and counts.tolist()==[2,2] and len(z)==2


def packet(t):
    p = dict(generation='g',camera_ids=list('AB'),current_program='A',held_seconds=t,
             event_time_s=t,visual=[[1],[1]])
    r = dict(reason='learned_suggestion',selected_camera='B',decision_time_s=t,
             scene_observations={'A':dict(frame_s=t)},scene_intervention=False,reset_reason=None,
             rhythm_intervention=False,possible_overlap=False,voice_tail=False,clean_handoff=False,
             activity_intervention=False,narrative=dict(held=False),dynamic_hold_s=2.,
             positive_support_s=.5,rhythm_score=.2,eligible_audio='AB',execute_allowed=False)
    return p,r


def test_confirmation_only_blocks_and_resets_after_gaps_or_protection():
    gate = confidence.Stability(dict(spec=confidence.spec(),temperature=1.,thresholds={'2':.9}))
    def tick(t,packet_changes=None,result_changes=None,**updates):
        p,r = packet(t)
        p.update(packet_changes or {})
        r.update(result_changes or {})
        saved = deepcopy((p,r))
        out = dict(status='review',view='A',role='subject',confidence=.96,valid_views=2,valid_slots=[0,1])
        out.update(updates)
        gate.annotate(p,r,out)
        assert saved==(p,r)
        return out
    assert tick(4.)['reason']=='await_confirmation'
    assert tick(4.5)['status']=='review'
    assert tick(5.,confidence=.899)['reason']=='low_confidence'
    assert tick(5.5)['status']=='blocked'
    assert tick(6.,valid_views=3,valid_slots=[0,1,2])['reason']=='unsupported_coverage'
    assert tick(6.5)['status']=='blocked'
    assert tick(7.,role='action')['status']=='blocked'
    assert tick(7.5,role='action',packet_changes=dict(generation='new'))['status']=='blocked'
    assert tick(8.,role='action',packet_changes=dict(generation='new'))['status']=='review'
    assert tick(10.,role='action',packet_changes=dict(generation='new'))['status']=='blocked'
    assert tick(10.5,status='blocked',reason='missing_track')['reason']=='missing_track'
    for changes in (dict(reset_reason='reset'),dict(voice_tail=True),dict(activity_source='B'),
                    dict(reason='experimental_guard'),dict(clean_handoff=True),dict(media_faults=['lost'])):
        assert tick(11.,result_changes=changes)['reason']=='protected_tick'
        assert tick(11.5)['status']=='blocked'
    gate.annotate(*packet(12.),dict(status='abstain'))
    assert tick(12.5)['status']=='blocked'
    assert tick(13.,status='agree',confidence=.1)['status']=='agree'


def test_reporting_counts_missing_ticks_without_treating_multiselect_as_singleton():
    audit = SimpleNamespace(comparison=Comparison(calibrated=True))
    rows = [dict(initial='A',clip='x',time_s=1.,selected='A',fusion_view='B',fusion_status='blocked',
                 fusion_confidence=.92,fusion_raw_confidence=.99,fusion_valid_views=2,
                 fusion_confident=True,weak_speaker='A')]
    rows += [dict(rows[0],time_s=2.,fusion_view=None,fusion_confidence=None,fusion_status='abstain'),
             dict(rows[0],time_s=3.)]
    result = compare_fusion(rows,{'x':[(1.,2.,''),(2.,3.,'B'),(3.,4.,'AB')]},audit)
    report = audit.comparison.report()
    assert report['ticks']==3 and report['abstained']==1
    assert report['undercovered_targets']==['B'] and report['singleton_targets']['B']['confidence_kept']==0
    assert report['reliability']['kept']['hits']==0 and report['reliability']['raw']['ticks']==1
    assert result['by_intent']['action']['reliability']['raw']['ece'] is None


def test_isolated_trial_can_only_hold_once_and_never_promote_a_protected_cut():
    record = dict(fusion_status='review',fusion_confident=True,fusion_stability='stable',
                  fusion_view='A',fusion_role='subject')
    layer = SimpleNamespace(apply=lambda *args:None,records=[record])
    trial = IsolatedTrial(layer)
    def step(t,**changes):
        p,r = packet(t)
        r.update(changes)
        trial.apply(p,r,None)
        return r
    for change in (dict(reason='operator_override'),dict(activity_intervention=True),dict(possible_overlap=True),
                   dict(positive_support_s=2.),dict(rhythm_score=1.25),dict(eligible_audio='B'),
                   dict(scene_observations={'A':dict(frame_s=0.)})):
        assert step(4.,**change)['selected_camera']=='B'
    for key,value in (('fusion_role','action'),('fusion_view','B'),('fusion_confident',False),
                      ('fusion_status','blocked'),('fusion_stability','await_confirmation')):
        layer.records = [dict(record,**{key:value})]
        assert step(4.)['selected_camera']=='B'
    layer.records = [record]
    first = step(4.)
    assert first['reason']=='simulation_confidence_hold' and first['selected_camera']=='A'
    assert not first['execute_allowed'] and not first['production_approved']
    assert step(4.5)['selected_camera']=='B'
    with pytest.raises(ValueError,match='Unmatched'):
        trial_summary([dict(clip='one')],[dict(clip='two')],{})


def test_calibration_is_opt_in_and_never_a_replay_override(tmp_path):
    root = tmp_path/'runs/v2'
    root.mkdir(parents=True)
    path = root/'corpus.json'
    path.write_text('{}')
    payload = dict(kind='v2_stage_fusion-train',corpus=str(path),confirm_narrative=True,confirm_aesthetic=True)
    def args(**changes):
        return make_job(SimpleNamespace(root=tmp_path),dict(payload,**changes),tmp_path/'job')['args']
    assert '--calibrate' not in args()
    assert '--calibrate' in args(calibrate=True,balance_subject=True)
    for change in (dict(calibrate=1),dict(calibrate=True,confirm_narrative=False),
                   dict(calibrate=True,confirm_aesthetic=False),dict(calibrate=True,kind='v2_stage_replay')):
        with pytest.raises(ValueError):
            args(**change)
