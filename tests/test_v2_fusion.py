from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director.aesthetic_probe_v2 import FRAME
from camix_director.ami_narrative_v2 import compare_fusion, weak_target
from camix_director.fusion_model_v2 import (AGES, INPUT, ROLES, SIZE, WIDTH, Example, FusionHead,
                                             batch, fit, inputs, join, loss, train_reviewed)
from camix_director.fusion_v2 import Comparison, FusionAudit
from camix_director.stages_api_v2 import catalogue, make_job


def test_slot_order_mask_invalid_and_no_timing_leakage():
    head = FusionHead().eval()
    roles = torch.tensor([True,True,False,False])
    x = torch.randn(2,4,INPUT)
    valid = torch.tensor([[True,True,False,True],[False,True,False,True]])
    held = torch.tensor([0.,8.])
    original = head(x,valid,roles,held)
    perm = [3,1,0,2]
    x[~valid] = 123.
    permuted = head(x[:,perm],valid[:,perm],roles,held)
    for a,b in zip(original,permuted):
        torch.testing.assert_close(a[:,perm],b)
        assert (a[~valid]<-1000).all()
    assert (original[0][...,2:]<-1000).all()
    changed = head(x,valid,roles,held+10.)
    for i in (0,1):
        torch.testing.assert_close(original[i],changed[i])
    bands = torch.tensor([True,False,False,False])
    assert not inputs(x,bands,'short_only')[...,SIZE:].any()
    assert not inputs(x,bands,'no_picture')[...,WIDTH:].any()
    assert not inputs(x,bands,'no_long')[...,SIZE:WIDTH].any()
    torch.testing.assert_close(inputs(x,bands,'no_long'),inputs(x,torch.zeros(len(AGES),dtype=torch.bool),'full'))


def examples(timed=True):
    rows = []
    for i in range(12):
        x = np.zeros((3,INPUT),np.float32)
        x[:,SIZE] = 1.
        x[i%3,0] = 1.
        y = np.zeros((3,len(ROLES)),bool)
        y[i%3,i%2] = True
        rows.append(Example(x,np.ones(3,bool),y,y if i<9 else None,float(i),i%2 if timed else -1))
    return dict(train=rows,validation=rows[::-1])


def test_ambiguous_timing_rejected_and_unseen_future_has_no_loss():
    rows = examples()['train']
    rows[0].accepted[1,0] = True
    with pytest.raises(ValueError,match='ambiguous'):
        batch(rows)
    rows[0].cut = -1
    x,valid,y,future,held,cut = batch(rows)
    outputs = FusionHead()(x,valid,torch.tensor([True,True,False,False]),held)
    value = loss(outputs,y,future,cut,True)
    _,f,c = torch.autograd.grad(value,outputs)
    assert not f[-3:].any() and f[:9].any()
    assert not c[0].any() and c[1:].any()
    assert not c[~y.any(2)].any()


def test_fusion_provenance_validation_and_matched_training(tmp_path):
    evidence = dict(training_media=['a'*64])
    report = fit(examples(),tmp_path,'synthetic_smoke_only',evidence,epochs=2)
    assert report['timing'] and report['forecast']
    assert report['bands']==[True,False,False,False] and not report['execute_allowed']
    assert report['reversed_slot_max_error']<1e-4
    assert {v['ticks'] for v in report['validation'].values()}=={12}
    assert report['validation']['full']['future_ticks']==9
    assert report['validation']['full']['timing']['cuts']==6
    path = tmp_path/'fusion.pt'
    m = dict(source='synthetic',split='validation',cameras=[dict(video_sha256='b'*64,audio_sha256=None)])
    audit = FusionAudit(path,'en','AB',m)
    with pytest.raises(ValueError,match='language'):
        FusionAudit(path,'zh','AB',m)
    with pytest.raises(ValueError,match='Synthetic'):
        FusionAudit(path,'en','AB',dict(m,source='real'))
    with pytest.raises(ValueError,match='training source'):
        FusionAudit(path,'en','AB',dict(m,cameras=[dict(video_sha256=None,audio_sha256='a'*64)]))
    with pytest.raises(ValueError,match='two cameras'):
        FusionAudit(path,'en','A',m)
    with pytest.raises(ValueError,match='empty'):
        fit(examples(),tmp_path,'synthetic_smoke_only',evidence)
    cp = torch.load(path,weights_only=True)
    cp['execute_allowed'] = True
    torch.save(cp,path)
    with pytest.raises(ValueError,match='Incompatible'):
        FusionAudit(path,'en','AB',m)
    with pytest.raises(ValueError,match='changed'):
        audit.report()


def test_weak_supervision_does_not_invent_timing(tmp_path):
    evidence = dict(training_media=['a'*64],sources=dict(pictures='b'*64))
    with pytest.raises(ValueError,match='Weak'):
        fit(examples(),tmp_path,'ami_weak_fusion_only',evidence)
    report = fit(examples(False),tmp_path,'ami_weak_fusion_only',evidence,epochs=1)
    assert not report['timing'] and 'timing' not in report['validation']['full']
    path = tmp_path/'fusion.pt'
    for source in (({},set()),(evidence['sources'],{'a'*64})):
        with pytest.raises(ValueError,match='diagnostic'):
            FusionAudit(path,'en','ABC',weak_sources=source)
    with pytest.raises(ValueError,match='restricted'):
        FusionAudit(path,'en','ABC',manifest={})
    audit = FusionAudit(path,'en','ABC',weak_sources=(evidence['sources'],set()))
    assert not audit.report()['timing']
    weak = np.array([[1.,0,0,0]]*50)
    assert not weak_target('ES2007a_00',weak,0).any()  # explicitly unlabelled gap
    assert weak_target('ES2007a_00',weak,8)[0,0]
    assert weak_target('ES2007a_00',weak,32)[:,1].tolist()==[False,True,True,False]


def test_read_only_gate_no_runner_up_on_denial_or_ties(tmp_path):
    fit(examples(),tmp_path,'synthetic_smoke_only',dict(training_media=['a'*64]),epochs=1)
    m = dict(source='synthetic',split='validation',cameras=[dict(video_sha256='b'*64,audio_sha256=None)])
    audit = FusionAudit(tmp_path/'fusion.pt','en','AB',m)
    p = dict(camera_ids=list('ABC'),current_program='A',held_seconds=5.,visual=[[1]]*3,event_time_s=5.)
    r = dict(reason='learned_suggestion',selected_camera='A',eligible_audio='ABC',eligible_video='ABC',
             scene_states=dict.fromkeys('ABC','occupied'),scene_intervention=False,reset_reason=None,
             rhythm_intervention=False,clean_handoff=False,voice_tail=False,possible_overlap=False,
             activity_intervention=False,narrative=dict(held=False),rhythm_leader='B',
             positive_support_s=2.,dynamic_hold_s=2.,decision_time_s=5.,execute_allowed=False)
    evidence = np.zeros((3,WIDTH),np.float32),np.ones(3,bool)
    pictures = {k:dict.fromkeys(FRAME,0.) for k in 'ABC'}
    original = deepcopy((p,r))
    audit.score(p,r,evidence,pictures,10.)
    def fake(x,valid,roles,held):
        now = torch.full((1,3,len(ROLES)),-1e6)
        now[0,:,0] = x[0,:,WIDTH].masked_fill(~valid[0],-1e6)
        return now,torch.zeros(1,3),torch.zeros(1,3)
    audit.model = fake
    def score(packet=p,result=r,duration=10.):
        return audit.score(packet,result,evidence,pictures,duration)
    assert score()['reason']=='tie'
    pictures['B'][FRAME[0]] = .5
    pictures['C'][FRAME[0]] = 1.
    assert score()==dict(status='abstain',reason='unapproved_top')
    pictures.pop('C')
    result = score()
    assert (result['status'],result['view'])==('review','B')
    assert result['program_cut_risk_1s']==.5 and 'view_score_in_2s' in result
    assert 'view_score_in_2s' not in score(duration=7.)
    assert 'program_cut_risk_1s' not in score(duration=6.)
    for changes in (dict(scene_intervention=True),dict(voice_tail=True),dict(dynamic_hold_s=6.),
                    dict(possible_overlap=True),dict(clean_handoff=True),dict(rhythm_intervention=True),
                    dict(activity_intervention=True),dict(eligible_audio='A'),dict(narrative=dict(held=True)),
                    dict(rhythm_leader='C'),dict(media_faults=['offline']),dict(reason='signal_fallback')):
        assert score(result=dict(r,**changes))['status']=='blocked'
    for changes in (dict(reason='operator_override'),dict(selected_camera=None),dict(eligible_video='AC')):
        assert score(result=dict(r,**changes))['status']=='abstain'
    assert (p,r)==original and not audit.report()['execute_allowed']
    pictures['A'][FRAME[0]] = np.nan
    with pytest.raises(ValueError,match='picture'):
        join(*evidence,p['camera_ids'],pictures)


def test_matched_and_macro_report_disclose_repeat_starts_and_missing_labels():
    audit = SimpleNamespace(comparison=Comparison())
    rows = [dict(initial=k,clip='x',time_s=t,selected='A',fusion_view='B',fusion_status='review',
                 weak_speaker='A') for k in 'ABCD' for t in (1.,2.,3.)]
    result = compare_fusion(rows,{'x':[(1.,2.,''),(2.,3.,'B')]},audit)
    assert result['unique_labelled']==result['unique_review']==2
    assert result['unique_review_gains']==result['unique_review_losses']==1
    paired = audit.comparison.report()
    assert paired['ticks']==8 and paired['review_gains']==paired['review_losses']==4
    assert paired['regressed_targets']==['A'] and paired['macro_raw']==.5
    audit.comparison.add('A',dict(status='abstain'),{'A'})
    audit.comparison.add('B',dict(view='B',status='agree'),{'B','C'})
    report = audit.comparison.report()
    assert report['abstained']==1 and report['macro_raw']==.5 and 'C' not in report['singleton_targets']


def test_stop_sealed_and_double_authorization(tmp_path):
    root = tmp_path/'runs/v2'
    root.mkdir(parents=True)
    marker = root/'stop'
    marker.touch()
    with pytest.raises(InterruptedError):
        fit(examples(),root/'train','synthetic_smoke_only',dict(training_media=['a'*64]),stop_file=marker)
    assert not catalogue(tmp_path)['fusions']
    (root/'index.json').write_text('{"document":{"manifest":{"split":"test"}}}')
    path = root/'corpus.json'
    path.write_text('{"entries":[{"index":"runs/v2/index.json"}]}')
    with pytest.raises(ValueError,match='sealed'):
        train_reviewed(tmp_path,path,root/'new')
    def job(**payload):
        return make_job(SimpleNamespace(root=tmp_path),payload,tmp_path/'job')['args']
    train = dict(kind='v2_stage_fusion-train',corpus=str(path),confirm_narrative=True,confirm_aesthetic=True)
    for key in ('confirm_narrative','confirm_aesthetic'):
        with pytest.raises(ValueError,match='Confirm'):
            job(**dict(train,**{key:False}))
    args = job(**train)
    assert 'fusion-train' in args and '--confirm-aesthetic' in args and '--confirm-narrative' in args
    p = dict(kind='v2_stage_replay',index=str(path),checkpoint=str(path),cache_id='a'*64,
             scene_guard=True,scene_confirmed=True,rhythm=True,min_probability=0.,
             activity_checkpoint=str(path),activity_cameras=['A','B'],activity_confirmed=True,
             narrative_checkpoint=str(path),narrative_cameras=['B','A'],narrative_confirmed=True,
             fusion_checkpoint=str(path),confirm_aesthetic=True)
    for changes in (dict(narrative_cameras=['A','C']),dict(confirm_aesthetic=False),dict(rhythm=False),
                    dict(narrative_confirmed=False),dict(kind='v2_stage_shadow'),dict(kind='v2_stage_export')):
        with pytest.raises(ValueError):
            job(**dict(p,**changes))
    assert '--fusion-checkpoint' in job(**p) and '--aesthetic-checkpoint' not in job(**p)
    assert job(**p,aesthetic_checkpoint=str(path)).count('--confirm-aesthetic')==1
