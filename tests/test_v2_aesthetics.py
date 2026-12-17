"""Synthetic images and reviewed engineering fixtures only. Never load AMI or face weights."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from camix_director import aesthetic_model_v2 as ranker, aesthetic_probe_v2 as vision
from camix_director.aesthetic_audit_v2 import ShotAudit
from camix_director.aesthetic_probe_v2 import FRAME, FIELDS, AestheticProbe, transition
from camix_director.runtime import atomic_json
from camix_director.stages_api_v2 import make_job


def sample(**values):
    return dict(dict.fromkeys(FRAME,0.),**values)


def test_landmarks_are_local_to_active_picture_and_motion_is_masked():
    pytest.importorskip('cv2')
    frame = np.zeros((224,224,3),np.uint8)
    frame[49:175] = 124
    rgb = vision.picture(frame,320,180)
    assert rgb.shape==(126,224,3)
    face = np.array([0.,20.,80.,80.,20.,45.,60.,45.,45.,65.,27.,77.,53.,77.,.96])
    second = face.copy()
    second[0] += 70
    row,prev = vision.measure(rgb,[face,second])
    assert row['shadow']==0 and row['edge_crop']==1 and row['face_overlap']>0
    assert row['eye_line']==pytest.approx(45/126)
    assert row['face_size']==pytest.approx(80/126)
    assert not row['expression_known'] and not row['motion_known']
    face[12] += 5
    updated,_ = vision.measure(rgb,[face],prev)
    assert updated['mouth_change']>0 and updated['expression_known']
    empty,_ = vision.measure(rgb,None,prev)
    assert not empty['expression_known'] and not empty['face_known']
    assert set(empty)==set(FRAME)


def test_no_future_repeated_or_stale_frames_and_cancel(tmp_path,monkeypatch):
    pytest.importorskip('cv2')
    probe = AestheticProbe(tmp_path,SimpleNamespace(detect=lambda frame:(None,None)))
    frame = np.zeros((224,224,3),np.uint8)
    assert probe.sample('b',frame,1.,0.,(224,224))
    assert probe.sample('b',frame,1.,0.,(224,224)) is None
    assert probe.sample('b',frame,1.5,.3,(224,224)) is None
    probe.dimensions[tmp_path/'input'] = (320,180)
    camera = dict(id='a',video='input',video_offset_s=5.,video_delay_s=.1)
    arrays = dict(times=np.array([1.,1.5]),video_mask=np.ones((2,1)),
                  video_end_s=np.array([[1.1],[1.6]]),video_available_s=np.array([[1.2],[1.7]]))
    def decode(path,offset,times,size):
        assert offset==pytest.approx(6.1) and times==pytest.approx([0.,.5]) and size==224
        return np.stack([frame,frame]),np.ones(2),np.zeros(2)
    monkeypatch.setattr(vision,'video_samples',decode)
    assert all('a' in b for b in probe.observe([camera],arrays,.2))
    arrays['video_available_s'][0,0] += .01
    with pytest.raises(ValueError,match='clock'):
        list(probe.observe([camera],arrays,.2))
    arrays['video_mask'][:] = 0
    assert list(probe.observe([camera],arrays,.2))==[{},{}]
    stop = tmp_path/'stop'
    stop.touch()
    with pytest.raises(InterruptedError):
        list(probe.observe([camera],arrays,.2,stop))


def test_adjacent_program_not_same_time_outgoing_and_no_invented_geometry():
    a = sample(luma=.2,face_known=1.,face_size=.55,eye_line=.35)
    b = sample(luma=.8,face_known=1.,face_size=.2,eye_line=.4)
    edge = transition(a,b)
    assert edge['light_delta']==pytest.approx(.6) and edge['size_delta']==pytest.approx(.35)
    assert not transition(sample(),b)['geometry_known']
    v = dict(initial_program='a',cuts=[dict(time_s=.5,camera_id='b')])
    x = ranker.descriptor([0.,.5],[dict(a=a),dict(a=b,b=b)],v)
    assert x[FIELDS.index('size_delta')]==pytest.approx(.35/2)
    assert ranker.descriptor([0.,.5],[dict(a=a),{}],v) is None
    v['cuts'].append(dict(time_s=.6,camera_id='a'))
    assert ranker.descriptor([0.,.5],[dict(a=a),dict(b=b)],v) is None


def test_shot_audit_has_no_control_and_never_scores_across_manual_gaps():
    audit = ShotAudit(np.ones(len(FIELDS)))
    row = sample(luma=.5)
    assert audit.add(0.,'a','learned_suggestion',row) is None
    audit.add(.5,None,'manual',row)
    audit.add(1.,'b','hold',row)
    audit.add(1.5,'a','activity_review_cut',row)
    audit.add(2.,'a','hold',None)
    with pytest.raises(ValueError,match='clock'):
        audit.add(2.,'a','hold',row)
    summary = audit.finish(2.5)
    assert summary['measured']==3 and summary['manual_ticks']==summary['missing_ticks']==1
    assert summary['complete_score'] is None and summary['shots']==3
    assert summary['observed_cuts']==1 and not summary['geometry_cuts']
    assert audit.rows[1]['review']=='manual_gap' and audit.rows[1]['mean_score'] is None
    assert audit.rows[2]['light_delta'] is None and audit.rows[3]['size_delta'] is None
    assert 'check_activity_visibility' in audit.rows[3]['review']


def test_score_uses_identical_aggregation_for_review_and_replay():
    coef = np.linspace(-1.,1.,len(FIELDS),dtype=np.float32)
    a,b = sample(face_known=1.,face_size=.3),sample(face_known=1.,face_size=.65)
    times = [0.,.5,1.,1.5]
    v = dict(initial_program='a',cuts=[dict(time_s=.5,camera_id='b')])
    desc = ranker.descriptor(times,[dict(a=a,b=b)]*4,v)
    audit = ShotAudit(coef)
    for t in times:
        audit.add(t,'a' if not t else 'b','hold',a if not t else b)
    assert audit.finish(2.)['complete_score']==pytest.approx(float(desc@coef),abs=1e-5)


def test_only_explicit_visual_labels_and_tie_loss():
    assert ranker.eligible(dict(label='tie',reason_tags=['continuity','aesthetics']))
    assert ranker.eligible(dict(label='b',reason_tags=['technical']))
    assert not ranker.eligible(dict(label='uncertain',reason_tags=['technical']))
    for reasons in ([],['coverage'],['aesthetics','narrative']):
        assert not ranker.eligible(dict(label='a',reason_tags=reasons))
    one = torch.ones(1)
    assert ranker.loss(one,one*0,one)>ranker.loss(one*0,one*0,one)
    assert ranker.loss(one,one,one)==ranker.loss(-one,-one,one)


def test_weak_training_constraints_and_tampered_model(tmp_path,monkeypatch):
    monkeypatch.setattr(ranker,'space',lambda:{'fixture':True})
    x = np.zeros(len(FIELDS),np.float32)
    x[0] = .4
    groups = dict(train=[('t',x,'a','test'),('t',-x,'b','test')],
                  validation=[('v',x,'a','test'),('v',x,'tie','test')])
    evidence = dict(training_media=['c'*64])
    report = ranker.fit(groups,tmp_path,ranker.WEAK,evidence,epochs=4)
    assert report['validation']['correct']==report['validation']['ties']==1
    path = tmp_path/'aesthetic.pt'
    w,p = ranker.load_head(path)
    assert w[0]>0 and not w[1:].any() and not p['execute_allowed']
    with pytest.raises(ValueError,match='empty'):
        ranker.fit(groups,tmp_path,ranker.WEAK,evidence)
    p['coef'][-1] = .5
    torch.save(p,path)
    with pytest.raises(ValueError,match='coefficients'):
        ranker.load_head(path)
    x[-1] = .5
    with pytest.raises(ValueError,match='composition'):
        ranker.fit(groups,tmp_path,ranker.WEAK,evidence)


def test_train_only_reviewed_visual_corpus_and_replay_same_path(tmp_path,monkeypatch):
    pytest.importorskip('cv2')
    from stages_v2_helpers import stage_fixture
    from camix_director.corpus_v2 import load_corpus
    from camix_director.policy_replay_v2 import replay_policy
    from camix_director.train_v2 import train
    root,doc,cfg,_ = stage_fixture(tmp_path,comparison_reason='continuity')
    corpus = root/'runs/corpus.json'
    atomic_json(corpus,doc)
    with pytest.raises(ValueError,match='sealed test'):
        ranker.train_reviewed(root,corpus,root/'runs/audit',allow_synthetic=True)
    doc['entries'] = doc['entries'][:2]
    atomic_json(corpus,doc)
    with pytest.raises(ValueError,match='synthetic'):
        ranker.train_reviewed(root,corpus,root/'runs/audit')
    init = AestheticProbe.__init__
    monkeypatch.setattr(AestheticProbe,'__init__',lambda self,r:init(self,r,SimpleNamespace(detect=lambda frame:(None,None))))
    monkeypatch.setattr(ranker,'space',lambda:{'fixture':True})
    report = ranker.train_reviewed(root,corpus,root/'runs/audit',epochs=2,allow_synthetic=True)
    assert report['qualification']=='synthetic_smoke_only' and report['coefficients']['cut']>0
    assert not report['professional_evidence']
    event = load_corpus(root,doc,True)[1]
    cp,_ = train(root,doc,root/'runs/policy',cfg,epochs=1,allow_synthetic=True)
    args = root,cp,event.index,event.cache_id
    base = replay_policy(*args,root/'runs/regular')
    reviewed = replay_policy(*args,root/'runs/review',aesthetic_checkpoint=root/'runs/audit/aesthetic.pt')
    extra = reviewed.pop('aesthetic')
    assert reviewed==base and extra['measured']==base['ticks'] and not extra['policy_input']
    assert not extra['training_media_overlap'] and (root/'runs/review/shot-audit.csv').is_file()


def test_web_requires_separate_single_use_confirmation(tmp_path):
    manager = SimpleNamespace(root=tmp_path)
    out = tmp_path/'job'
    file = tmp_path/'runs/v2/aesthetic.pt'
    file.parent.mkdir(parents=True)
    file.touch()
    for payload in [dict(kind='v2_stage_replay',aesthetic_checkpoint=str(file),checkpoint=str(file),index=str(file)),
                    dict(kind='v2_stage_aesthetic-train',corpus=str(file))]:
        for flag in (False,'true',1):
            with pytest.raises(ValueError):
                make_job(manager,dict(payload,confirm_aesthetic=flag),out)
        job = make_job(manager,dict(payload,confirm_aesthetic=True),out)
        assert job['args'].count('--confirm-aesthetic')==1
    with pytest.raises(ValueError):
        make_job(manager,dict(kind='v2_stage_shadow',confirm_aesthetic=True,aesthetic_checkpoint=str(file)),out)


def test_replay_refuses_synthetic_transfer_and_seen_validation_media(tmp_path,monkeypatch):
    from camix_director import aesthetic_audit_v2 as review
    model = tmp_path/'test.pt'
    model.touch()
    info = dict(qualification='synthetic_smoke_only',training_media=['a'*64])
    monkeypatch.setattr(review,'load_head',lambda _: (np.zeros(len(FIELDS)),info))
    manifest = dict(source='real',cameras=[dict(video_sha256='a'*64)],split='validation')
    with pytest.raises(ValueError,match='Synthetic'):
        review.ReplayAudit(tmp_path,model,manifest)
    info['qualification'] = 'reviewed_visual_research'
    with pytest.raises(ValueError,match='training video'):
        review.ReplayAudit(tmp_path,model,manifest)
