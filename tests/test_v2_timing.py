"""P4.2 supervision boundaries, competing risks, and read-only integration."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director.narrative_model_v2 import SIZE
from camix_director.shot_timing_v2 import (IGNORE, Shot, TimingAudit, features, fit, forecast,
                                          labels, timeline, train_reviewed)
from camix_director.stages_api_v2 import catalogue, make_job


def shot(start,end,camera='A',role='subject',**kwargs):
    row = dict(id=str(start),start_s=start,end_s=end,acceptable_cameras=[camera],intent=role,
               cut_window_s=None,context_program=None)
    row.update(kwargs)
    return row


@pytest.mark.parametrize('role',['action','detail','reaction'])
def test_only_reviewed_roundtrip_is_a_return(role):
    rows = [shot(0,2),shot(2,4),shot(4,7,'B',role),shot(7,10)]
    a,b,c = timeline(rows[::-1])
    assert (a.start,a.end,a.outcome)==(0,4,'cut_in')
    assert b.outcome=='return' and c.outcome is None
    assert labels(a,1.5).tolist()==[0,0,1]+[IGNORE]*5
    assert labels(b,6.).tolist()==[2]+[IGNORE]*7
    assert labels(c,9.).tolist()==[IGNORE]*8
    assert labels(c,8.5).tolist()==[0]+[IGNORE]*7
    assert timeline(rows[:-1]+[shot(7,10,'C')])[1].outcome=='other_cut'
    assert timeline(rows[2:])[0].outcome is None


@pytest.mark.parametrize('kwargs',[dict(context_program='A'),dict(cut_window_s=[3.,3.1]),
                                   dict(acceptable_cameras=['A','B']),dict(intent='unknown')])
def test_no_cut_target_from_conditional_ambiguous_or_windowed_interval(kwargs):
    a,c = timeline([shot(0,3),shot(3,5,'B','detail',**kwargs),shot(5,7)])
    assert a.outcome is None and c.outcome is None
    assert labels(a,2.8)[0]==IGNORE


def test_exact_gaps_conflicts_and_same_camera_role_change_are_censored():
    for rows in ([shot(0,3),shot(3.01,5,'B','action')],
                 [shot(0,3),shot(2.99,5,'B','action')],
                 [shot(0,3),shot(3,5,'A','action')]):
        assert not any(s.outcome for s in timeline(rows))
    assert labels(Shot(0,12,'A','subject','cut_in'),0.).tolist()==[0]*8


def test_conditional_hazards_use_survival_and_bin_midpoints():
    p = torch.tensor([[[.5,.5,0.,0.],[.5,0.,.5,0.],[.5,0.,0.,.5]]])
    within,remaining = forecast(p)
    assert within[0].tolist()==[.25,.5,.25,0.]
    assert remaining.item()==pytest.approx(.5*.5+.25*1.5+.125*2.5+.125*3)
    assert within.sum()==1


def test_timing_context_is_symmetric_and_skips_unavailable_camera():
    state = np.arange(4*SIZE,dtype=np.float32).reshape(4,SIZE)
    valid = np.array([True,False,True,True])
    before = features(state,valid,0)
    state[1] = 1e8
    order = [3,2,0,1]
    assert np.array_equal(before,features(state[order],valid[order],2))
    assert features(state,valid,1) is None
    assert features(state,~valid,1) is None


def examples():
    rows = []
    for i in range(16):
        event = 'cut_in' if i%2==0 else 'return'
        x = np.zeros(SIZE*2,np.float32)
        x[i%2] = 1.
        duration = i%4+1.
        rows.append((x,labels(Shot(0.,duration,'A','subject',event),0.),duration))
    return dict(train=rows,validation=rows[::-1])


def train(output):
    return fit(examples(),output,'synthetic_smoke_only',dict(training_media=['a'*64]),epochs=3)


def test_optimizer_reload_separation_and_checkpoint_guards(tmp_path):
    path = tmp_path/'timing.pt'
    report = train(tmp_path)
    assert report['validation']['at_risk']==[16,12,8,4]
    assert report['constant']['evaluated_2s']==16 and report['horizon_s']==4
    with pytest.raises(ValueError,match='empty'):
        train(tmp_path)
    m = dict(source='synthetic',split='validation',cameras=[dict(video_sha256='b'*64,audio_sha256=None)])
    audit = TimingAudit(path,m,'auto')
    state,valid = np.zeros((2,SIZE),np.float32),np.ones(2,bool)
    assert audit.predict(state,~valid,0) is None
    result = audit.predict(state,valid,1)
    assert 0<=result['remaining_s']<=4
    assert sum(result['within_2s'].values())==pytest.approx(1.,abs=2e-6)
    assert result['within_2s']['other_cut']==0.
    assert audit.report()['scored_ticks']==1 and not audit.report()['execute_allowed']
    with pytest.raises(ValueError,match='Synthetic'):
        TimingAudit(path,dict(m,source='real'),'auto')
    with pytest.raises(ValueError,match='language'):
        TimingAudit(path,m,'en')
    m['cameras'][0]['audio_sha256']='a'*64
    with pytest.raises(ValueError,match='training source'):
        TimingAudit(path,m,'auto')
    cp = torch.load(path,weights_only=True)
    cp['production_approved'] = True
    torch.save(cp,path)
    with pytest.raises(ValueError,match='Incompatible'):
        TimingAudit(path,m,'auto')
    with pytest.raises(ValueError,match='changed'):
        audit.report()


def test_missing_returns_and_cancel_do_not_publish_artifacts(tmp_path):
    groups = examples()
    groups['train'] = groups['train'][::2]
    args = tmp_path/'output','synthetic_smoke_only',dict(training_media=['a'*64])
    with pytest.raises(ValueError,match='return'):
        fit(groups,*args)
    stop = tmp_path/'stop'
    stop.touch()
    with pytest.raises(InterruptedError):
        fit(examples(),*args,stop_file=stop)
    assert not list(args[0].iterdir())


def test_timing_refuses_test_before_cache_or_speech_processing(tmp_path):
    out = tmp_path/'runs/v2'
    out.mkdir(parents=True)
    (out/'test-index.json').write_text('{"document":{"manifest":{"split":"test"}}}')
    corpus = out/'corpus.json'
    corpus.write_text('{"entries":[{"index":"runs/v2/test-index.json"}]}')
    with pytest.raises(ValueError,match='sealed'):
        train_reviewed(tmp_path,corpus,out/'new')


def test_timing_jobs_share_p4_permissions_and_epoch_limits(tmp_path):
    root = tmp_path/'runs/v2'
    root.mkdir(parents=True)
    model = root/'timing.pt'
    model.touch()
    assert catalogue(tmp_path)['timings']==['runs/v2/timing.pt']
    def args(**payload):
        return make_job(SimpleNamespace(root=tmp_path),payload,tmp_path/'job')['args']
    for kind in ('timing-train','narrative-train'):
        p = dict(kind='v2_stage_'+kind,corpus=str(model))
        with pytest.raises(ValueError,match='Confirm'):
            args(**p)
        job = args(**p,confirm_narrative=True)
        assert job[job.index('--epochs')+1]=='50'
        with pytest.raises(ValueError):
            args(**p,confirm_narrative=True,epochs=501)
    for kind in ('shadow','replay','train'):
        with pytest.raises(ValueError,match='Confirm P4'):
            args(kind='v2_stage_'+kind,timing_checkpoint=str(model))


def test_reviewed_training_streams_across_chunks_with_no_future_or_program_targets(tmp_path,monkeypatch):
    from camix_director import action_probe_v2, narrative_speech_v2, shared_mix_v2
    from camix_director.runtime import atomic_json
    from camix_director.stages_v2 import enhance_event
    from stages_v2_helpers import stage_fixture
    root,corpus,_,projects = stage_fixture(tmp_path,insert_intent='action')
    entries = [e for e,p in zip(corpus['entries'],projects) if p['manifest']['split']!='test']
    corpus['entries'] = entries
    out = root/'runs/v2'
    path = out/'corpus.json'
    atomic_json(path,corpus)
    with pytest.raises(ValueError,match='shared waveform'):
        train_reviewed(root,path,out/'weights',allow_synthetic=True)
    monkeypatch.setattr(shared_mix_v2,'asset_folder',lambda root:root)
    def encode(cameras,t,duration,stop_file=None):
        valid = t>=1.
        return dict(asd=np.zeros((len(t),len(cameras),6),np.float32),valid=valid,
                    rms=.03*valid,end_s=t,available_s=t,elapsed_s=.01)
    for i,e in enumerate(entries):
        report = enhance_event(root,e['index'],e['cache_id'],'auto',out/str(i)/'feature-report.json',
                               backend=SimpleNamespace(root=root,extract=encode),shared_mix=True)
        e['cache_id'] = report['cache_id']
    atomic_json(path,corpus)
    def blocks(cams,a,delay,stop):
        for t in a['times']:
            yield {c['id']:(t,[],0.,np.zeros((80,80),np.float32)) for c in cams}
    monkeypatch.setattr(action_probe_v2,'ActionProbe',lambda root:SimpleNamespace(observe=blocks))
    monkeypatch.setattr(narrative_speech_v2,'SpeechProbe',
                        lambda root,language:SimpleNamespace(read=lambda *args:None))
    with pytest.raises(ValueError,match='synthetic'):
        train_reviewed(root,path,out/'weights')
    report = train_reviewed(root,path,out/'weights',epochs=1,allow_synthetic=True)
    assert report['qualification']=='synthetic_smoke_only'
    assert report['provenance']['transitions']['train']==dict(cut_in=1,other_cut=0,**{'return':1})
    assert report['validation']['evaluated_2s']==8 and report['horizon_s']==2
    from camix_director.episode_model_v2 import train_reviewed as train_episode
    episode = train_episode(root,path,out/'episode',epochs=1,allow_synthetic=True)
    assert episode['qualification']=='synthetic_smoke_only'
    # Only 0..3.5s have a label two seconds after publication in the 6s event.
    assert episode['validation']['full']['ticks']==8
    assert episode['band_ticks']['train']==[7,0,0,0]
    assert not episode['comparison']['improved']

    from camix_director import aesthetic_probe_v2
    from camix_director.fusion_model_v2 import train_reviewed as train_fusion
    def pictures(cams,a,delay,stop):
        for _ in a['times']:
            yield {c['id']:dict.fromkeys(aesthetic_probe_v2.FRAME,0.) for c in cams}
    monkeypatch.setattr(aesthetic_probe_v2,'AestheticProbe',lambda root:SimpleNamespace(observe=pictures))
    fusion = train_fusion(root,path,out/'fusion',epochs=1,allow_synthetic=True)
    assert fusion['qualification']=='synthetic_smoke_only'
    assert fusion['timing'] and fusion['forecast']
    assert fusion['validation']['full']['ticks']==12
    assert fusion['validation']['full']['timing']['ticks']==10
    assert fusion['validation']['full']['future_ticks']==8
