from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from camix_director.action_tracks_v2 import FIELDS
from camix_director.ami_narrative_v2 import crosscheck
from camix_director.fusion_model_v2 import INPUT, ROLES, Example, train_reviewed
from camix_director.fusion_v2 import FusionAudit
from camix_director.narrative_model_v2 import STEP, VIEW
from camix_director.stages_api_v2 import make_job
from camix_director.subject_balance_v2 import (BalancedFusion, compare, observations,
                                               sample_weights, subject_runs)


def features():
    x = torch.zeros(1,3,INPUT)
    x[0,0,len(FIELDS)] = .65
    x[0,1,len(FIELDS)] = -.5
    x[0,:2,VIEW-1] = 1.
    x[...,STEP:2*STEP] = x[...,:STEP]*.1
    return x,torch.ones(1,3,dtype=torch.bool)


class Base(nn.Module):
    def forward(self,x,valid,roles,held):
        # The only untracked camera has a strong prior.
        scores = torch.zeros((*valid.shape,len(ROLES)))
        scores[...,0] = 3.+x[...,0]
        scores[...,1] = x[...,1]
        return scores.masked_fill(~valid[...,None],-1e6),x[...,2],x[...,3]


def test_missing_track_recovery_preserves_intent_and_auxiliary_scores():
    x,valid = features()
    delta,active = observations(x,valid)
    assert active.tolist()==[[True,True,False]]
    torch.testing.assert_close(delta[...,0],delta[...,4])
    x[0,2,0] = 6.
    model = BalancedFusion(Base()).eval()
    base = model.base(x,valid,None,None)
    out = model(x,valid,None,None)
    assert out[0][0,2,0]<base[0][0,2,0]
    torch.testing.assert_close(base[0].logsumexp(1),out[0].logsumexp(1))
    torch.testing.assert_close(base[0][...,1:],out[0][...,1:])
    assert torch.equal(base[1],out[1]) and torch.equal(base[2],out[2])
    perm = [2,0,1]
    changed = model(x[:,perm],valid[:,perm],None,None)
    torch.testing.assert_close(changed[0],out[0][:,perm])
    for mode in ('one_track','flat','action','masked'):
        a,v = x.clone(),valid.clone()
        if mode=='one_track':
            a[0,0,VIEW-1] = 0
        elif mode=='flat':
            a[0,:,len(FIELDS)] = 0
        elif mode=='masked':
            v[0,0] = False
        else:
            a[0,1,1] = 16.
        assert torch.equal(model(a,v,None,None)[0],model.base(a,v,None,None)[0])


def row(t,c,clip='clip'):
    y = np.zeros((2,len(ROLES)),bool)
    y[c,0] = True
    return Example(np.zeros((2,INPUT),np.float32),np.ones(2,bool),y,clip=clip,t=t,period=.5)


def test_runs_censor_gaps_edits_ambiguous_targets_and_missing_tracks():
    rows = [row(i*.5,0) for i in range(8)]+[row(4.,1),row(4.5,1),row(5.5,0),row(6.,[0,1]),
                                              row(6.5,1),row(7.,0,'new')]
    changes = [(i,s) for i,s,changed in subject_runs(rows) if changed]
    assert changes==[(8,1)]
    accepted = torch.from_numpy(np.stack([r.accepted[:,0] for r in rows]))
    active = torch.ones_like(accepted)
    active[0,0] = False
    weights,info = sample_weights(rows,accepted,active)
    assert info['adjacent_changes']==1 and not weights[0] and not weights[11]
    assert weights[8]>weights[2] and weights.max()<=4
    before = torch.zeros(len(rows),dtype=torch.bool)
    after = before.clone()
    after[9] = True
    result = compare(rows,before,after)
    assert result['base']['delay_or_miss_s']==1 and result['balanced']['delay_or_miss_s']==.5
    assert result['balanced']['covered']==1
    with pytest.raises(ValueError,match='two subject slots'):
        sample_weights(rows[:8],accepted[:8],active[:8])


def test_leave_one_meeting_out_refuses_overlap_or_validation_input():
    packs = [dict(stem=s,split='train',session=s,media_hashes=['X']) for s in ('ES2006a','ES2007a')]
    with pytest.raises(ValueError,match='Repeated media'):
        crosscheck([row(0.,0,p['stem']) for p in packs],packs,{})
    with pytest.raises(ValueError,match='training meetings'):
        crosscheck([row(0.,0,'ES2008a')],packs,{})


def test_balance_training_is_explicit_and_not_a_replay_switch(tmp_path):
    root = tmp_path/'runs/v2'
    root.mkdir(parents=True)
    path = root/'corpus.json'
    path.write_text('{}')
    payload = dict(kind='v2_stage_fusion-train',corpus=str(path),confirm_narrative=True,confirm_aesthetic=True)
    def args(p):
        return make_job(SimpleNamespace(root=tmp_path),p,tmp_path/'job')['args']
    assert '--balance-subject' not in args(payload)
    assert '--balance-subject' in args(dict(payload,balance_subject=True))
    with pytest.raises(ValueError):
        args(dict(payload,balance_subject='true'))
    with pytest.raises(ValueError,match='only available'):
        args(dict(payload,balance_subject=True,kind='v2_stage_replay'))


def test_reviewed_subject_balance_uses_tracked_slots_and_reloads(tmp_path,monkeypatch):
    from camix_director import action_probe_v2,aesthetic_probe_v2,narrative_speech_v2,shared_mix_v2
    from camix_director.runtime import atomic_json
    from camix_director.stages_v2 import enhance_event
    from stages_v2_helpers import stage_fixture
    root,corpus,_,projects = stage_fixture(tmp_path,insert_intent='action',subject_change=True)
    items = [(e,p) for e,p in zip(corpus['entries'],projects) if p['manifest']['split']!='test']
    corpus['entries'] = [e for e,_ in items]
    out = root/'runs/v2'
    monkeypatch.setattr(shared_mix_v2,'asset_folder',lambda root:root)
    def encode(cameras,t,duration,stop_file=None):
        valid = t>=1.
        asd = np.zeros((len(t),len(cameras),6),np.float32)
        asd[valid,:,4:] = (.9,1.)
        asd[valid,0,0] = .4
        return dict(asd=asd,valid=valid,rms=.03*valid,end_s=t,available_s=t,elapsed_s=.01)
    for i,(e,p) in enumerate(items):
        report = enhance_event(root,e['index'],e['cache_id'],'auto',out/str(i)/'feature-report.json',
                               backend=SimpleNamespace(root=root,extract=encode),shared_mix=True)
        e['cache_id'] = report['cache_id']
        if p['manifest']['split']=='validation':
            manifest = p['manifest']
    atomic_json(out/'corpus.json',corpus)
    def blocks(cams,a,delay,stop):
        for t in a['times']:
            yield {c['id']:(t,[],0.,np.zeros((80,80),np.float32)) for c in cams}
    def pictures(cams,a,delay,stop):
        for _ in a['times']:
            yield {c['id']:dict.fromkeys(aesthetic_probe_v2.FRAME,0.) for c in cams}
    monkeypatch.setattr(action_probe_v2,'ActionProbe',lambda root:SimpleNamespace(observe=blocks))
    monkeypatch.setattr(aesthetic_probe_v2,'AestheticProbe',lambda root:SimpleNamespace(observe=pictures))
    monkeypatch.setattr(narrative_speech_v2,'SpeechProbe',lambda root,language:SimpleNamespace(read=lambda *args:None))
    report = train_reviewed(root,out/'corpus.json',out/'weights',epochs=2,allow_synthetic=True,balance_subject=True)
    assert report['balance_comparison']['base']['handoffs']==1
    assert report['balance_comparison']['training']['usable']==6
    for k in ('unbalanced','uniform_expert','full'):
        assert report['validation'][k]['ticks']==12
    audit = FusionAudit(out/'weights/fusion.pt','auto',['cam_a','cam_b'],manifest)
    assert isinstance(audit.model,BalancedFusion) and not audit.report()['execute_allowed']
    with pytest.raises(ValueError,match='two independent'):
        train_reviewed(root,out/'corpus.json',out/'calibrated',epochs=2,allow_synthetic=True,calibrate=True)
