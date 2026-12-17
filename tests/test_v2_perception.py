from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from camix_director import perception_v2
from camix_director.ami_pretrain_v2 import read_weak
from camix_director.contracts_v2 import fingerprint
from camix_director.corpus_v2 import load_corpus
from camix_director.evaluate_v2 import evaluate
from camix_director.export_v2 import example_inputs
from camix_director.features_v2 import iter_features,cache_header
from camix_director.model_v2 import FeatureDirector,PolicyConfig
from camix_director.perception_schema_v2 import EXTRA_DIM,GROUPS,validate_perception
from camix_director.policy_replay_v2 import feature_packet,match_cuts
from camix_director.policy_runtime_v2 import StreamingDirector
from camix_director.stages_api_v2 import make_job,catalogue
from camix_director.stages_v2 import enhance_event
from camix_director.train_v2 import train
from stages_v2_helpers import stage_fixture


def spec(base,language):
    return dict(base_dim=base,language=language,groups=GROUPS,order=list(GROUPS))


class FixtureBackend:
    language='en'
    def __init__(self,root):
        self.root=root
        self.ends=[]

    def window(self,cams,end):
        self.ends.append(end)
        x=np.ones((len(cams),EXTRA_DIM),np.float32)
        x[:,:-len(GROUPS)]*=end
        return x,dict(end_s=end,compute_seconds=.01)


def test_observations_wait_for_slowest_source_and_never_use_future(tmp_path):
    backend=FixtureBackend(tmp_path)
    cams=[dict(audio=True,audio_delay_s=.5,video_delay_s=.2)]
    stream=perception_v2.WindowStream(backend,cams)
    a=dict(times=np.arange(0,6,.5),video_mask=np.ones((12,1)),visual=np.zeros((12,1,16)))
    a['video_mask'][8]=0
    stream.append(a,0.,lambda record:None)
    assert backend.ends==[2.,4.]
    assert a['perception_end_s'].flatten().tolist()==[-1.]*6+[2.,2.,-1.,2.,4.,4.]
    validate_perception(a,spec(16,'en'),a['times'][:,None])
    for field,value,reason in [('perception_available_s',4.,'future'),('perception_end_s',3.,'future')]:
        bad=deepcopy(a)
        bad[field][6]=value
        with pytest.raises(ValueError,match=reason):
            validate_perception(bad,spec(16,'en'),a['times'][:,None])
    a['visual'][0,0,16]=1.
    with pytest.raises(ValueError,match='Missing'):
        validate_perception(a,spec(16,'en'),a['times'][:,None])


def test_all_adapters_train_and_missing_groups_have_no_effect():
    cfg=PolicyConfig(visual_dim=16+EXTRA_DIM,perception=True,max_cameras=3,hidden_dim=16,layers=1)
    model=FeatureDirector(cfg).eval()
    args=list(example_inputs(cfg))
    args[0]=torch.randn_like(args[0])
    args[0][...,-len(GROUPS):]=1.
    model(*args)[1].sum().backward()
    assert all(layer[0].weight.grad.abs().sum()>0 for layer in model.adapters.values())
    args[0][...,-len(GROUPS):]=0.
    before=model(*args)
    args[0][...,16:]=0.
    assert all(torch.equal(a,b) for a,b in zip(before,model(*args)))


def test_aligned_microphone_prior_is_opt_in_and_zero_for_shared_audio():
    cfg=PolicyConfig(max_cameras=3,hidden_dim=16,layers=1,aligned_mics=True)
    model=FeatureDirector(cfg).eval()
    baseline=FeatureDirector(replace(cfg,aligned_mics=False)).eval()
    baseline.load_state_dict({k:v for k,v in model.state_dict().items() if k!='mic_weights'})
    args=list(example_inputs(cfg))
    args[1].fill_(.01)
    assert torch.allclose(model(*args)[0],baseline(*args)[0])
    args[1][0,0]=.1
    assert model(*args)[0]>baseline(*args)[0]
    args[3][0,2]=0.
    assert torch.allclose(model(*args)[0],baseline(*args)[0])
    with pytest.raises(ValueError,match='boolean'):
        replace(cfg,aligned_mics='true')


def test_enrichment_training_evaluation_and_streaming(tmp_path,monkeypatch):
    root,corpus,cfg,_=stage_fixture(tmp_path)
    monkeypatch.setattr(perception_v2,'specification',spec)
    monkeypatch.setattr(perception_v2,'verify_assets',lambda root:None)
    backend=FixtureBackend(root)
    out=root/'runs/v2'
    for i,entry in enumerate(corpus['entries']):
        base=entry['cache_id']
        report=enhance_event(root,entry['index'],base,'en',out/str(i)/'feature-report.json',backend=backend)
        assert report['windows']==2 and report['perception'] and report['feature_dim']==cfg.visual_dim+EXTRA_DIM
        assert 'perception' not in cache_header(root,base)['identity']
        entry['cache_id']=report['cache_id']
    assert backend.ends==[2.,4.]*3
    assert all(m['perception'] for m in catalogue(root)['members'])
    cfg=replace(cfg,visual_dim=cfg.visual_dim+EXTRA_DIM,perception=True)
    cp,report=train(root,corpus,out/'supervised',cfg,epochs=1,allow_synthetic=True)
    assert report['qualification']=='synthetic_smoke_only'
    ev=evaluate(root,cp,corpus,out/'eval',allow_synthetic=True)
    assert set(k+'_muted' for k in GROUPS)<=ev['contributions'].keys()
    assert len(ev['closed_loop'])==4
    event=load_corpus(root,corpus,True)[0]
    arrays=list(iter_features(root,event.cache_id))[1][1]
    actor=StreamingDirector(cp)
    p=feature_packet(event.index,event.header,arrays,2,'cam_a',2.5,'gen')
    bad=deepcopy(p)
    bad['perception_available_s'][0]+=1.
    with pytest.raises(ValueError,match='future'):
        actor.step(bad)
    bad=deepcopy(p)
    bad['visual'][0][-1]=0.
    with pytest.raises(ValueError,match='Missing'):
        actor.step(bad)
    assert not actor.step(p)['execute_allowed']
    sidecar=root/'.cache/v2/features'/event.cache_id/'perception.jsonl'
    with sidecar.open('a') as f:
        f.write('changed')
    with pytest.raises(ValueError,match='sidecar'):
        cache_header(root,event.cache_id)


def test_enrich_worker_rejects_unsafe_identity_and_requires_confirmation(tmp_path):
    manager=SimpleNamespace(root=tmp_path)
    index=tmp_path/'runs/v2/index.json'
    index.parent.mkdir(parents=True)
    index.write_text('{}')
    payload=dict(kind='v2_stage_enrich',index=str(index),cache_id='a'*64,language='zh',processing_confirmed=True)
    job=make_job(manager,payload,tmp_path/'worker')
    assert 'enrich' in job['args'] and 'zh' in job['args']
    for change in [dict(processing_confirmed='true'),dict(cache_id='../escape'),dict(language='--other')]:
        with pytest.raises(ValueError):
            make_job(manager,{**payload,**change},tmp_path/'worker')


def test_weak_validation_never_trains_and_test_pack_never_accepted(tmp_path,monkeypatch):
    monkeypatch.setattr(perception_v2,'specification',spec)
    space=dict(feature_dim=16+EXTRA_DIM,perception=spec(16,'en'))
    m=dict(feature_space=space,feature_space_id=fingerprint(space),encoder_sessions=['ES2002a'],human_reviewed=False,
           supervision='weak_single_speaker_transcript_all_four',validation_only=True,
           packs=[dict(stem='ES2009a_00',session='ES2009a',split='train')])
    with pytest.raises(ValueError,match='cannot train'):
        read_weak(tmp_path,m)
    with pytest.raises(ValueError,match='Unrecognized'):
        read_weak(tmp_path,m,validation_only=True)


def test_cut_time_comparison_is_one_to_one_and_checks_destination():
    def cut(t,c='a'):
        return dict(time_s=t,camera_id=c)
    x=match_cuts([cut(2),cut(5)],[cut(1.5),cut(2.1),cut(5.1,'b')])
    assert (x['tp'],x['fp'],x['fn'],x['matched_destination_count'])==(2,1,0,1)
    assert match_cuts([cut(2)],[])['f1']==0.


def test_microphone_order_deadline_and_diagnostics_are_fail_closed(tmp_path):
    from camix_director.policy_runtime_v2 import suggestion_current
    from camix_director.policy_replay_v2 import replay_policy
    root,corpus,cfg,_=stage_fixture(tmp_path)
    event=load_corpus(root,corpus,True)[0]
    cp,_=train(root,corpus,root/'runs/v2/aligned',replace(cfg,aligned_mics=True),epochs=1,allow_synthetic=True)
    actor=StreamingDirector(cp,diagnostic='video_content_muted')
    with pytest.raises(ValueError,match='Confirm'):
        replay_policy(root,cp,event.index,event.cache_id,root/'runs/v2/unsigned')
    for _,arrays in iter_features(root,event.cache_id):
        for i,t in enumerate(arrays['times']):
            packet=feature_packet(event.index,event.header,arrays,i,'cam_a',t,'g1')
            if not t:
                with pytest.raises(ValueError,match='order'):
                    actor.step(packet)
                with pytest.raises(ValueError,match='order'):
                    actor.step(packet,confirmed_mic_order=['cam_b','cam_a'])
            result=actor.step(packet,confirmed_mic_order=['cam_a','cam_b'])
            assert result['eligible_video'] and not result['execute_allowed']
            assert suggestion_current(result,'g1','cam_a',float(t))
            assert not suggestion_current(result,'g1','cam_b',float(t))
            assert not suggestion_current(result,'g2','cam_a',float(t))
            assert not suggestion_current(result,'g1','cam_a',float(t)+.5)
            assert not suggestion_current(result,'g1','cam_a',float(t),True)


def test_video_shot_list_non_destructive_frame_offsets_and_safe_cells(tmp_path):
    from camix_director.cutlist_v2 import save_shots,shots
    sources=[dict(id=k,video='data/demo.mp4',video_offset_s=offset,video_sha256='f'*64)
             for k,offset in [('a',10),('=b',20)]]
    cuts=[dict(camera_id='=b',time_s=1.5),dict(camera_id='=b',time_s=2.)]
    rows=list(shots(sources,'a',cuts,3))
    assert [(r['source_in_s'],r['source_out_s']) for r in rows]==[(10.,11.5),(21.5,23.)]
    path=tmp_path/'rough-cut.csv'
    assert save_shots(path,rows)['review_required']
    assert "'=b" in path.read_text()
    with pytest.raises(FileExistsError):
        save_shots(path,rows)
    with pytest.raises(ValueError):
        list(shots(sources,'a',list(reversed(cuts)),3))


def test_audio_rollback_and_skew_are_excluded_without_mutating_video():
    from camix_director.decision_v2 import MediaHealth
    health=MediaHealth()
    def sample(t,a):
        return dict(video_mask=np.ones((1,1)),audio_mask=np.ones((1,1)),visual=np.ones((1,1,4)),
                    video_end_s=np.array([[t]]),audio_end_s=np.array([[a]]),audio_rms=np.ones((1,1)))
    assert not health.filter(sample(1,1),['cam'],1)
    late=sample(1.1,.9)
    assert health.filter(late,['cam'],1.1)=={'cam':['backward_audio']}
    assert late['video_mask'].all() and not late['audio_mask'].any() and not late['audio_rms'].any()
    assert health.filter(sample(2,1.1),['cam'],2)=={'cam':['av_skew']}
