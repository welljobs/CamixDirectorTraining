from copy import deepcopy
from pathlib import Path
import json
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import torch

from camix_director.bundle_v2 import verify_bundle
from camix_director.contracts_v2 import load_json
from camix_director.corpus_v2 import load_corpus
from camix_director.live_v2 import BaseCapture,Capture,LiveDirector
from camix_director.monitor_v2 import Monitor
from camix_director.rehearsal_v2 import open_rehearsal,rehearse,stream
from camix_director.train_v2 import train
from camix_director.web import make_server
from camix_director.web_core import JobManager
from stages_v2_helpers import stage_fixture

REPORT='runs/v2/p5/rehearsal.json'


@pytest.fixture(scope='module')
def rehearsal(tmp_path_factory):
    root,corpus,cfg,_ = stage_fixture(tmp_path_factory.mktemp('p5'))
    cp,_ = train(root,corpus,root/'runs/v2/main',cfg,epochs=1,allow_synthetic=True)
    event = load_corpus(root,corpus,True)[-1]
    out = (root/REPORT).parent
    doc = rehearse(root,cp,event.index,event.cache_id,out,index_path=event.index_path,
                    encoder=root/'runs/test-encoder/best.pt')
    return root,cp,event,doc


def packet(rehearsal):
    root,cp,event,_ = rehearsal
    source = stream(root,event.index,event.header,(root/REPORT).parent/'review/value-trace.jsonl')
    p,scene,_,_ = next(source)
    source.close()
    p.update(current_program='cam_a', held_seconds=0.)
    return p


def test_sealed_rehearsal_and_export(rehearsal):
    root,cp,e,doc = rehearsal
    folder,index,header,review,trace,verified = open_rehearsal(root,REPORT)
    assert doc==verified and review['index_sha256']==e.index['index_sha256']
    assert doc['recorded_pgm']['ticks']==12 and doc['production_status']=='blocked'
    assert doc['adapter_ms']['p95']>=doc['adapter_ms']['p50']>0
    assert doc['int8_storage']['selected'] is False and not doc['live_rtc_verified']
    assert not doc['production_approved'] and not doc['execute_allowed']
    assert len(doc['drills'])==4 and all(d['passed'] for d in doc['drills'].values())
    b=verify_bundle(folder,doc['bundle_id'])
    assert not b['requires_external_features']
    assert set(['encoder.pt','policy.pt','export/FeatureDirectorStep.pt','compact.pt'])<=set(b['files'])
    assert b['files']['policy.pt']==review['checkpoint_sha256']
    assert load_json(folder/'export/export-report.json')['parity_passed']


@pytest.mark.parametrize('file', ['bundle/compact.pt','bundle/policy.pt','bundle/export/FeatureDirectorStep.pt',
                                  'review/value-trace.jsonl','review/replay-report.json','rehearsal.json'])
def test_refuse_stale_files_before_preview(rehearsal,file,tmp_path):
    root,_,_,_ = rehearsal
    out = root/'runs/v2'/('tampered-'+tmp_path.name)
    shutil.copytree((root/REPORT).parent,out)
    if file=='rehearsal.json':
        p=out/file
        doc = load_json(p)
        doc['production_approved']=True
        p.write_text(json.dumps(doc))
    else:
        with (out/file).open('ab') as f:
            f.write(b' ')
    with pytest.raises(ValueError):
        open_rehearsal(root,str(out/'rehearsal.json'))


def test_stop_before_publish_and_refuse_overwrite(rehearsal,tmp_path):
    root,cp,e,_ = rehearsal
    stop = tmp_path/'stop'
    stop.touch()
    target=root/'runs/v2/stop'
    with pytest.raises(InterruptedError):
        rehearse(root,cp,e.index,e.cache_id,target,index_path=e.index_path,stop_file=stop)
    assert not (target/'rehearsal.json').exists()
    with pytest.raises(FileExistsError):
        rehearse(root,cp,e.index,e.cache_id,(root/REPORT).parent,index_path=e.index_path)


def test_source_generation_clock_fault_and_override(rehearsal,monkeypatch):
    _,cp,_,_=rehearsal
    p=packet(rehearsal)
    def new():
        return LiveDirector(cp,p['camera_ids'],p['generation'])
    a=new()
    with pytest.raises(ValueError,match='generation'):
        a.step(dict(p,generation='other'))
    with pytest.raises(ValueError,match='order'):
        a.step(dict(p,camera_ids=p['camera_ids'][::-1]))
    assert a.step(p,operator_override=True)['selected_camera'] is None
    with pytest.raises(ValueError,match='Duplicate'):
        a.step(p)
    with pytest.raises(ValueError,match='halted'):
        a.step(p)
    r=new().step(p,now_s=1.)
    assert r['reason']=='manual_expired' and r['valid_until_s'] is None and not r['selected_camera']
    a=new()
    def fail(*args):
        raise RuntimeError('injected inference error')
    monkeypatch.setattr(a.actor.model,'forward',fail)
    r=a.step(p)
    assert r['halted'] and r['reason']=='manual_model_fault' and r['selected_camera'] is None
    with pytest.raises(ValueError,match='halted'):
        a.step(p)


def test_raw_rgb_and_pcm_recovery(rehearsal):
    root,cp,e,_=rehearsal
    m=e.manifest
    def make(backup):
        actor=LiveDirector(cp,e.header['camera_ids'],e.index['media_identity'],backup=backup)
        return BaseCapture(root,(root/REPORT).parent/'bundle/encoder.pt',actor)
    capture=make('cam_b')
    black=Capture(np.zeros((40,60,3),np.uint8),.5,.5)
    valid=Capture(np.full((40,60,3),80,np.uint8),.5,.5)
    audio=Capture(np.full(4000,.2,np.float32),.5,.5)
    args=(.5,m['clock'],'cam_a',2.,{'cam_a':black,'cam_b':valid},{'cam_b':audio})
    r=capture.step(*args)
    assert r['reason']=='signal_fallback' and r['selected_camera']=='cam_b'
    assert r['black_cameras']==['cam_a'] and r['capture_to_suggestion_ms']>=r['step_ms']
    assert make(None).step(*args)['reason']=='manual_no_approved_backup'
    assert make('cam_b').step(*args,operator_override=True)['selected_camera'] is None
    with pytest.raises(ValueError):
        capture.step(.75,m['clock'],'cam_b',.25,{'cam_b':Capture(valid.data,.75,.9)}, {})
    r=capture.step(1.,m['clock'],'cam_b',.5,{}, {})
    assert not r['eligible_video'] and r['selected_camera'] is None
    r=capture.step(1.5,m['clock'],'cam_b',1.,{'cam_b':Capture(valid.data,1.5,1.5)}, {})
    assert r['selected_camera']=='cam_b'
    with pytest.raises(ValueError):
        capture.step(2.,m['clock'],'cam_b',1.5,{}, {'cam_a':Capture(np.zeros(3999,np.float32),2.,2.)})


def test_monitor_uses_actual_pgm_rejects_stale_or_out_of_order_requests(rehearsal):
    root,_,_,_=rehearsal
    m=Monitor(root)
    params=dict(path=REPORT,backup='cam_b')
    first=m.post('open',params)
    info=m.post('open',params)
    def step(tick,program='cam_a',lost=(),manual=False,session=info['session']):
        return m.post('step',dict(session=session,program=program,program_since=0.,tick=tick,
                                  unavailable=list(lost),operator_override=manual))
    with pytest.raises(ValueError):step(0,session=first['session'])
    with pytest.raises(ValueError):step(1)
    with pytest.raises(ValueError):step(0,manual='false')
    with pytest.raises(ValueError):step(0,lost=['not-a-slot'])
    r=step(0,lost=['cam_a'])
    assert r['selected_camera']=='cam_b' and r['reason']=='signal_fallback'
    assert not {'scene_observations','visual','audio_rms','model_state'}&r.keys()
    with pytest.raises(ValueError):step(0)
    r=step(1,'cam_a',manual=True)
    assert r['reason']=='operator_override' and r['source_current_program']=='cam_a'
    r=step(2,'cam_b',lost=['cam_a','cam_b'])
    assert r['selected_camera'] is None and r['eligible_video']==[]
    for i in range(3,info['ticks']):
        r=step(i,'cam_b')
    assert r['done'] and not r['execute_allowed'] and m.session is None
    with pytest.raises(ValueError):step(0)


def test_monitor_auth_and_worker_spec(rehearsal,tmp_path):
    root,cp,e,_=rehearsal
    manager=JobManager(root,system={'devices':[]})
    server=make_server(manager,0,'p5-test-token')
    th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
    base='http://127.0.0.1:'+str(server.server_port)
    def post(action,p,token='p5-test-token'):
        req=urllib.request.Request(base+'/api/studio/v2/monitor/'+action,data=json.dumps(p).encode(),
            headers={'X-Camix-Token':token,'Content-Type':'application/json'})
        return json.load(urllib.request.urlopen(req,timeout=10))
    try:
        spec=dict(kind='v2_stage_replay',checkpoint=str(cp),index=e.index_path,cache_id=e.cache_id,rehearsal=True)
        assert '--rehearsal' in manager._spec(spec,tmp_path)['args']
        with pytest.raises(ValueError):manager._spec(dict(spec,rehearsal='true'),tmp_path)
        with pytest.raises(ValueError):manager._spec(dict(spec,kind='v2_stage_shadow'),tmp_path)
        for suffix in ('','.js','.css'):
            assert urllib.request.urlopen(base+'/v2-monitor'+suffix).status==200
        with pytest.raises(urllib.error.HTTPError) as ex:post('open',dict(path=REPORT),'')
        assert ex.value.code==403
        s=post('open',dict(path=REPORT))['session']
        first=post('step',dict(session=s,tick=0,program='cam_a',program_since=0.,operator_override=True,unavailable=[]))
        assert first['reason']=='operator_override' and first['selected_camera'] is None
        assert post('close',dict(session=s))['closed']
    finally:
        server.shutdown();server.server_close();th.join();manager.close()
