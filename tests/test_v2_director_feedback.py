"""P6 end-to-end tests use synthetic clips only; no user projects are written."""
from copy import deepcopy
import json

import pytest
import torch

from camix_director.annotations_v2 import EventStore
from camix_director.corpus_v2 import load_corpus
from camix_director.features_v2 import extract
from camix_director.feedback_v2 import ManualTakes
from camix_director.monitor_v2 import Monitor
from camix_director.policy_io_v2 import load_policy
from camix_director.preference_v2 import director_rows
from camix_director.prepare_v2 import prepare_index
from camix_director.quality_compare_v2 import assess, check_holdout, compare, handoffs
from camix_director.rehearsal_v2 import rehearse
from camix_director.stages_api_v2 import catalogue, make_job
from camix_director.storage import digest_file
from camix_director.train_v2 import train
from camix_director.web_core import JobManager
from stages_v2_helpers import stage_fixture


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    root, corpus, cfg, _ = stage_fixture(tmp_path_factory.mktemp('p6'))
    cp, _ = train(root, corpus, root/'runs/v2/base', cfg, epochs=1, allow_synthetic=True)
    events = load_corpus(root, corpus, True)
    e = events[0]
    dest = root/'runs/v2/record'
    rehearse(root, cp, e.index, e.cache_id, dest, index_path=e.index_path)
    return root, corpus, cp, events


def take(root):
    monitor = Monitor(root)
    path = root/'runs/v2/record'
    info = monitor.post('open', dict(path=str(path/'rehearsal.json')))
    data = dict(session=info['session'], reviewer='fixture', reason='rhythm')
    assert info['record_allowed']
    lines = (path/'review/value-trace.jsonl').read_text().splitlines()
    for tick, line in enumerate(lines):
        other = 'cam_b' if json.loads(line)['selected_camera']=='cam_a' else 'cam_a'
        step = dict(session=info['session'], program=other, program_since=0., tick=tick,
                    operator_override=tick!=1, unavailable=['cam_a'] if tick==6 else [], record=tick!=0)
        if not tick:
            with pytest.raises(ValueError):
                monitor.post('step', dict(step, record='true'))
        result = monitor.post('step', step)
        if tick == 1:
            assert not result['recorded_ticks']
            with pytest.raises(ValueError):
                monitor.post('draft', data)
    assert monitor.session is None and result['done']
    assert result['recorded_ticks']==9 and result['differing_clips']==2
    with pytest.raises(ValueError):
        monitor.post('draft', dict(data, label='a'))
    with pytest.raises(ValueError):
        monitor.post('draft', dict(data, session='other'))
    response = monitor.post('draft', data)
    assert not response['reviewed'] and not response['execute_allowed']
    with pytest.raises(ValueError):
        monitor.post('draft', data)
    return EventStore(root).get(response['project_id'])


def test_monitor_to_review_to_actual_training_and_test(setup):
    root, corpus, cp, events = setup
    draft = take(root)
    m = draft['manifest']
    assert draft['review'] is None and m['shot_preferences']==[]
    assert m['trajectory_origin']['checkpoint_sha256']==digest_file(cp) and m['split']=='train'
    assert [(r['start_s'],r['end_s']) for r in m['comparisons']]==[(1.,3.),(3.5,6.)]
    assert all(r['label']=='uncertain' and r['reason_tags']==['rhythm'] for r in m['comparisons'])
    path = root/'runs/v2/new/index.json'
    with pytest.raises(ValueError, match='review'):
        prepare_index(root, draft, path, purpose='training', allow_synthetic=True)
    # Explicit review decisions, never derived from capture identity.
    for r, label in zip(m['comparisons'], ('a','tie')):
        r['label'] = label
    store = EventStore(root)
    with pytest.raises(ValueError, match='origin'):
        store.save(draft['id'], draft['revision'], dict(m,split='test'))
    with pytest.raises(ValueError, match='origin'):
        store.save(draft['id'], draft['revision'], {k:v for k,v in m.items() if k!='trajectory_origin'})
    edited = store.save(draft['id'], draft['revision'], m)
    reviewed = store.review(edited['id'], edited['revision'], 'fixture', True, True)
    idx = prepare_index(root, reviewed, path, decision_hz=2, chunk_steps=3, purpose='training', allow_synthetic=True)
    encoder = root/'runs/test-encoder/best.pt'
    header = extract(root, idx, 'v1_visual', str(encoder), digest_file(encoder))
    new = deepcopy(corpus)
    new['entries'][0] = dict(index=str(path), cache_id=header['cache_id'])
    before = digest_file(cp)
    new_cp, report = train(root, new, root/'runs/v2/finetuned', mode='director', teacher_checkpoint=cp,
                           epochs=2, allow_synthetic=True)
    stats = report['history'][0]['train']
    assert stats['by_reason']['rhythm']['ranked']==1 and stats['ties']==1
    assert stats['disagreement_steps']==9 and report['history'][0]['validation']['disagreement_steps']==5
    assert digest_file(cp)==before
    base = load_policy(cp)[1]
    candidate = load_policy(new_cp)[1]
    assert any(not torch.equal(w,candidate['model_state'][k]) for k,w in base['model_state'].items())
    assert all(p['split']!='test' for p in candidate['seen_data'])
    out = root/'runs/v2/paired'
    result = compare(root, cp, new_cp, new, out, allow_synthetic=True)
    assert result['original_events']==1 and result['events'][0]['candidate']['handoffs']==2
    assert result['heldout_preferences']['by_reason']['coverage']['ranked']==1
    assert result['heldout_preferences']['disagreement_steps']==5
    assert 'synthetic_only_diagnostic' in result['blockers'] and not result['ready_for_human_review']
    assert not result['execute_allowed'] and not result['production_approved']
    assert 'runs/v2/paired/director-comparison.json' in catalogue(root)['director_comparisons']
    with pytest.raises(ValueError, match='empty'):
        compare(root, cp, new_cp, new, out, allow_synthetic=True)
    with pytest.raises(ValueError, match='distinct'):
        compare(root, cp, cp, new, out, allow_synthetic=True)


def test_feedback_is_bounded_and_excludes_real_test_and_faults():
    report = dict(rehearsal_id='test', source='real', split='test')
    state = dict(halted=False, media_faults={}, eligible_video=['a','b'])
    def step(buffer, i, pgm='a', r=state):
        return buffer.observe(i, True, True, pgm, 'b', [], r)
    assert not step(ManualTakes('s','p',report),0)['recording']
    b = ManualTakes('s','p',dict(report,split='train'))
    assert not step(b,0,r=dict(state, media_faults={'b':'black'}))['recording']
    assert not step(b,1,pgm='c')['recording']
    assert not step(b,2,pgm='b')['differing_clips']
    for i in range(3,131):
        end = step(b,i)
    assert end['recorded_ticks']==128 and not end['recording'] and end['differing_clips']==1


@pytest.mark.parametrize('problem', ['tie', 'uncertain', 'subtick', 'no_reason', 'reversed'])
def test_review_requirements(setup, problem):
    e = deepcopy(setup[3][0])
    rows = e.manifest['comparisons']
    row = rows[0]
    if problem in ('tie', 'uncertain'):
        row['label'] = problem
    elif problem=='subtick':
        row['b']['cuts'][0]['time_s'] = 2.1
        row['b']['cuts'][1]['time_s'] = 2.2
    elif problem=='no_reason':
        row['reason_tags'] = []
    else:
        rows.append(dict(row,id='repeat',a=row['b'],b=row['a']))
    with pytest.raises(ValueError):
        director_rows(e)


def test_no_cut_or_early_hold_cannot_take_credit(setup):
    shots = setup[3][-1].manifest['shot_preferences']
    def score(cuts):
        current = 'cam_a'
        rows = []
        for t in range(6):
            chosen = cuts.get(t, current)
            rows.append(dict(event_time_s=t,source_current_program=current,selected_camera=chosen))
            current = chosen
        return handoffs(shots, rows)
    assert score({})['missed_handoffs']==2
    assert score({1:'cam_b',4:'cam_a'})['handoff_recall']==.5
    assert score({3:'cam_b',4:'cam_a'})['mean_handoff_lag_s']==.5
    assert score({3:'cam_b',4:'cam_a'})['handoff_recall']==1.
    metrics = dict(absolute_camera_rate=.8,absolute_ticks=12,rapid_returns_3s=0,cut_count=3,
                   event_coverage_rate=1.,no_valid_video_ticks=0,unverified_program_ticks=0,decision_version='test')
    blocks = assess(dict(metrics,**score({2:'cam_b',4:'cam_a'})),dict(metrics,cut_count=0,**score({})))
    assert {'no_cuts','no_correct_handoffs','worse_handoff_recall'}<=set(blocks)


def test_holdout_alias_and_missing_history(setup):
    _, _, cp, events = setup
    payload = load_policy(cp)[1]
    test = events[-1]
    check_holdout(payload,[test])
    with pytest.raises(ValueError, match='provenance'):
        check_holdout(dict(payload,seen_data=[]),[test])
    payload['seen_data'][0]['media_hashes'].append(test.manifest['cameras'][0]['video_sha256'])
    with pytest.raises(ValueError, match='overlaps'):
        check_holdout(payload,[test])


def test_p6_job_builder(setup,tmp_path):
    root, corpus, cp, _ = setup
    path = root/'runs/v2/corpus.json'
    path.write_text(json.dumps(corpus))
    manager = JobManager(root, system={'devices':[dict(id='cpu',available=True)]})
    p = dict(corpus=str(path),teacher_checkpoint=str(cp),allow_synthetic=True)
    a = make_job(manager, dict(p,kind='v2_stage_train',mode='director'), tmp_path)
    assert 'director' in a['args'] and '--teacher-checkpoint' in a['args']
    b = make_job(manager, dict(p,kind='v2_stage_director-compare',checkpoint=str(cp)), tmp_path)
    assert 'director-compare' in b['args'] and '--allow-synthetic' in b['args']
