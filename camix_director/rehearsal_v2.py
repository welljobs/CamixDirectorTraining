"""Seal one P5 rehearsal after replay, paired storage comparison and fault drills."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from .annotations_v2 import bind_media
from .bundle_v2 import LIMITS, build_bundle, restore_compact, verify_bundle
from .contracts_v2 import fingerprint, load_json
from .corpus_v2 import feature_space_id
from .features_v2 import cache_header, iter_features
from .live_v2 import LiveDirector, unavailable
from .policy_replay_v2 import feature_packet, replay_policy
from .prepare_v2 import validate_index
from .runtime import atomic_json
from .scene_guard_v2 import ScenePlan
from .scene_probe_v2 import FORMAT as SCENE_FORMAT
from .shadow_v2 import _strict_line
from .storage import digest_file
from .v2 import artifact_path

FORMAT = 'camix_local_rehearsal_v2'


def check_stop(stop_file):
    if stop_file and Path(stop_file).exists():
        raise InterruptedError('Rehearsal cancelled; no completed rehearsal report')


def check_event(root, index, cache_id):
    validate_index(index)
    m = index['document']['manifest']
    if not m['license']['usage_confirmed']:
        raise ValueError('Confirm event usage before rehearsal')
    header = cache_header(root,cache_id)
    if (header['identity']['index_sha256']!=index['index_sha256'] or header['ticks']!=index['ticks']
            or header['camera_ids']!=[c['id'] for c in m['cameras']] or header['clock']!=m['clock']
            or header['decision_hz']!=index['config']['decision_hz']):
        raise ValueError('Rehearsal feature/index/slot mismatch')
    return header


def stream(root, index, header, trace):
    """Never send replay choices, labels or P4 scores to the causal adapter."""
    with trace.open('rb') as source:
        for _,arrays in iter_features(root,header['cache_id']):
            for i, t in enumerate(arrays['times']):
                raw = source.readline(4*1024*1024+1)
                if not raw or len(raw)>4*1024*1024:
                    raise ValueError('Missing or oversized replay trace entry')
                row = _strict_line(raw)
                if (row['generation']!=index['media_identity'] or row['event_time_s']!=float(t)
                        or any(row.get(k) is not v for k,v in LIMITS.items())
                        or row['selected_camera'] not in [None,*header['camera_ids']]):
                    raise ValueError('Replay observation identity mismatch')
                # Independent, frame-bound scene observations only. Scene state
                # and rhythm must be recomputed against actual preview feedback.
                scene = None
                if 'scene_observations' in row:
                    scene = dict(format=SCENE_FORMAT,cameras=row['scene_observations'])
                packet = feature_packet(index,header,arrays,i,None,0.,index['media_identity'])
                yield packet,scene,row['selected_camera'],row['reason']
        if source.read(1):
            raise ValueError('Trailing replay trace entries')


def director(folder, index, review, *, confirm_mics=False, backup=None):
    ids = [c['id'] for c in index['document']['manifest']['cameras']]
    spec = review['scene_guard']
    plan = None
    if spec:
        plan = ScenePlan(spec['safe_wide'],spec['covers'])
        if plan.specification()!=spec:
            raise ValueError('Scene guard version changed')
    return LiveDirector(folder/'policy.pt',ids,index['media_identity'],scene_plan=plan,
                        rhythm=review['rhythm'] is not None,min_hold_s=review['minimum_hold_s'],
                        min_probability=review['minimum_probability'],backup=backup,
                        confirmed_mic_order=ids if confirm_mics is True and review['aligned_mics_confirmed'] else None)


def drills(make, packet, scene):
    results = {}
    for case in ('manual_override','all_video_lost','expired','current_lost'):
        actor = make()
        p, s = deepcopy(packet), deepcopy(scene)
        current = p['current_program']
        options = {}
        if case=='manual_override':
            options['operator_override'] = True
        elif case=='expired':
            options['now_s'] = p['event_time_s']+p['clock']['delay_s']+1.
        else:
            unavailable(p,s,actor.ids if case=='all_video_lost' else [current])
        row = actor.step(p,scene=s,**options)
        chosen = row['selected_camera']
        if case=='current_lost':
            passed = chosen is None or (chosen!=current and chosen in row['eligible_video'])
        else:
            passed = chosen is None and row['reason']==dict(manual_override='operator_override',
                all_video_lost='manual_intervention_no_video',expired='manual_expired')[case]
        results[case] = dict(reason=row['reason'],selected_camera=chosen,passed=passed and not row['halted'])
    return results


def benchmark(root, index, header, trace, folder, review, stop_file):
    """Two independent recurrent states, identical external PGM (not model feedback)."""
    def make():
        return director(folder,index,review,confirm_mics=review['aligned_mics_confirmed'])
    fp, compact = make(), make()
    restore_compact(compact.actor,folder)
    m = index['document']['manifest']
    current,last_cut,pos = m['initial_program'],0.,0
    times = np.empty(index['ticks'],np.float32)
    counts = Counter()
    probe = None
    for i,(packet,scene,_,_) in enumerate(stream(root,index,header,trace)):
        check_stop(stop_file)
        t = packet['event_time_s']
        while pos<len(m['program_events']) and m['program_events'][pos]['time_s']<t:
            cut = m['program_events'][pos]
            if cut['camera_id']!=current:
                current,last_cut = cut['camera_id'],cut['time_s']
            pos+=1
        packet.update(current_program=current,held_seconds=t-last_cut)
        a = fp.step(packet,scene=scene)
        b = compact.step(packet,scene=scene)
        if a['halted'] or b['halted']:
            raise ValueError('Model fault during rehearsal')
        times[i] = a['step_ms']
        counts.update(ticks=1,manual=int(a['selected_camera'] is None),faults=int(bool(a['media_faults'])),
                      late=int(a['reason']=='manual_expired'),no_video=int(not a['eligible_video']),
                      different=int(a['selected_camera']!=b['selected_camera']),
                      raw_different=int(a['raw_candidate_camera']!=b['raw_candidate_camera']),
                      suggested_cuts=int(a['selected_camera'] not in (None,current)))
        if probe is None and current in a['eligible_video'] and a['selected_camera'] is not None:
            probe = deepcopy(packet),deepcopy(scene)
    if counts['ticks']!=index['ticks']:
        raise ValueError('Incomplete rehearsal')
    checks = drills(make,*probe) if probe else {}
    p50,p95,p99 = map(float,np.percentile(times,[50,95,99]))
    blockers = [name for name,flag in (
        ('no_valid_drill_sample',not checks), ('failed_drill',any(not r['passed'] for r in checks.values())),
        ('manual_or_unavailable',counts['manual']),('adapter_over_budget',p95>=min(500.,1000./header['decision_hz'])),
        ('no_cut_suggestions',not counts['suggested_cuts']),
        ('no_closed_loop_cuts',not review['cut_count']),
        ('unresolved_offline',review['no_valid_video_ticks'] or (review['scene_counts'] or {}).get('unresolved_ticks',0))
    ) if flag]
    return dict(recorded_pgm=dict(counts),drills=checks,engineering_blockers=blockers,
                adapter_ms=dict(p50=p50,p95=p95,p99=p99,scope='all FP32 feature steps; excludes media, network, encoders and UI'),
                int8_storage=dict(bytes=(folder/'compact.pt').stat().st_size,checkpoint_bytes=(folder/'policy.pt').stat().st_size,
                    differing_suggestions=counts['different'],differing_raw_choices=counts['raw_different'],
                    inference='dequantized_float32',selected=False))


def rehearse(root, checkpoint, index, cache_id, output, min_hold_s=2., min_probability=0., *,
             index_path, encoder=None, coreml=False, stop_file=None, **options):
    root = Path(root).resolve()
    output = artifact_path(root,str(output),False)
    if not output.is_relative_to(root/'runs/v2'):
        raise ValueError('Rehearsals must be kept under runs/v2')
    index_path = artifact_path(root,str(index_path))
    if load_json(index_path)!=index:
        raise ValueError('Select the exact indexed document')
    header = check_event(root,index,cache_id)
    check_stop(stop_file)
    folder = output/'bundle'
    output.mkdir(parents=True,exist_ok=False)
    bundle = build_bundle(root,folder,checkpoint,options,coreml=coreml,encoder=encoder)
    if bundle['feature_space_id']!=feature_space_id(header):
        raise ValueError('Bundle does not match event encoder')
    if bundle['qualification']=='synthetic_smoke_only' and index['document']['manifest']['source']!='synthetic':
        raise ValueError('Synthetic rehearsal model cannot be used on real media')
    for name in bundle['offline_heads']:
        options[name+'_checkpoint'] = folder/(name+'.pt')
    check_stop(stop_file)
    review = replay_policy(root,folder/'policy.pt',index,cache_id,output/'review',min_hold_s,min_probability,
                           stop_file=stop_file,**options)
    trace = output/'review/value-trace.jsonl'
    metrics = benchmark(root,index,header,trace,folder,review,stop_file)
    verify_bundle(folder,bundle['bundle_id'])
    bind_media(root,index['document']['manifest'],verify=True)
    if (digest_file(trace)!=review['trace_sha256'] or load_json(index_path)!=index
            or cache_header(root,cache_id)['content_sha256']!=header['content_sha256']):
        raise ValueError('Rehearsal inputs changed during run')
    check_stop(stop_file)
    report = dict(format=FORMAT, bundle_id=bundle['bundle_id'],qualification=bundle['qualification'],
                  scene_guard=review['scene_guard'],aligned_mics_confirmed=review['aligned_mics_confirmed'],
                  index=index_path.relative_to(root).as_posix(),index_sha256=index['index_sha256'],
                  source=review['source'],original_event_id=review['original_event_id'],split=review['split'],
                  cache_id=cache_id,cache_sha256=header['content_sha256'],offline_heads=bundle['offline_heads'],
                  replay_sha256=digest_file(output/'review/replay-report.json'),trace_sha256=review['trace_sha256'],
                  offline={k:review[k] for k in ('cut_count','rapid_returns_3s','absolute_camera_rate',
                      'event_coverage_rate','reference_cut_timing','review_issue_count')},
                  coreml=coreml,live_rtc_verified=False,production_status='blocked',
                  missing_evidence=['independent director review','live RTC and hardware SLO','long-run recovery and rollback'],
                  **metrics,**LIMITS)
    report['rehearsal_id'] = fingerprint(report)
    atomic_json(output/'rehearsal.json',report)
    return report


def open_rehearsal(root, path):
    """Resolve only a completed, workspace-bound run. Never execute serialized TorchScript from HTTP."""
    root = Path(root).resolve()
    path = artifact_path(root,path)
    if path.name!='rehearsal.json' or not path.is_relative_to(root/'runs/v2'):
        raise ValueError('Choose a completed V2 rehearsal')
    doc = load_json(path)
    if (doc.get('format')!=FORMAT or any(doc.get(k) is not v for k,v in LIMITS.items())
            or fingerprint({k:v for k,v in doc.items() if k!='rehearsal_id'})!=doc['rehearsal_id']):
        raise ValueError('Rehearsal identity mismatch')
    folder = path.parent/'bundle'
    bundle = verify_bundle(folder,doc['bundle_id'])
    index = load_json(artifact_path(root,doc['index']))
    header = check_event(root,index,doc['cache_id'])
    report_path = path.parent/'review/replay-report.json'
    trace = report_path.with_name('value-trace.jsonl')
    if (report_path.resolve()!=report_path or trace.resolve()!=trace or digest_file(report_path)!=doc['replay_sha256']
            or digest_file(trace)!=doc['trace_sha256']):
        raise ValueError('Rehearsal review or trace changed')
    review = load_json(report_path,limit=32*1024**2)
    if (review['format']!='camix_policy_replay_v2' or review['checkpoint_sha256']!=bundle['files']['policy.pt']
            or review['cache_id']!=header['cache_id'] or review['trace_sha256']!=doc['trace_sha256']
            or review['index_sha256']!=doc['index_sha256'] or index['index_sha256']!=doc['index_sha256']
            or header['content_sha256']!=doc['cache_sha256'] or feature_space_id(header)!=bundle['feature_space_id']
            or review['scene_guard']!=doc['scene_guard'] or review['aligned_mics_confirmed']!=doc['aligned_mics_confirmed']
            or review['media_identity']!=index['media_identity'] or any(review.get(k) is not v for k,v in LIMITS.items())):
        raise ValueError('Rehearsal inputs no longer match')
    bind_media(root,index['document']['manifest'],verify=True)
    return folder,index,header,review,trace,doc
