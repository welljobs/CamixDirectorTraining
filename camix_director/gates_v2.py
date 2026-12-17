"""Research-stage evidence checks. Never manufactures professional/production approval."""
from pathlib import Path

from .contracts_v2 import load_json
from .decision_v2 import DECISION_VERSION
from .policy_io_v2 import checkpoint_hash, load_policy
from .runtime import atomic_json
from .storage import digest_file
from .v2 import artifact_path


def assess(root,checkpoint,evaluation,output=None,export_report=None,shadow_report=None,quality_evaluation=None):
    model,p=load_policy(checkpoint);sha=checkpoint_hash(checkpoint)
    ev=load_json(artifact_path(root,str(evaluation)));checks=[]
    def add(name,passed,detail):checks.append(dict(name=name,passed=bool(passed),detail=detail))
    add('evaluation_identity',ev.get('format')=='camix_policy_evaluation_v2' and ev.get('checkpoint_sha256')==sha
        and ev.get('decision_version')==DECISION_VERSION and ev.get('split')=='test' and ev.get('independent') is True
        and ev.get('feature_space_id')==p['feature_space_id'],'Evaluation must identify this policy checkpoint')
    provenance=ev.get('data_provenance',[]);ids={r.get('original_event_id') for r in provenance}
    seen_ids={r['original_event_id'] for r in p['seen_data']};seen_media={h for r in p['seen_data'] for h in r['media_hashes']}
    independent=bool(provenance) and not(ids&seen_ids) and not any(set(r.get('media_hashes',[]))&seen_media for r in provenance)
    add('independent_events',independent and len(ids)>=3,f'{len(ids)} original events; >=3 is a project research floor, not statistical/professional certification')
    reviewed=bool(provenance) and all(r.get('source')=='real' and r.get('split')=='test' and r.get('review')
                                      and r['review'].get('content_sha256')==r.get('content_sha256') for r in provenance)
    trained=any(r.get('split')=='train' and r.get('source')=='real' and r.get('review') for r in p['seen_data'])
    add('real_reviewed_data',reviewed and trained and p['qualification']=='trained_research_unqualified',
        'Real reviewed training and evaluation required. Weak speaker labels do not qualify. Reviewer identity remains self-declared')
    ablations=['video_content_muted','memory_reset_each_step']
    if model.config.shared_mix:
        ablations.extend(['audio_muted','speaker_muted'])
    if model.config.perception:
        ablations.append('perception_muted')
    for key in ablations:
        difference=ev.get('contributions',{}).get(key)
        add(key+'_contribution',difference is not None and difference>0,'Mean across-event contribution '+str(difference)+'; positive is not statistical significance')
    expected = {(uid,policy) for uid in ids for policy in ('learned','hold_valid','audio_rms','audio_ema')}
    loops = {}
    verified = bool(ids)
    for row in ev.get('closed_loop',[]):
        try:
            key = (row['original_event_id'], row['policy'])
            path = artifact_path(root,row['report_path'])
            actual = load_json(path)
            verified &= (key not in loops and digest_file(path)==row['report_sha256']
                         and actual == {k:v for k,v in row.items() if k not in ('report_path','report_sha256')}
                         and actual.get('scene_guard') is None and actual.get('rhythm') is None and actual.get('activity') is None
                         and actual.get('decision_version')==DECISION_VERSION
                         and actual.get('feature_space_id')==p['feature_space_id']
                         and actual.get('checkpoint_sha256')==sha and actual.get('execute_allowed') is False
                         and digest_file(path.parent/'value-trace.jsonl')==actual['trace_sha256'])
            loops[key] = actual
        except (ValueError,OSError,KeyError):
            verified=False
    verified &= set(loops)==expected
    margins = []
    labels = {r['original_event_id']:r for r in provenance}
    switch_ok = coverage_ok = verified
    if verified:
        for uid in ids:
            comparisons = [loops[uid,k] for k in ('learned','hold_valid','audio_rms','audio_ema')]
            learned = comparisons[0]
            for row in comparisons:
                verified &= (row.get('index_sha256')==labels[uid].get('index_sha256')
                             and row.get('original_event_id')==uid and row.get('split')=='test'
                             and row.get('source_content_sha256')==labels[uid].get('content_sha256')
                             and (not model.config.aligned_mics or row.get('aligned_mics_confirmed') is True)
                             and row.get('cache_id')==labels[uid].get('cache_id')
                             and row.get('minimum_hold_s')==learned.get('minimum_hold_s')
                             and row.get('minimum_probability')==0 and row.get('absolute_ticks')==learned.get('absolute_ticks'))
            rates = [row.get('absolute_camera_rate') for row in comparisons]
            if all(rate is not None for rate in rates) and learned.get('absolute_ticks',0)>0:
                margins.append(rates[0]-max(rates[1:]))
            switch = learned.get('switch_metrics',{})
            switch_ok &= (switch.get('tp',0)>0 and (switch.get('f1') or 0)>=.5)
            coverage_ok &= learned.get('no_valid_video_ticks')==0 and learned.get('event_coverage_rate')==1.
    if model.config.shared_mix:
        add('shared_program_review',verified and all(loops[uid,'learned'].get('unverified_program_runs_2s')==0 for uid in ids),
            'No unresolved 2-second gaps in selected speaker-track evidence; absence need not imply an empty shot')
    add('closed_loop_trace_identity',verified,'All matched reports, paths, event indexes and traces must agree')
    add('closed_loop_baselines',verified and len(margins)==len(ids) and sum(margins)>0 and min(margins)>=0,
        'Beat the best matched baseline on average and do not regress on any event. Margins '+str(margins))
    add('closed_loop_switch',verified and switch_ok,'Each event needs positive cut evidence and unambiguous tick F1 >= 0.5 (research floor)')
    add('closed_loop_coverage',verified and coverage_ok,'Each event needs marked events covered and no video outage')
    if export_report:
        exp=load_json(artifact_path(root,str(export_report)))
        add('policy_export_parity',exp.get('format')=='camix_policy_export_v2' and exp.get('checkpoint_sha256')==sha
            and exp.get('feature_space_id')==p['feature_space_id'] and exp.get('decision_version')==DECISION_VERSION
            and exp.get('parity_passed') is True and exp.get('execute_allowed') is False,
            'Policy-step parity only, not encoder/app/device acceptance')
    else:add('policy_export_parity',False,'Missing same-checkpoint export report')
    if shadow_report:
        shadow_path=artifact_path(root,str(shadow_report))
        sh=load_json(shadow_path)
        trace=shadow_path.parent/'suggestions.jsonl'
        add('recorded_shadow',sh.get('format')=='camix_recorded_shadow_v2' and sh.get('checkpoint_sha256')==sha
            and sh.get('scene_guard') is None and sh.get('rhythm') is None
            and sh.get('packets',0)>0 and sh.get('execute_allowed') is False and sh.get('no_valid_video_ticks')==0
            and sh.get('feature_space_id')==p['feature_space_id'] and sh.get('decision_version')==DECISION_VERSION
            and (not model.config.aligned_mics or sh.get('aligned_mics_confirmed') is True)
            and trace.is_file() and digest_file(trace)==sh.get('suggestions_sha256'),
            'Recorded feature-packet boundary, not a live RTC trial')
    else:add('recorded_shadow',False,'Missing recorded shadow evidence')
    if quality_evaluation:
        q=load_json(artifact_path(root,str(quality_evaluation)))
        valid_quality=False
        try:
            from .quality_v2 import load_quality
            quality_path=artifact_path(root,q['quality_checkpoint']);_,quality_payload=load_quality(quality_path)
            prior_ids={r['original_event_id'] for r in quality_payload['seen_data']}
            prior_media={h for r in quality_payload['seen_data'] for h in r['media_hashes']}
            qdata=q.get('data_provenance',[])
            summary=q.get('summary',{})
            valid_quality=(q.get('format')=='camix_clip_quality_evaluation_v2' and q.get('independent') is True
                and len({r['original_event_id'] for r in qdata})>=3 and summary.get('ranked_comparisons',0)>=3
                and (summary.get('pair_accuracy') or 0)>.5 and q.get('qualification')==quality_payload['qualification']
                and quality_payload['feature_space_id']==p['feature_space_id']
                and q.get('feature_space_id')==p['feature_space_id'] and digest_file(quality_path)==q['checkpoint_sha256']
                and q.get('qualification')!='synthetic_smoke_only' and bool(qdata)
                and all(r['source']=='real' and r['split']=='test' and r.get('review') and r['original_event_id'] not in prior_ids and not(set(r['media_hashes'])&prior_media) for r in qdata))
        except (ValueError,OSError,KeyError):pass
        add('offline_quality_model_evaluation',valid_quality,'Same-space quality checkpoint, >=3 independent reviewed real test events, >=3 ranked pairs, accuracy >0.5. Research floor only.')
    else:add('offline_quality_model_evaluation',False,'Missing independent quality-model evaluation')
    result=dict(format='camix_research_gates_v2',checkpoint_sha256=sha,status='offline_research_candidate' if all(c['passed'] for c in checks) else 'blocked',checks=checks,
                production_approved=False,execute_allowed=False,
                missing_production_evidence=['Independent qualified-director blind assessment','Audited encoder/training provenance and multi-scene generalization',
                                             'Probability calibration on independent real events','Complete encoder+policy+adapter target-device latency/thermal/fault acceptance',
                                             'Real RTC shadow acceptance, operator takeover and rollback review'],
                warning='Even all research checks passing never authorizes live programme control.')
    if output:
        path=Path(output)
        if path.exists():raise ValueError('Gate report exists')
        atomic_json(path,result)
    return result
