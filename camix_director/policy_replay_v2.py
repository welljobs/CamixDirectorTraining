"""Causal full-event learned/baseline replay, with raw/protected decisions apart."""
from pathlib import Path
import numpy as np

from .annotations_v2 import bind_media
from .contracts_v2 import canonical, number
from .corpus_v2 import feature_space_id
from .data_v2 import policy_targets
from .perception_schema_v2 import TIME_FIELDS
from .decision_v2 import DECISION_VERSION, SmoothedAudio, switch_summary
from .features_v2 import cache_header, iter_features
from .policy_io_v2 import checkpoint_hash
from .policy_runtime_v2 import StreamingDirector
from .prepare_v2 import IntervalCursor, validate_index
from .runtime import atomic_json
from .storage import digest_file


def match_cuts(reference, proposed, tolerance=.5):
    """Maximal ordered one-to-one time matches; PGM is a reference, not a label."""
    i=j=matches=destinations=0
    errors=[]
    while i<len(reference) and j<len(proposed):
        error=proposed[j]['time_s']-reference[i]['time_s']
        if error < -tolerance:
            j+=1
        elif error > tolerance:
            i+=1
        else:
            errors.append(abs(error))
            destinations+=reference[i]['camera_id']==proposed[j]['camera_id']
            matches+=1
            i+=1
            j+=1
    counts=dict(cut_tp=matches,cut_fp=len(proposed)-matches,cut_fn=len(reference)-matches)
    summary=switch_summary(counts)
    summary.pop('tn')
    return dict(summary,tolerance_s=tolerance,matched_destination_count=destinations,
                mean_absolute_offset_s=sum(errors)/matches if matches else None,
                reference='recorded_program_not_expert_ground_truth')


def feature_packet(index, header, arrays, local, current, held, generation):
    result = dict(format='camix_feature_packet_v2', event_time_s=float(arrays['times'][local]),
                  clock=index['document']['manifest']['clock'], generation=generation,
                  feature_space_id=feature_space_id(header), camera_ids=header['camera_ids'],
                  current_program=current, held_seconds=float(held),
                  style_features=[index['document']['manifest']['style'].get(k,0.) for k in ('pace','reaction_bias','detail_bias')])
    for key in ('visual', 'audio_rms', 'video_mask', 'audio_mask', 'video_end_s', 'video_available_s', 'audio_end_s', 'audio_available_s'):
        result[key] = arrays[key][local].tolist()
    if 'perception' in header['identity']:
        for key in TIME_FIELDS:
            result[key] = arrays[key][local].tolist()
    return result


def replay_policy(root, checkpoint, index, cache_id, output, min_hold_s=2., min_probability=0.,
                  policy='learned', stop_file=None, confirm_aligned_mics=False, *, scene_plan=None, rhythm=False,
                  activity_checkpoint=None, activity_cameras=None, aesthetic_checkpoint=None,
                  narrative_checkpoint=None, narrative_cameras=None, timing_checkpoint=None, episode_checkpoint=None,
                  fusion_checkpoint=None):
    validate_index(index)
    if policy not in ('learned', 'hold_valid', 'audio_rms', 'audio_ema'):
        raise ValueError('Unknown matched-information replay policy')
    min_hold_s = number(min_hold_s, 'minimum hold', 0, 60)
    actor = StreamingDirector(checkpoint, min_hold_s, min_probability)
    header = cache_header(root, cache_id)
    if header['identity']['index_sha256'] != index['index_sha256'] or feature_space_id(header) != actor.checkpoint['feature_space_id']:
        raise ValueError('Policy replay encoder/index identity mismatch')
    m = index['document']['manifest'];bind_media(root, m, verify=True)
    if actor.model.config.aligned_mics:
        tracks={c['audio_sha256'] for c in m['cameras']}
        if confirm_aligned_mics is not True or None in tracks or len(tracks)!=len(m['cameras']):
            raise ValueError('Confirm distinct one-to-one microphone tracks in camera order before replay')
    previous_manual=False
    from .rhythm_v2 import optional_rhythm
    timing=optional_rhythm(rhythm,actor,scene_plan)
    from .activity_v2 import EventCoverage,ActivityReplay
    coverage=EventCoverage(m['events']) if index['document']['review'] else None
    activity=None
    if activity_checkpoint is not None or activity_cameras is not None:
        if (activity_checkpoint is None or not activity_cameras or not timing or min_probability!=0.
                or policy!='learned'):
            raise ValueError('Activity replay needs explicit model, cameras, scene rhythm and zero probability threshold')
    narrative=trial=None
    if any(v is not None for v in (narrative_checkpoint,narrative_cameras,timing_checkpoint,episode_checkpoint,fusion_checkpoint)):
        if (narrative_checkpoint is None or not narrative_cameras or activity_checkpoint is None
                or not activity_cameras or not timing or min_probability!=0. or policy!='learned'):
            raise ValueError('Narrative review needs P2 activity, scene rhythm, explicit cameras and zero probability threshold')
        from .activity_v2 import check_cameras
        narrative_cameras=check_cameras(narrative_cameras,[c['id'] for c in m['cameras']])
        if fusion_checkpoint is not None and len(set(narrative_cameras)&set(activity_cameras))<2:
            raise ValueError('Fusion needs at least two cameras approved for both P2 and P4')
    guarded_actor=scene_spec=scene_counts=None
    if scene_plan is not None:
        from .scene_guard_v2 import GuardedDirector,SceneStats
        from .scene_probe_v2 import SceneProbe
        if policy!='learned':
            raise ValueError('Do not mix protected and unprotected matched baselines')
        if header['decision_hz']<1.:
            raise ValueError('Scene safety requires at least one video decision per second')
        guarded_actor=GuardedDirector(actor,scene_plan)
        scene_plan.check(header['camera_ids'])
        scene_spec=scene_plan.specification()
        scene_counts=SceneStats()
        probe=SceneProbe(root)
        if timing:
            from .reaction_v2 import ReactionProbe
            reaction=ReactionProbe(root)
            if activity_checkpoint is not None:
                activity=ActivityReplay(root,m,activity_checkpoint,activity_cameras,probe.people)
            if narrative_checkpoint is not None:
                from .narrative_v2 import NarrativeReplay
                narrative=NarrativeReplay(root,m,narrative_checkpoint,narrative_cameras,timing_checkpoint,episode_checkpoint,
                                          fusion_checkpoint,activity_cameras)
                if narrative.fusion and narrative.fusion.info['director']:
                    if narrative.fusion.heads!=dict(activity=activity.spec['checkpoint_sha256'],narrative=narrative.sha):
                        raise ValueError('Use the activity and narrative weights trained with this director')
                    if m['split']=='validation' and index['document']['review']:
                        from .director_trial_v2 import DirectorTrial
                        trial=DirectorTrial(checkpoint,min_hold_s,scene_plan,m,activity,narrative,header['decision_hz'])
    aesthetic = None
    if aesthetic_checkpoint is not None:
        from .aesthetic_audit_v2 import ReplayAudit
        aesthetic = ReplayAudit(root,aesthetic_checkpoint,m)
    picture_probe = aesthetic.probe if aesthetic else None
    if fusion_checkpoint is not None and picture_probe is None:
        from .aesthetic_probe_v2 import AestheticProbe
        picture_probe = AestheticProbe(root)
    output = Path(output);output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Policy replay output exists; choose an empty directory')
    current, last_cut = m['initial_program'], 0.
    ids = [c['id'] for c in m['cameras']]
    cuts=[];cut_count=0;guarded=0;no_video=0;scored=0;correct=0;covered=set();fallback=0
    smoother = SmoothedAudio()
    counts = dict(cut_tp=0, cut_fp=0, cut_tn=0, cut_fn=0)
    previous_camera = None
    issues=[]
    issue_count=0
    def flag(at,kind,source,target):
        nonlocal issue_count
        issue_count+=1
        if len(issues)<500:
            issues.append(dict(time_s=at,reason=kind,before=source,after=target))
    rapid_returns = faults = untracked_ticks = long_untracked = 0
    missing_since = missing_camera = None
    flagged = False
    absolute_count = absolute_correct = 0
    absolute_abstentions = action_abstentions = switch_abstentions = 0
    shots = IntervalCursor(m['shot_preferences']);events = IntervalCursor(m['events'])
    trace_path = output/'value-trace.jsonl';partial = output/'value-trace.partial'
    with partial.open('w', encoding='utf-8') as trace:
        for chunk, arrays in iter_features(root, cache_id):
            if picture_probe:
                frames=picture_probe.observe(m['cameras'],arrays,m['clock']['delay_s'],stop_file)
            if guarded_actor:
                observations=probe.observe(m['cameras'],arrays,m['clock']['delay_s'],stop_file)
                if timing:
                    motion=reaction.observe(m['cameras'],arrays,m['clock']['delay_s'],stop_file)
                    if activity:
                        blocks=activity.probe.observe(m['cameras'],arrays,m['clock']['delay_s'],stop_file)
            for local, time_s in enumerate(arrays['times']):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Policy replay cancelled; no final acceptance report')
                t=float(time_s);held=t-last_cut;input_program=current
                packet=feature_packet(index, header, arrays, local, current, held, index['media_identity'])
                pictures=next(frames) if picture_probe else None
                if guarded_actor:
                    result=guarded_actor.step(packet,observations[local])
                    if timing:
                        timing.apply(packet,result,motion[local])
                        if activity:
                            block=next(blocks)
                            sample=activity.tracks.step(t,block)
                            activity.review.apply(packet,result,sample)
                            if result['activity_return_review'] is not None:
                                flag(t,'activity_return_review',input_program,result['activity_return_review'])
                            if result['activity_intervention']:
                                flag(t,result['reason'],input_program,result['selected_camera'])
                            if narrative:
                                speech=narrative.apply(packet,result,sample,stop_file,pictures)
                                story=result['narrative']
                                if trial:
                                    alternative=trial.step(packet,observations[local],motion[local],sample,speech,pictures)
                                    story['isolated_trial']=alternative
                                    trial.compare(result['selected_camera'],alternative['choice'])
                                if story['held']:
                                    flag(t,'narrative_hold',story['before'],result['selected_camera'])
                                if story['blocked_reason']:
                                    flag(t,'narrative_'+story['blocked_reason'],input_program,story['before'])
                                if story['topic_review']:
                                    flag(t,'topic_review',input_program,None)
                                if story.get('episode_event') in ('reply_candidate','detail_candidate'):
                                    flag(t,story['episode_event'],input_program,None)
                                if story['reaction_review']:
                                    flag(t,'reaction_review',input_program,story['reaction_review'])
                        if result['rhythm_review']:
                            flag(t,result['reason'],input_program,result['pre_rhythm_camera'])
                        if result['unsupported_hold']:
                            flag(t,'unsupported_hold',input_program,None)
                        cue=result['reaction_cue']
                        if cue:
                            flag(t,cue['kind'],input_program,cue['camera'])
                    scene_counts.add(result)
                    if result['scene_intervention'] and (result['selected_camera'] is not None or not previous_manual):
                        flag(t,result['reason'],input_program,result['selected_camera'])
                    previous_manual=result['selected_camera'] is None
                else:
                    result=actor.step(packet,confirmed_mic_order=ids if confirm_aligned_mics is True else None)
                available=result['eligible_video']
                faults += bool(result['media_faults'])
                if policy != 'learned':
                    selected=raw=current if current in available else available[0] if available else None
                    reason='hold' if current in available else 'signal_fallback' if available else 'manual_intervention_no_video'
                    audible = {c: float(arrays['audio_rms'][local, ids.index(c)]) for c in result['eligible_audio']}
                    if policy == 'audio_ema':
                        candidate = smoother.select(t, audible, current)
                    elif policy == 'audio_rms' and audible:
                        candidate = max(audible, key=lambda c: (audible[c], c == current))
                    else:
                        candidate = current
                    if current in available and candidate != current:
                        raw = candidate
                        if held >= min_hold_s:
                            selected, reason = raw, 'non_learned_'+policy
                        else:
                            reason='experimental_guard'
                    result.update(raw_candidate_camera=raw,selected_camera=selected,reason=reason,
                                  raw_action_probability=None,switch_score=None,intent_distribution=None)
                    result['valid_until_s']=None  # a matched baseline is not a learned suggestion
                chosen=result['selected_camera']
                if actor.model.config.shared_mix:
                    missing = chosen is not None and not arrays['visual'][local,ids.index(chosen),-1]
                    result['selected_track_missing'] = bool(missing)
                    untracked_ticks += int(missing)
                    if not missing or chosen!=missing_camera:
                        missing_since,missing_camera,flagged = t,chosen if missing else None,False
                    if missing and not flagged and t-missing_since+1./header['decision_hz']>=2.:
                        flag(float(missing_since),'unverified_program_face',chosen,chosen)
                        long_untracked += 1
                        flagged = True
                if chosen is not None and chosen not in available:
                    raise ValueError('Execution guard returned an invalid camera')
                no_video+=not bool(available);guarded+=result['reason'] in ('experimental_guard','shared_speaker_unconfirmed');fallback+=result['reason']=='signal_fallback'
                if not available or result['reason']=='signal_fallback':
                    flag(t,result['reason'],input_program,chosen)
                if coverage:
                    coverage.add(t,chosen,available)
                # Refusing every difficult tick must not inflate the reported camera hit rate.
                if index['document']['review'] and (chosen is not None or (guarded_actor and available)):
                    active=shots.at(t)
                    valid = np.array([float(c in available) for c in ids])
                    target=policy_targets(m,t,input_program,valid,active,events.at(t))
                    # Fixed, context-independent labels for comparing different policies.
                    absolute = {c for r in active if r['context_program'] is None
                                and (r['cut_window_s'] is None or r['cut_window_s'][0]<=t<=r['cut_window_s'][1])
                                for c in r['acceptable_cameras']}
                    if absolute.intersection(available):
                        if fusion_checkpoint is not None:
                            narrative.fusion.comparison.add(chosen,result['narrative']['fusion'],absolute)
                        if trial:
                            trial.compare(chosen,alternative['choice'],absolute)
                        absolute_count += 1
                        absolute_correct += chosen in absolute
                        if chosen is None:
                            absolute_abstentions += 1
                        elif chosen not in absolute:
                            flag(t,'outside_reviewed_camera_set',input_program,chosen)
                    if input_program in available and target['switch_mask'] and chosen is None:
                        switch_abstentions += 1
                    elif input_program in available and target['switch_mask']:
                        expected = bool(target['switch_target'])
                        actual = chosen != input_program
                        counts['cut_'+('t' if actual == expected else 'f')+('p' if actual else 'n')] += 1
                    if target['action_annotated']:
                        scored+=1
                        if chosen is None:
                            action_abstentions+=1
                        else:
                            correct+=bool(target['policy_acceptable_cameras'][ids.index(chosen)])
                    for event in events.at(t):
                        if chosen in event['visible_cameras']:covered.add(event['id'])
                if chosen is not None and chosen!=current:
                    if chosen == previous_camera and held <= 3.:
                        rapid_returns+=1
                        flag(t,'rapid_return',input_program,chosen)
                    previous_camera = current
                    cut_count+=1
                    if len(cuts)<50000:cuts.append(dict(time_s=t,camera_id=chosen))
                    current,last_cut=chosen,t
                trace.write(canonical(result)+'\n')
                if aesthetic:
                    aesthetic.audit.add(t,chosen,result['reason'],pictures.get(chosen))
    bind_media(root,m,verify=True);partial.replace(trace_path)
    if index['document']['review']:
        for event in m['events']:
            if event['id'] not in covered:
                flag(event['start_s'],'missed_event',None,None)
    comparison=None
    unresolved=scene_counts.counts['unresolved_ticks'] if scene_counts else 0
    if not unresolved and index['document']['review'] and not m.get('trajectory_origin') and m['program_events'] and cut_count<=50000:
        comparison=match_cuts(m['program_events'],cuts)
    edit=None
    if policy=='learned' and not no_video and not unresolved and cut_count<=50000:
        from .cutlist_v2 import shots,save_shots
        try:
            rows=list(shots(m['cameras'],m['initial_program'],cuts,m['duration_s']))
        except ValueError:
            rows=[]
        if rows:
            edit=save_shots(output/'rough-cut.csv',rows)
    report=dict(format='camix_policy_replay_v2',checkpoint_sha256=checkpoint_hash(checkpoint),
                feature_space_id=actor.checkpoint['feature_space_id'],index_sha256=index['index_sha256'],
                source_content_sha256=index['document']['content_sha256'],media_identity=index['media_identity'],cache_id=cache_id,
                original_event_id=m['original_event_id'],source=m['source'],split=m['split'],clock=m['clock'],
                qualification=actor.checkpoint['qualification'],policy=policy,learned_policy=policy=='learned',
                aligned_mics_confirmed=actor.model.config.aligned_mics and confirm_aligned_mics is True,
                shared_mix=actor.model.config.shared_mix,unverified_program_ticks=untracked_ticks,
                unverified_program_runs_2s=long_untracked,
                ticks=index['ticks'],cut_count=cut_count,cuts_per_minute=cut_count*60/m['duration_s'],
                nominal_mean_shot_s=m['duration_s']/(cut_count+1),minimum_hold_s=min_hold_s,minimum_probability=min_probability,
                decision_version=DECISION_VERSION, media_fault_ticks=faults, rapid_returns_3s=rapid_returns,
                switch_metrics=switch_summary(counts), absolute_ticks=absolute_count,
                reference_cut_timing=comparison,review_issues=issues,review_issue_count=issue_count,
                rough_cut=edit,
                absolute_camera_rate=absolute_correct/absolute_count if absolute_count else None,
                probability_calibrated=False,guard_count=guarded,fallback_count=fallback,no_valid_video_ticks=no_video,
                annotated_ticks=scored,acceptable_camera_rate=correct/scored if scored else None,
                covered_event_ids=sorted(covered),event_coverage_rate=len(covered)/len(m['events']) if index['document']['review'] and m['events'] else None,
                absolute_abstentions=absolute_abstentions,action_abstentions=action_abstentions,
                switch_abstentions=switch_abstentions,
                activity=activity.report() if activity else None,
                narrative=narrative.report() if narrative else None,
                event_duration=coverage.report() if coverage else None,
                rhythm=timing.report(motion=True) if timing else None,
                scene_guard=scene_spec,scene_counts=dict(scene_counts.counts) if scene_counts else None,
                variant=dict(initial_program=m['initial_program'],cuts=cuts) if cut_count<=50000 and not unresolved else None,
                trace_sha256=digest_file(trace_path),production_approved=False,execute_allowed=False,
                warning='Offline simulated PGM; correlated ticks and coarse coverage are not professional blind assessment or live device latency.')
    if trial:
        report['director_trial']=trial.report(rapid_returns,unresolved)
    if aesthetic:
        report['aesthetic']=aesthetic.save(m,output)
    atomic_json(output/'replay-report.json',report)
    return report
