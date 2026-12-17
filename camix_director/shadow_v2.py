"""Local feature-packet boundary and recorded shadow suggestions; no network/TAKE."""
from pathlib import Path
import json
import time
import numpy as np

from .annotations_v2 import bind_media
from .contracts_v2 import canonical, data_path
from .features_v2 import cache_header, iter_features
from .decision_v2 import DECISION_VERSION
from .policy_io_v2 import checkpoint_hash
from .policy_replay_v2 import feature_packet
from .policy_runtime_v2 import StreamingDirector
from .prepare_v2 import validate_index
from .runtime import atomic_json
from .storage import digest_file


def packets_from_event(root,index,cache_id,output,*,scene_guard=False,stop_file=None):
    validate_index(index);m=index['document']['manifest'];bind_media(root,m,verify=True)
    header=cache_header(root,cache_id)
    if header['identity']['index_sha256']!=index['index_sha256']:raise ValueError('Packet export index/cache mismatch')
    if type(scene_guard) is not bool:
        raise ValueError('Explicit scene processing flag required')
    probe_id=None
    if scene_guard:
        from .scene_probe_v2 import SceneProbe
        from .contracts_v2 import fingerprint
        if header['decision_hz']<1.:
            raise ValueError('Scene safety requires at least one video decision per second')
        if 'shared_mix' not in header['identity']:
            raise ValueError('Scene protection needs shared-mix features')
        probe=SceneProbe(root)
        probe_id=fingerprint(probe.spec)
    path=data_path(root,str(output),exists=False)
    if path.exists():raise ValueError('Packet output exists')
    path.parent.mkdir(parents=True,exist_ok=True);partial=path.with_suffix('.partial')
    current=m['initial_program'];last_cut=0.;position=0
    with partial.open('w',encoding='utf-8') as out:
        for chunk,arrays in iter_features(root,cache_id):
            if scene_guard:
                observations=probe.observe(m['cameras'],arrays,m['clock']['delay_s'],stop_file)
            for local,t in enumerate(arrays['times']):
                while position<len(m['program_events']) and m['program_events'][position]['time_s']<t:
                    cut=m['program_events'][position]
                    if cut['camera_id']!=current:current,last_cut=cut['camera_id'],cut['time_s']
                    position+=1
                packet=feature_packet(index,header,arrays,local,current,float(t)-last_cut,index['media_identity'])
                if scene_guard:
                    packet.update(scene_probe_id=probe_id,scene=observations[local])
                out.write(canonical(packet)+'\n')
    bind_media(root,m,verify=True);partial.replace(path)
    return dict(path=path.relative_to(Path(root).resolve()).as_posix(),sha256=digest_file(path),packets=index['ticks'],
                scene_probe_id=probe_id,availability_source='declared_offline_offsets_NOT_live_RTC_capture',execute_allowed=False)


def _strict_line(raw):
    def invalid(v):raise ValueError('Non-finite packet JSON')
    def unique(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate packet JSON key')
            result[key]=value
        return result
    return json.loads(raw,parse_constant=invalid,object_pairs_hook=unique)


def run_shadow(root,checkpoint,input_path,output,min_hold_s=2.,min_probability=0.,stop_file=None,confirm_aligned_mics=False,*,scene_plan=None,rhythm=False):
    source=data_path(root,str(input_path));actor=StreamingDirector(checkpoint,min_hold_s,min_probability)
    if actor.model.config.aligned_mics and confirm_aligned_mics is not True:
        raise ValueError('Confirm each recorded microphone is aligned with one camera')
    from .rhythm_v2 import optional_rhythm
    timing=optional_rhythm(rhythm,actor,scene_plan)
    guarded=spec=counts=None
    if scene_plan is not None:
        from .scene_guard_v2 import GuardedDirector,SceneStats
        guarded=GuardedDirector(actor,scene_plan)
        spec=scene_plan.specification()
        counts=SceneStats()
    confirmed_order=None
    source_hash=digest_file(source);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise ValueError('Choose empty recorded shadow output')
    latencies=[];count=0;started=time.monotonic();partial=output/'suggestions.partial'
    no_video=faults=fallback=untracked=0
    with source.open('rb') as packets,partial.open('w',encoding='utf-8') as out:
        while True:
            raw=packets.readline(4*1024*1024+1)
            if not raw:break
            if len(raw)>4*1024*1024:raise ValueError('Oversized feature packet')
            if stop_file and Path(stop_file).exists():raise InterruptedError('Recorded shadow stopped; no final acceptance report')
            packet=_strict_line(raw)
            if actor.model.config.aligned_mics and count==0:
                confirmed_order=list(packet['camera_ids'])
                confirmed_generation=packet['generation']
            if actor.model.config.aligned_mics and packet['generation']!=confirmed_generation:
                raise ValueError('Reconfirm microphone mapping for a new generation in a separate recording')
            begin=time.perf_counter()
            if guarded:
                if count==0:
                    scene_generation=packet['generation']
                if packet['generation']!=scene_generation or packet.pop('scene_probe_id',None)!=spec['probe_id']:
                    raise ValueError('Missing or changed scene observations/generation; re-confirm camera roles')
                scene=packet.pop('scene',None)
                result=guarded.step(packet,scene)
                if timing:
                    timing.apply(packet,result)
                counts.add(result)
            else:
                result=actor.step(packet,confirmed_mic_order=confirmed_order)
            elapsed=(time.perf_counter()-begin)*1000
            if len(latencies)<10000:latencies.append(elapsed)
            no_video+=not result['eligible_video']
            faults+=bool(result['media_faults'])
            fallback+=result['reason']=='signal_fallback'
            untracked+=int(result['selected_track_missing'])
            out.write(canonical(result)+'\n');count+=1
    if not count:raise ValueError('No shadow packets')
    if digest_file(source)!=source_hash:raise ValueError('Shadow packet file changed during run')
    path=output/'suggestions.jsonl';partial.replace(path)
    report=dict(format='camix_recorded_shadow_v2',checkpoint_sha256=checkpoint_hash(checkpoint),feature_space_id=actor.checkpoint['feature_space_id'],
                input_sha256=source_hash,suggestions_sha256=digest_file(path),packets=count,elapsed_s=time.monotonic()-started,
                decision_version=DECISION_VERSION,no_valid_video_ticks=no_video,media_fault_ticks=faults,fallback_count=fallback,
                rhythm=timing.report(motion=False) if timing else None,
                scene_guard=spec,scene_counts=dict(counts.counts) if counts else None,
                shared_mix=actor.model.config.shared_mix,unverified_program_ticks=untracked,
                aligned_mics_confirmed=actor.model.config.aligned_mics and confirm_aligned_mics is True,
                cpu_adapter_step_ms_p50=float(np.percentile(latencies,50)),cpu_adapter_step_ms_p95=float(np.percentile(latencies,95)),
                timing_sample='first_10000_steps_only; excludes_capture_network_decode_and_encoder',
                live_rtc_verified=False,probability_calibrated=False,qualification=actor.checkpoint['qualification'],
                production_approved=False,execute_allowed=False,
                warning='Recorded feature-packet shadow only; no real RTC source adapter, no mixer control, no target-device SLO acceptance')
    atomic_json(output/'shadow-report.json',report);return report
