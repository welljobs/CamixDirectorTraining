"""Re-evaluate the frozen shared-mix candidate on the same development meeting only."""
from pathlib import Path
import argparse
import time
import torch

from .ami_originals import CONFIG,validate_entry
from .ami_shared_v2 import empty_output,read_shared
from .ami_pretrain_v2 import CLOCK
from .config import ModelConfig
from .contracts_v2 import load_json,fingerprint
from .data import read_pack
from .runtime import atomic_json
from .scene_probe_v2 import SceneProbe,identity
from .storage import digest_file


def validation(inputs):
    manifest,batches=read_shared(inputs)
    packs=[p for p in manifest['packs'] if p['split']=='validation']
    if len(packs)!=4 or any(p['session']!='ES2008a' for p in packs):
        raise ValueError('Expected the four validation clips')
    return manifest,list(zip(packs,batches['validation']))


def prepare(root,inputs,output):
    manifest,events=validation(inputs)
    empty_output(output)
    base=root/'data/ami_originals_576'
    sources=load_json(base/'source-manifest.json')['entries']
    torch.set_num_threads(4)
    engine=SceneProbe(root)
    checked=set()
    clips=[]
    for pack,sample in events:
        stem=pack['stem']
        _,meta=read_pack(base/'prepared_224_4x60'/(stem+'.npz'),ModelConfig(**CONFIG),allow_weak=True)
        if meta['session_id']!='ES2008a' or meta['split']!='validation' or meta['pack_sha256']!=pack['source_sha256']:
            raise ValueError('Validation pack source mismatch')
        cams=[]
        for who in 'ABCD':
            source=next(s for s in sources if s['meeting']=='ES2008a' and s['agent']==who and s['kind']=='video')
            path=base/validate_entry(source)
            digest=source['sha256']
            if (digest not in pack['media_hashes'] or digest!=meta['source_media_sha256'][who]['video']
                    or (path not in checked and digest_file(path)!=digest)):
                raise ValueError('Validation media changed')
            checked.add(path)
            cams.append(dict(id=who,video=path.relative_to(root).as_posix(),video_sha256=digest,
                             video_delay_s=0.,video_offset_s=meta['source_start_seconds']))
        start=time.monotonic()
        observations=engine.observe(cams,sample,0.)
        elapsed=time.monotonic()-start
        p=output/(stem+'.json')
        atomic_json(p,dict(stem=stem,cameras=cams,observations=observations))
        clips.append(dict(stem=stem,sha256=digest_file(p),compute_s=elapsed))
        print(stem,round(elapsed,2),flush=True)
    atomic_json(output/'scene-manifest.json',dict(clips=clips,inputs=fingerprint(manifest),probe=engine.spec,
                                                production_approved=False,execute_allowed=False))


def review(inputs,scenes,checkpoint,output):
    """Replay the same frozen policy; no real wide feed exists in this four-closeup set."""
    from .scene_guard_v2 import SceneGuard,ScenePlan,validate_scene,MANUAL,FALLBACK
    from .policy_runtime_v2 import StreamingDirector
    from .features_v2 import ARRAY_FIELDS
    from .cutlist_v2 import shots,save_shots
    from collections import Counter
    import csv
    import numpy as np
    manifest,events=validation(inputs)
    spec=load_json(scenes/'scene-manifest.json')
    if (spec['probe']!=identity() or spec['inputs']!=fingerprint(manifest)
            or [p['stem'] for p,_ in events]!=[x['stem'] for x in spec['clips']]):
        raise ValueError('Scene evidence provenance mismatch')
    torch.set_num_threads(1)
    actor=StreamingDirector(checkpoint,min_hold_s=2.)
    cfg=actor.checkpoint
    if (cfg['qualification']!='weak_ami_only' or cfg['feature_space_id']!=manifest['feature_space_id']
            or not actor.model.config.shared_mix or cfg['corpus_sha256']!=spec['inputs']):
        raise ValueError('Expected corresponding shared-mix policy')
    empty_output(output)
    ids=list('ABCD')
    metrics={}
    edits=[]
    rows=[]
    for mode in ('unchanged','manual_only','simulated_covers'):
        plan=ScenePlan(covers=ids if mode=='simulated_covers' else ())
        guard=SceneGuard(plan)
        counts=Counter()
        for (pack,a),record in zip(events,spec['clips']):
            stem=pack['stem']
            path=scenes/(stem+'.json')
            if digest_file(path)!=record['sha256']:
                raise ValueError('Changed scene observations')
            scene=load_json(path)
            if len(scene['observations'])!=len(a['times']) or scene['stem']!=stem:
                raise ValueError('Incomplete scene observations')
            for initial in ids:
                current=initial
                previous=None
                last=float(a['times'][0])
                cuts=[]
                gaps=0
                for i,observation in enumerate(scene['observations']):
                    t=float(a['times'][i])
                    packet={k:a[k][i].tolist() for k in ARRAY_FIELDS[1:]}
                    packet.update(format='camix_feature_packet_v2',generation=mode+'-'+stem+'-'+initial,
                                  clock=CLOCK,feature_space_id=manifest['feature_space_id'],event_time_s=t,
                                  camera_ids=ids,current_program=current,style_features=[0.]*3,held_seconds=t-last)
                    validate_scene(packet,observation)
                    raw=actor.step(packet)
                    result=guard.apply(packet,observation,dict(raw))
                    statuses=result['scene_states']
                    if mode=='unchanged':
                        result=raw
                    selected=result['selected_camera']
                    # Count what remains on air if the operator does NOT respond to abstention.
                    actual=selected or current
                    status=statuses[actual]
                    cut=actual!=current
                    stale=status in ('likely_empty','likely_departed')
                    k=ids.index(actual)
                    camera=observation['cameras'][actual]
                    low=(camera['quality']=='ok' and camera['person']<.2 and camera['face']<.5
                         and not a['visual'][i,k,-1])
                    counts['ticks']+=1
                    counts['vacant_ticks']+=int(stale)
                    counts['instant_low_ticks']+=int(low)
                    counts['missing_track_ticks']+=int(not a['visual'][i,k,-1])
                    counts['body_without_track_ticks']+=int(not a['visual'][i,k,-1] and camera['person']>=.6)
                    counts['unsafe_cuts']+=int(cut and status!='occupied')
                    counts['cuts']+=int(cut)
                    counts['rapid_returns']+=int(cut and actual==previous and t-last<=3.)
                    counts['fallbacks']+=int(result['reason'] in FALLBACK)
                    counts['manual_ticks']+=int(selected is None)
                    gaps+=int(selected is None)
                    y=a['weak_speaker'][i]
                    target=ids[y.argmax()] if np.isfinite(y).all() else None
                    if target:
                        counts['labelled']+=1
                        counts['actual_hits']+=int(actual==target)
                        counts['selected_hits']+=int(selected==target)
                        if a['visual'][i,ids.index(target),-1]:
                            counts['tracked']+=1
                            counts['tracked_hits']+=int(actual==target)
                    rows.append(dict(mode=mode,clip=stem,initial=initial,time_s=t,pgm=current,proposed=raw['selected_camera'],
                                     selected=selected,actual_if_no_response=actual,reason=result['reason'],status=status,
                                     immediate_low=int(low),weak_speaker=target,**{cid:statuses[cid] for cid in ids}))
                    if cut:
                        cuts.append(dict(time_s=t,camera_id=actual))
                        previous,current,last=current,actual,t
                if mode=='simulated_covers' and initial=='A' and not gaps:
                    edits.extend(dict(clip=stem,initial=initial,**r) for r in shots(scene['cameras'],initial,cuts,60.))
        metrics[mode]=dict(counts,guard_enabled=mode!='unchanged',mean_vacant_s=counts['vacant_ticks']*.5/4,
                           mean_instant_low_s=counts['instant_low_ticks']*.5/4,
                           mean_cuts=counts['cuts']/4,mean_rapid_returns=counts['rapid_returns']/4,
                           speaker_match=counts['actual_hits']/counts['labelled'],
                           suggestion_match=counts['selected_hits']/counts['labelled'],
                           tracked_match=counts['tracked_hits']/counts['tracked'],plan=plan.specification())
        print(mode,metrics[mode]['mean_vacant_s'],metrics[mode]['speaker_match'],flush=True)
    def table(name,data):
        path=output/name
        with path.open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(data)
        return digest_file(path)
    timeline=table('timeline.csv',rows)
    issues=table('interventions.csv',[r for r in rows if r['mode']=='simulated_covers' and
                                      (r['reason'] in FALLBACK+(MANUAL,'scene_target_blocked','scene_recovery_hold')
                                       or r['immediate_low'])])
    edit=save_shots(output/'A-start-preview.csv',edits) if len({r['clip'] for r in edits})==4 else None
    report=dict(format='camix_ami_scene_diagnostic_v2',checkpoint_sha256=digest_file(checkpoint),results=metrics,
                scene_manifest_sha256=digest_file(scenes/'scene-manifest.json'),timeline_sha256=timeline,
                intervention_sha256=issues,preview=edit,minimum_hold_s=2.,probe_compute_s=sum(x['compute_s'] for x in spec['clips']),
                wide_recorded=False,independent_test=False,execute_allowed=False,production_approved=False,
                warning='Single validation meeting. Simulated cover permission for ABCD, not wide or director approval. Vacancy is a detector proxy. Abstentions retain actual PGM.')
    atomic_json(output/'validation-report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-weak',action='store_true',required=True)
    sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    cmd=sub.add_parser('review')
    cmd.add_argument('--scenes',type=Path,required=True)
    cmd.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    root=Path.cwd()
    if any(not p.resolve().is_relative_to(root/'runs/v2') for p in vars(args).values() if isinstance(p,Path)):
        parser.error('Use project runs/v2 paths')
    if args.mode=='prepare':
        prepare(root,args.inputs,args.output)
    else:
        review(args.inputs,args.scenes,args.checkpoint,args.output)
