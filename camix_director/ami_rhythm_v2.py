"""Matched, development-only replay on four AMI close-ups. No expert or test claims."""
import argparse
from collections import Counter
import csv
from itertools import groupby
from pathlib import Path
import zipfile

import numpy as np
import torch

from .ami import active,word_intervals,ANNOTATION_SHA
from .ami_originals import validate_entry
from .ami_pretrain_v2 import CLOCK
from .ami_scene_v2 import validation
from .ami_shared_v2 import empty_output
from .contracts_v2 import fingerprint,load_json
from .cutlist_v2 import save_shots,shots
from .features_v2 import ARRAY_FIELDS
from .policy_runtime_v2 import StreamingDirector
from .reaction_v2 import ReactionProbe
from .runtime import atomic_json
from .scene_guard_v2 import SceneGuard,ScenePlan,validate_scene,FALLBACK
from .scene_probe_v2 import identity
from .storage import digest_file,metadata_only

IDS=list('ABCD')


def inputs_for_review(root,inputs,scenes):
    manifest,events=validation(inputs)
    spec=load_json(scenes/'scene-manifest.json')
    if (spec['probe']!=identity() or spec['inputs']!=fingerprint(manifest)
            or [p['stem'] for p,_ in events]!=[x['stem'] for x in spec['clips']]):
        raise ValueError('Scene provenance mismatch')
    base=root/'data/ami_originals_576'
    entries=load_json(base/'source-manifest.json')['entries']
    clips=[]
    checked={}
    for (pack,a),record in zip(events,spec['clips']):
        stem=pack['stem']
        path=scenes/(stem+'.json')
        if digest_file(path)!=record['sha256']:
            raise ValueError('Scene observations changed')
        scene=load_json(path)
        original=base/'prepared_224_4x60'/(stem+'.npz')
        meta=metadata_only(original)
        if (meta['session_id']!='ES2008a' or meta['split']!='validation'
                or digest_file(original)!=pack['source_sha256'] or scene['stem']!=stem
                or [c['id'] for c in scene['cameras']]!=IDS or len(scene['observations'])!=len(a['times'])):
            raise ValueError('Unexpected or incomplete validation clip')
        for cam in scene['cameras']:
            who=cam['id']
            source=next(e for e in entries if e['meeting']=='ES2008a' and e['agent']==who and e['kind']=='video')
            video=base/validate_entry(source)
            if video not in checked:
                checked[video]=digest_file(video)
            if (video!=root/cam['video'] or not video.resolve().is_relative_to(base/'raw/ES2008a')
                    or cam['video_delay_s']!=0 or cam['video_offset_s']!=meta['source_start_seconds']
                    or not checked[video]==cam['video_sha256']==source['sha256']==meta['source_media_sha256'][who]['video']
                    or cam['video_sha256'] not in pack['media_hashes']):
                raise ValueError('Unexpected camera mapping or media')
        clips.append((scene,a))
    return manifest,clips


def motion_spec(scenes):
    return dict(scenes_sha256=digest_file(scenes/'scene-manifest.json'),
                motion_code=digest_file(Path(__file__).with_name('reaction_v2.py')))


def prepare_motion(root,inputs,scenes,output):
    _,clips=inputs_for_review(root,inputs,scenes)
    empty_output(output)
    probe=ReactionProbe(root)
    records={}
    for scene,a in clips:
        name=scene['stem']
        samples=probe.observe(scene['cameras'],a,0.)
        path=output/(name+'.json')
        atomic_json(path,samples)
        records[name]=digest_file(path)
        print(name,'usable face windows',sum(map(len,samples)),flush=True)
    atomic_json(output/'motion.json',dict(**motion_spec(scenes),records=records,
                                        production_approved=False,execute_allowed=False))


def transcript(archive,clips):
    """Independent scoring only. Both overlapping and absent words must be unlabelled."""
    if digest_file(archive)!=ANNOTATION_SHA:
        raise ValueError('Unexpected AMI word archive')
    with zipfile.ZipFile(archive) as f:
        intervals=[word_intervals(f,'ES2008a',cid) for cid in IDS]
    labels={}
    for scene,a in clips:
        times=a['times']+scene['cameras'][0]['video_offset_s']
        activity=np.stack([active(x,times) for x in intervals],axis=1)
        for i,row in enumerate(activity):
            speakers=''.join(c for c,on in zip(IDS,row) if on)
            y=a['weak_speaker'][i]
            if not (np.array_equal(row,y) if len(speakers)==1 else np.isnan(y).all()):
                raise ValueError('Transcript does not match the frozen weak targets')
            labels[scene['stem'],float(a['times'][i])]=speakers
    return labels


def replay(actor,mode,clips,motion,*,activity=None,observations=None):
    from .rhythm_v2 import optional_rhythm
    plan=ScenePlan(covers=IDS)
    guard=SceneGuard(plan)
    timing=optional_rhythm(mode=='rhythm' or activity is not None,actor,plan)
    rows=[]
    edits=[]
    for scene,a in clips:
        stem=scene['stem']
        for initial in IDS:
            current=initial
            previous=None
            last=float(a['times'][0])
            cuts=[]
            gaps=False
            for i,observation in enumerate(scene['observations']):
                t=float(a['times'][i])
                packet={k:a[k][i].tolist() for k in ARRAY_FIELDS[1:]}
                packet.update(format='camix_feature_packet_v2',generation=mode+'-'+stem+'-'+initial,
                              clock=CLOCK,feature_space_id=actor.checkpoint['feature_space_id'],event_time_s=t,
                              camera_ids=IDS,current_program=current,style_features=[0.]*3,held_seconds=t-last)
                validate_scene(packet,observation)
                result=guard.apply(packet,observation,actor.step(packet))
                before=result['selected_camera']
                if timing:
                    timing.apply(packet,result,motion[stem][i])
                if activity is not None:
                    activity.apply(packet,result,observations[stem][i])
                chosen=result['selected_camera']
                actual=chosen or current
                cut=actual!=current
                gaps|=chosen is None
                status=result['scene_states'][actual]
                camera=observation['cameras'][actual]
                low=(camera['quality']=='ok' and camera['person']<.2 and camera['face']<.5
                     and not a['visual'][i,IDS.index(actual),-1])
                cue=result.get('reaction_cue') or {}
                rows.append(dict(mode=mode,clip=stem,initial=initial,time_s=t,pgm=current,pre_rhythm=before,
                                 selected=chosen,actual=actual,reason=result['reason'],status=status,immediate_low=int(low),
                                 cut=int(cut),rapid=int(cut and previous==actual and t-last<=3.),
                                 possible_overlap=result.get('possible_overlap'),leader=result.get('rhythm_leader'),
                                 support_s=result.get('leader_support_s'),positive_s=result.get('positive_support_s'),
                                 dynamic_hold_s=result.get('dynamic_hold_s'),
                                 held_for_review=int(result.get('rhythm_review',False)),reaction=cue.get('camera'),
                                 cue_kind=cue.get('kind'),unsupported_hold=int(result.get('unsupported_hold',False)),
                                 handoff=result.get('clean_handoff'),motion=cue.get('motion'),tracked=''.join(c for c,x in zip(IDS,a['visual'][i]) if x[-1])))
                if activity is not None:
                    link=result['activity_link'] or {}
                    rows[-1].update(pre_activity=result['pre_activity_camera'],activity=result['activity_candidate'],
                                    link=link.get('kind'),vacant_camera=link.get('vacant_camera'),
                                    activity_cut=int(result['activity_intervention']),return_review=result['activity_return_review'],
                                    **{'score_'+c:result['activity_scores'].get(c) for c in IDS})
                if cut:
                    cuts.append(dict(time_s=t,camera_id=actual))
                    previous,current,last=current,actual,t
            if initial=='A' and not gaps and timing:
                edits.extend(dict(clip=stem,initial=initial,**r) for r in shots(scene['cameras'],initial,cuts,60.))
    return rows,edits,timing


def turns(rows):
    """Contiguous single-speaker samples, not semantic turns. Count misses at full length."""
    for (clip,initial,target),items in groupby(rows,lambda r:(r['clip'],r['initial'],r['weak_speaker'])):
        if not target:
            continue
        group=list(items)
        first=group[0]
        hits=[i for i,r in enumerate(group) if r['actual']==target]
        yield dict(clip=clip,initial=initial,speaker=target,start_s=first['time_s'],duration_s=len(group)*.5,
                   already=first['pgm']==target,covered=bool(hits),
                   acquired=first['pgm']!=target and bool(hits),delay_or_miss_s=(hits[0] if hits else len(group))*.5)


def summarize(rows,segments):
    single=[r for r in rows if r['weak_speaker']]
    tracked=[r for r in single if r['weak_speaker'] in r['tracked']]
    def rate(sub):
        return sum(r['weak_speaker']==r['actual'] for r in sub)/len(sub) if sub else None
    def bin_stats(group):
        c=Counter()
        for s in group:
            c['turns']+=1
            c['already']+=int(s['already'])
            c['covered']+=int(s['covered'])
            c['acquired']+=int(s['acquired'])
            c['misses']+=int(not s['covered'])
            c['delay_or_miss_s']+=s['delay_or_miss_s']
        return dict(c)
    return dict(ticks=len(rows),labelled=len(single),tracked=len(tracked),
                speaker_match=rate(single),tracked_match=rate(tracked),
                per_camera={cid:rate([r for r in single if r['weak_speaker']==cid]) for cid in IDS},
                per_camera_unique={cid:dict(
                    labelled=sum(r['initial']=='A' and r['weak_speaker']==cid for r in single),
                    tracked=sum(r['initial']=='A' and r['weak_speaker']==cid for r in tracked))
                    for cid in IDS},
                mean_cuts=sum(r['cut'] for r in rows)/4,mean_rapid_returns=sum(r['rapid'] for r in rows)/4,
                mean_instant_low_s=sum(r['immediate_low'] for r in rows)*.5/4,
                manual_ticks=sum(r['selected'] is None for r in rows),
                unsafe_cuts=sum(r['cut'] and r['status']!='occupied' for r in rows),
                vacant_ticks=sum(r['status'] in ('likely_empty','likely_departed') for r in rows),
                fallbacks=sum(r['reason'] in FALLBACK for r in rows),
                cuts_without_words=sum(r['cut'] and not r['words'] for r in rows),
                cuts_during_overlap=sum(r['cut'] and len(r['words'])>1 for r in rows),
                cuts_to_other_on_single=sum(r['cut'] and r['actual']!=r['weak_speaker'] for r in single),
                short=bin_stats(s for s in segments if s['duration_s']<=2),
                long=bin_stats(s for s in segments if s['duration_s']>2))


def matched_turns(baseline,candidate):
    # Identical segments, not conditional on which ones a policy happened to hit.
    changes={}
    for label in ('short','long'):
        changes[label]=dict(gained=0,lost=0,delayed=0,earlier=0)
    if len(baseline)!=len(candidate):
        raise ValueError('Unmatched weak runs')
    for x,y in zip(baseline,candidate):
        if any(x[k]!=y[k] for k in ('clip','initial','speaker','start_s','duration_s')):
            raise ValueError('Unmatched weak runs')
        bucket=changes['short' if x['duration_s']<=2 else 'long']
        if x['covered']!=y['covered']:
            bucket['gained' if y['covered'] else 'lost']+=1
        elif y['delay_or_miss_s']!=x['delay_or_miss_s']:
            bucket['delayed' if y['delay_or_miss_s']>x['delay_or_miss_s'] else 'earlier']+=1
    return changes


def check_baseline(reference,checkpoint,scenes,rows):
    report=load_json(reference/'validation-report.json')
    path=reference/'timeline.csv'
    if (report['format']!='camix_ami_scene_diagnostic_v2' or digest_file(checkpoint)!=report['checkpoint_sha256']
            or digest_file(scenes/'scene-manifest.json')!=report['scene_manifest_sha256']
            or digest_file(path)!=report['timeline_sha256']):
        raise ValueError('Unmatched P0 reference')
    with path.open(encoding='utf-8-sig') as f:
        old=[r for r in csv.DictReader(f) if r['mode']=='simulated_covers']
    keys=('clip','initial','time_s','pgm','selected','reason','status','immediate_low','weak_speaker')
    if len(old)!=len(rows) or any(str(r[k] if r[k] is not None else '')!=o[k]
                                  for r,o in zip(rows,old) for k in keys):
        raise ValueError('P0 baseline replay diverged')


def review(root,inputs,scenes,motion,checkpoint,reference,output):
    manifest,clips=inputs_for_review(root,inputs,scenes)
    spec=load_json(motion/'motion.json')
    if any(spec.get(k)!=v for k,v in motion_spec(scenes).items()):
        raise ValueError('Motion provenance mismatch')
    samples={}
    for scene,a in clips:
        stem=scene['stem']
        path=motion/(stem+'.json')
        if digest_file(path)!=spec['records'][stem]:
            raise ValueError('Motion observations changed')
        samples[stem]=load_json(path)
        if len(samples[stem])!=len(a['times']):
            raise ValueError('Motion observation count changed')
    torch.set_num_threads(1)
    actor=StreamingDirector(checkpoint,min_hold_s=2.)
    cfg=actor.checkpoint
    if (cfg['qualification']!='weak_ami_only' or cfg['feature_space_id']!=manifest['feature_space_id']
            or not actor.model.config.shared_mix or cfg['corpus_sha256']!=fingerprint(manifest)):
        raise ValueError('Expected the corresponding shared-mix policy')
    empty_output(output)
    results={}
    table=[]
    runs=[]
    labels=transcript(root/'data/ami_originals_576/sources/ami_public_manual_1.6.2.zip',clips)
    for mode,hold in [('scene',2.),('fixed3',3.),('rhythm',2.)]:
        actor.min_hold=hold
        rows,edits,timing=replay(actor,mode,clips,samples)
        for r in rows:
            words=labels[r['clip'],r['time_s']]
            r.update(words=words,weak_speaker=words if len(words)==1 else '')
        if mode=='scene':
            check_baseline(reference,checkpoint,scenes,rows)
        segments=list(turns(rows))
        results[mode]=summarize(rows,segments)
        if mode=='scene':
            baseline=segments
        else:
            results[mode]['matched_turns']=matched_turns(baseline,segments)
        table.extend(rows)
        runs.extend(dict(mode=mode,**s) for s in segments)
        print(mode,results[mode],flush=True)
    def export(name,data,columns):
        path=output/name
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns)
            w.writeheader()
            w.writerows(data)
        return digest_file(path)
    missed={(s['clip'],s['initial'],s['start_s']) for s in segments if not s['covered']}
    for r in table:
        r['missed_run_start']=int((r['clip'],r['initial'],r['time_s']) in missed) if r['mode']=='rhythm' else None
    issues=[r for r in rows if r['missed_run_start'] or r['held_for_review'] or r['reaction'] or r['unsupported_hold'] or r['rapid']
            or r['reason'] in FALLBACK or (r['cut'] and len(r['words'])!=1)]
    checksums={'timeline':export('timeline.csv',table,list(table[0])),
               'turns':export('turns.csv',runs,list(runs[0])),
               'review':export('review.csv',issues,list(rows[0]))}
    edit=save_shots(output/'A-start-preview.csv',edits) if len({e['clip'] for e in edits})==4 else None
    unique=[r for r in rows if r['initial']=='A']
    overlap=dict(unique_ticks=len(unique),overlap_ticks=sum(len(r['words'])>1 for r in unique),
                 no_words_ticks=sum(not r['words'] for r in unique),
                 flagged=sum(bool(r['possible_overlap']) for r in unique),
                 flagged_and_overlap=sum(bool(r['possible_overlap']) and len(r['words'])>1 for r in unique))
    cues={(r['clip'],r['time_s'],r['reaction']) for r in rows if r['reaction']}
    report=dict(format='camix_ami_rhythm_diagnostic_v2',checkpoint_sha256=digest_file(checkpoint),
                baseline_sha256=digest_file(reference/'validation-report.json'),baseline_matched_ticks=len(rows),
                word_archive_sha256=ANNOTATION_SHA,motion_manifest_sha256=digest_file(motion/'motion.json'),
                rhythm=timing.report(motion=True),results=results,interaction=overlap,unique_review_cues=len(cues),
                checksums=checksums,preview=edit,independent_test=False,execute_allowed=False,production_approved=False,
                warning='ES2008a development only. Four starts, simulated close-up covers. Word runs are NOT turn or shot labels. No verified reaction or emotion labels.')
    atomic_json(output/'validation-report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-weak',action='store_true',required=True)
    for name in ('inputs','scenes','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    cmd=sub.add_parser('review')
    for name in ('motion','checkpoint','reference'):
        cmd.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    root=Path.cwd()
    if any(not p.resolve().is_relative_to(root/'runs/v2') for p in vars(args).values() if isinstance(p,Path)):
        parser.error('Use project runs/v2 paths')
    if args.mode=='prepare':
        prepare_motion(root,args.inputs,args.scenes,args.output)
    else:
        review(root,args.inputs,args.scenes,args.motion,args.checkpoint,args.reference,args.output)
