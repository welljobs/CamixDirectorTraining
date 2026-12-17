"""Explicitly weak, offline V2 activity experiment on development-only AMI clips."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .action_probe_v2 import ActionProbe
from .action_tracks_v2 import ActionTracks,feature_spec
from .ami_originals import validate_entry
from .ami_pretrain_v2 import SESSIONS
from .ami_shared_v2 import empty_output,read_shared
from .contracts_v2 import fingerprint,load_json
from .runtime import atomic_json
from .storage import digest_file,metadata_only

IDS=list('ABCD')


def prepare(root,inputs,output):
    shared,_=read_shared(inputs)
    base=root/'data/ami_originals_576'
    entries=load_json(base/'source-manifest.json')['entries']
    rows=[]
    empty_output(output)
    torch.set_num_threads(4)
    engine=ActionProbe(root)
    checked=set()
    for pack in shared['packs']:
        uid=pack['session']
        stem=pack['stem']
        original=base/'prepared_224_4x60'/(stem+'.npz')
        meta=metadata_only(original)
        if (uid not in SESSIONS or SESSIONS[uid]!=meta['split'] or meta['session_id']!=uid
                or meta['camera_ids']!=IDS or digest_file(original)!=pack['source_sha256']):
            raise ValueError('Expected matching development video pack')
        with np.load(original,allow_pickle=False) as z:
            times=z['times']
            mask=z['modality_mask'][:,:,0]
            ends=times[:,None]-z['media_age'][:,:,0]
        if not np.array_equal(times,np.arange(1.,60.,.5)) or not mask.all():
            raise ValueError('Expected complete two Hz video')
        cameras=[]
        for who in IDS:
            row=next(x for x in entries if x['meeting']==uid and x['agent']==who and x['kind']=='video')
            path=base/validate_entry(row)
            if (not path.resolve().is_relative_to(base/'raw'/uid)
                    or row['sha256'] not in pack['media_hashes'] or meta['source_media_sha256'][who]['video']!=row['sha256']
                    or (path not in checked and digest_file(path)!=row['sha256'])):
                raise ValueError('Unexpected AMI camera')
            checked.add(path)
            cameras.append(dict(id=who,video=str(path.relative_to(root)),video_offset_s=meta['source_start_seconds'],
                                video_delay_s=0.))
        arrays=dict(times=times,video_mask=mask,video_end_s=ends,video_available_s=ends)
        tracks=ActionTracks(IDS)
        x,valid,links=zip(*(tracks.step(t,b) for t,b in zip(times,engine.observe(cameras,arrays,0.))))
        path=output/(stem+'.npz')
        np.savez_compressed(path,features=np.stack(x),valid=np.stack(valid),times=times,ends=ends)
        detail=output/(stem+'.json')
        atomic_json(detail,links)
        rows.append(dict(stem=stem,sha256=digest_file(path),links=digest_file(detail)))
        print(stem,'cross-camera contexts',sum(bool(l) for l in links),flush=True)
    atomic_json(output/'actions.json',dict(shared=fingerprint(shared),spec=feature_spec(),rows=rows,
                                         production_approved=False,execute_allowed=False))


# Developer spot checks, NOT expert labels. Omitted boundary/gap intervals carry no loss.
# A second participant in view (presentation or interaction); not a speaker seat label.
WINDOWS={
    'ES2006a_00':[(1,60,'')],
    'ES2006a_01':[(5,55,'A')],
    'ES2006a_02':[(10,39,'A')],
    'ES2006a_03':[(1,60,'')],
    'ES2007a_00':[(5,11,''),(17,35,'BC'),(41,60,'')],
    'ES2007a_01':[(1,10,''),(15,60,'B')],
    'ES2007a_02':[(1,60,'')],
    'ES2007a_03':[(1,60,'')],
    'ES2008a_00':[(1,60,'')],
    'ES2008a_01':[(1,33,'B'),(38,42,''),(49,60,'B')],
    'ES2008a_02':[(1,60,'')],
    'ES2008a_03':[(1,60,'')],
}


def weak_events(stem):
    return [dict(id=stem+'-'+str(i),start_s=start,end_s=end,importance=1.,visible_cameras=list(visible))
            for i,(start,end,visible) in enumerate(WINDOWS[stem])]


def read_features(inputs,features):
    from .action_tracks_v2 import FIELDS
    shared,_=read_shared(inputs)
    meta=load_json(features/'actions.json')
    if (meta['shared']!=fingerprint(shared) or meta['spec']!=feature_spec()
            or [p['stem'] for p in shared['packs']]!=[p['stem'] for p in meta['rows']]):
        raise ValueError('Changed or mismatched action feature manifest')
    data={}
    for row in meta['rows']:
        stem=row['stem']
        path=features/(stem+'.npz')
        detail=features/(stem+'.json')
        if digest_file(path)!=row['sha256'] or digest_file(detail)!=row['links']:
            raise ValueError('Changed activity evidence')
        links=load_json(detail)
        with np.load(path,allow_pickle=False) as z:
            x,mask,t,ends=(z[k] for k in ('features','valid','times','ends'))
        if (not np.array_equal(t,np.arange(1.,60.,.5)) or x.shape!=(118,4,len(FIELDS))
                or mask.shape!=(118,4) or mask.dtype!=np.bool_ or len(links)!=118
                or ends.shape!=mask.shape or not np.isfinite(ends).all() or (ends>t[:,None]+1e-6).any()):
            raise ValueError('Invalid activity observation')
        data[stem]=(t,ends,list(zip(x,mask,links)))
    return shared,data


def train_weak(inputs,features,output):
    from .activity_model_v2 import fit,sequences
    shared,data=read_features(inputs,features)
    media=set()
    groups={'train':[],'validation':[]}
    for p in shared['packs']:
        stem=p['stem']
        if p['split']=='train':
            media.update(p['media_hashes'])
        t,_,frames=data[stem]
        groups[p['split']].extend(sequences(IDS,zip(t,frames,strict=True),weak_events(stem)))
    torch.set_num_threads(1)
    report=fit(groups['train'],groups['validation'],output,'ami_visual_weak_only',dict(
        features=digest_file(features/'actions.json'),training_media=sorted(media),windows=WINDOWS,
        weak_source='Developer visual spot checks: secondary participant; empty = no visible interaction. Not expert labels.',
        human_director_reviewed=False,sessions=SESSIONS))
    print(report['train'],report['validation'],flush=True)


def review(root,inputs,features,scenes,motion,policy,head,reference,output):
    import csv
    from collections import Counter
    from .activity_model_v2 import load_head
    from .activity_v2 import ActivityReview,EventCoverage
    from .ami_rhythm_v2 import inputs_for_review,motion_spec,replay,transcript,summarize,turns
    from .cutlist_v2 import save_shots
    from .policy_runtime_v2 import StreamingDirector

    shared,data=read_features(inputs,features)
    _,clips=inputs_for_review(root,inputs,scenes)
    probe=load_json(motion/'motion.json')
    if any(probe[k]!=v for k,v in motion_spec(scenes).items()):
        raise ValueError('Motion mismatch')
    prior=load_json(reference/'validation-report.json')
    timeline=reference/'timeline.csv'
    if (prior['format']!='camix_ami_rhythm_diagnostic_v2' or digest_file(timeline)!=prior['checksums']['timeline']
            or digest_file(policy)!=prior['checkpoint_sha256']
            or digest_file(motion/'motion.json')!=prior['motion_manifest_sha256']):
        raise ValueError('Unmatched rhythm reference')
    model,meta=load_head(head)
    training=load_json(head.parent/'activity-training.json')
    if (meta['qualification']!='ami_visual_weak_only' or training['checkpoint_sha256']!=digest_file(head)
            or meta['provenance_id']!=fingerprint(training['provenance'])
            or training['provenance']['features']!=digest_file(features/'actions.json')
            or fingerprint(WINDOWS)!=fingerprint(training['provenance']['windows'])
            or any(set(p['media_hashes'])&set(meta['training_media']) for p in shared['packs'] if p['split']=='validation')):
        raise ValueError('Activity training evidence or split mismatch')
    observed={}
    samples={}
    for scene,a in clips:
        stem=scene['stem']
        t,ends,observed[stem]=data[stem]
        path=motion/(stem+'.json')
        if (not np.array_equal(t,a['times']) or not np.allclose(ends,a['video_end_s'],atol=1e-5,rtol=0)
                or digest_file(path)!=probe['records'][stem]):
            raise ValueError('Activity frame alignment or reaction source mismatch')
        samples[stem]=load_json(path)
    with timeline.open(encoding='utf-8-sig') as f:
        baseline=[r for r in csv.DictReader(f) if r['mode']=='rhythm']
    torch.set_num_threads(1)
    actor=StreamingDirector(policy,min_hold_s=2.)
    if actor.checkpoint['corpus_sha256']!=fingerprint(shared):
        raise ValueError('Unmatched shared policy')
    labels=transcript(root/'data/ami_originals_576/sources/ami_public_manual_1.6.2.zip',clips)
    empty_output(output)
    groups={}
    records=[]
    for mode in ('rhythm','second_person','local_only','learned'):
        activity=ActivityReview(model,IDS,IDS,mode) if mode!='rhythm' else None
        rows,edits,_=replay(actor,mode,clips,samples,activity=activity,observations=observed)
        if mode=='rhythm':
            if len(rows)!=len(baseline) or any(str(r[k])!=o[k] for r,o in zip(rows,baseline)
                    for k in ('clip','initial','time_s','pgm','selected','reason','status','actual','immediate_low')):
                raise ValueError('Rhythm baseline diverged')
        scorers={}
        for r in rows:
            key=r['clip'],r['initial']
            if key not in scorers:
                scorers[key]=EventCoverage(weak_events(r['clip']))
            scorers[key].add(r['time_s'],r['selected'],IDS)
            words=labels[r['clip'],r['time_s']]
            visible=next((v for lo,hi,v in WINDOWS[r['clip']] if lo<=r['time_s']<hi),None)
            r.update(words=words,weak_speaker=words if len(words)==1 else '',
                     activity_target=visible if visible is not None else 'unknown')
        stats=summarize(rows,list(turns(rows)))
        annotated=[r for r in rows if r['activity_target'] not in ('unknown','')]
        stats.update(action_ticks=len(annotated),action_hits=sum(r['actual'] in r['activity_target'] for r in annotated),
                     action_rate=sum(r['actual'] in r['activity_target'] for r in annotated)/len(annotated),
                     by_start={c:scorers[('ES2008a_01',c)].report() for c in IDS},
                     extra_cuts=sum(r.get('activity_cut',0) for r in rows),
                     inserts=sum(r['reason']=='activity_review_cut' for r in rows),
                     returns=sum(r['reason']=='activity_review_return' for r in rows),
                     interventions=dict(activity.counts) if activity else {},
                     cuts_in_negative=sum(r['reason']=='activity_review_cut' and r['activity_target']=='' for r in rows),
                     unscored_extra_cuts=sum(r['reason']=='activity_review_cut' and r['activity_target']=='unknown' for r in rows))
        groups[mode]=stats
        print(mode,stats['action_rate'],stats['speaker_match'],stats['mean_cuts'],stats['extra_cuts'],flush=True)
        records.extend(rows)
    def export(name,items):
        path=output/name
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            w.writeheader()
            w.writerows(items)
        return digest_file(path)
    trace=export('timeline.csv',records)
    issues=export('review.csv',[r for r in rows if r['activity_cut'] or r['return_review'] or r['unsupported_hold'] or
                  (r['activity_target'] not in ('','unknown') and r['actual'] not in r['activity_target'])])
    edit=save_shots(output/'A-start-preview.csv',edits) if len({e['clip'] for e in edits})==4 else None
    links=Counter(l['kind'] for sequence in observed.values() for _,_,row in sequence for l in row.values())
    atomic_json(output/'validation-report.json',dict(format='camix_ami_activity_diagnostic_v2',
        baseline_matched_ticks=len(baseline),policy_sha256=digest_file(policy),activity_sha256=digest_file(head),
        activity_runtime_sha256=digest_file(Path(__file__).with_name('activity_v2.py')),
        replay_code_sha256=digest_file(Path(__file__).with_name('ami_rhythm_v2.py')),
        timeline_sha256=trace,review_sha256=issues,preview=edit,results=groups,unique_link_observations=dict(links),
        production_approved=False,execute_allowed=False,independent_test=False,
        warning='One validation meeting, weak developer windows, four simulated starts. Not speaker identity, board recognition or director preference.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--allow-weak',required=True,action='store_true')
    for name in ('inputs','output'):
        p.add_argument('--'+name,type=Path,required=True)
    sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    fit=sub.add_parser('train')
    fit.add_argument('--features',type=Path,required=True)
    cmd=sub.add_parser('review')
    for name in ('features','scenes','motion','policy','head','reference'):
        cmd.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    root=Path.cwd()
    if any(not a.resolve().is_relative_to(root/'runs/v2') for a in vars(args).values() if isinstance(a,Path)):
        p.error('Use workspace runs/v2 paths')
    if args.mode=='prepare':
        prepare(root,args.inputs,args.output)
    elif args.mode=='train':
        train_weak(args.inputs,args.features,args.output)
    else:
        review(root,args.inputs,args.features,args.scenes,args.motion,args.policy,args.head,args.reference,args.output)
