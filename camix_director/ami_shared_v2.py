"""AMI shared-waveform experiment. Only training and validation sessions; no actual broadcast."""
from pathlib import Path
import numpy as np
import torch

from .ami_originals import CONFIG, validate_entry
from .ami_pretrain_v2 import CLOCK, SESSIONS
from .config import ModelConfig
from .contracts_v2 import load_json, fingerprint, integer
from .data import read_pack
from .features_v2 import FrozenEncoder, encoder_identity
from .media import video_samples
from .runtime import atomic_json
from .shared_asd_v2 import SharedSpeaker, WIDTH, identity
from .storage import digest_file
from .train import load_checkpoint


def empty_output(path):
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):
        raise ValueError('Choose an empty experiment directory')


def prepare(root, output, weights, train_seconds=16):
    integer(train_seconds,'training prefix',8,60)
    root,output,weights=Path(root).resolve(),Path(output),Path(weights)
    empty_output(output)
    base=root/'data/ami_originals_576'
    entries=load_json(base/'source-manifest.json')['entries']
    sha=digest_file(weights)
    encoder=FrozenEncoder(root,'v1_visual',str(weights),sha)
    prior=load_checkpoint(weights)[1]['training']['provenance']
    sessions=sorted({row['session_id'] for row in prior})
    if not sessions or set(sessions)&(set(SESSIONS)|{'ES2009a'}):
        raise ValueError('Ineligible visual encoder history')
    spec=identity()
    space=dict(encoder_identity('v1_visual',sha),shared_mix=spec,feature_dim=encoder.feature_dim+WIDTH,
               image_size=encoder.image_size)
    torch.set_num_threads(4)
    engine=SharedSpeaker(root)
    rows=[]
    for uid,split in SESSIONS.items():
        cams=[]
        for agent in 'ABCD':
            camera=dict(id=agent,video_delay_s=0.,audio_delay_s=0.)
            for source in entries:
                if source['meeting']==uid and source['agent']==agent:
                    path=base/validate_entry(source)
                    if source['split']!=split or digest_file(path)!=source['sha256']:
                        raise ValueError('Unexpected AMI source')
                    camera[source['kind']]=path.relative_to(root).as_posix()
                    camera[source['kind']+'_sha256']=source['sha256']
            cams.append(camera)
        for i in range(4):
            stem=f'{uid}_{i:02}'
            data,m=read_pack(base/'prepared_224_4x60'/(stem+'.npz'),ModelConfig(**CONFIG),allow_weak=True)
            if (m['session_id']!=uid or m['split']!=split or m['camera_ids']!=list('ABCD')
                    or m['supervision']!='weak_single_speaker_transcript_all_four' or m['human_reviewed'] is not False):
                raise ValueError('Unexpected AMI label source')
            start=m['source_start_seconds']
            times=data['times'][data['times']<(train_seconds if split=='train' else 60)]
            frames=[]
            for c in cams:
                if any(c[k+'_sha256']!=m['source_media_sha256'][c['id']][k] for k in ('audio','video')):
                    raise ValueError('AMI source/pack mismatch')
                c.update(video_offset_s=start,audio_offset_s=start)
                x,valid,age=video_samples(root/c['video'],start,times,encoder.image_size)
                if not valid.all() or not np.allclose(age,data['media_age'][:len(times),len(frames),0]):
                    raise ValueError('Video time mismatch')
                frames.append(encoder.encode(x))
            y=data['preferences'][:len(times),1:]
            ve=times[:,None]-data['media_age'][:len(times),:,0]
            del data
            # The model never gets per-person waveform, RMS, speaker ID or mask.
            r=engine.extract(cams,times,60.,delayed=True)
            if not r['valid'].all():
                raise ValueError('Incomplete AMI audio coverage')
            def shared(v):
                return np.broadcast_to(v[:,None],ve.shape).copy()
            arrays=dict(times=times,visual=np.concatenate((np.stack(frames,1),r['asd']),-1),
                        video_end_s=ve,video_available_s=ve,video_mask=np.ones(ve.shape,np.float32),
                        audio_end_s=shared(r['end_s']),audio_available_s=shared(r['available_s']),
                        audio_mask=np.ones(ve.shape,np.float32),audio_rms=shared(r['rms']),
                        late_asd=r['delayed'],weak_speaker=y)
            path=output/(stem+'.npz')
            np.savez_compressed(path,**arrays)
            row=dict(stem=stem,session=uid,split=split,source_sha256=m['pack_sha256'],sha256=digest_file(path),
                     media_hashes=sorted(c[k+'_sha256'] for c in cams for k in ('video','audio')),
                     ticks=len(times),labelled=int(np.isfinite(y).all(1).sum()),compute_s=r['elapsed_s'],
                     face_camera_ticks=int(r['asd'][...,-1].sum()))
            rows.append(row)
            print(stem,len(times),'ticks,',row['face_camera_ticks'],'usable faces,',round(r['elapsed_s'],2),'s',flush=True)
    if spec!=identity() or digest_file(weights)!=sha:
        raise ValueError('ASD or encoder changed while extracting features')
    atomic_json(output/'shared-packs.json',dict(format='camix_ami_shared_waveform_v2',packs=rows,
                encoder_sessions=sessions,feature_space=space,feature_space_id=fingerprint(space),train_seconds=train_seconds,
                supervision='weak_single_speaker_transcript_all_four',human_reviewed=False,
                production_approved=False,execute_allowed=False))


def read_shared(inputs):
    from .features_v2 import ARRAY_FIELDS
    from .shared_mix_v2 import validate_shared
    from .contracts_v2 import sha256
    inputs=Path(inputs)
    manifest=load_json(inputs/'shared-packs.json')
    space=manifest['feature_space']
    if (manifest.get('format')!='camix_ami_shared_waveform_v2' or manifest.get('human_reviewed') is not False
            or manifest.get('production_approved') is not False or manifest.get('execute_allowed') is not False
            or manifest.get('supervision')!='weak_single_speaker_transcript_all_four'
            or not manifest.get('encoder_sessions') or set(manifest['encoder_sessions'])&(set(SESSIONS)|{'ES2009a'})
            or manifest['feature_space_id']!=fingerprint(space) or space.get('shared_mix')!=identity()
            or space.get('encoder_kind')!='v1_visual' or 'perception' in space):
        raise ValueError('Invalid shared speaker provenance or layout')
    seconds=integer(manifest['train_seconds'],'training seconds',8,60)
    expected={f'{uid}_{j:02}' for uid in SESSIONS for j in range(4)}
    sources={}
    batches={'train':[],'validation':[]}
    for row in manifest['packs']:
        name,uid,split=row['stem'],row['session'],row['split']
        if (name not in expected or name.split('_')[0]!=uid or SESSIONS[uid]!=split
                or len(set(row['media_hashes']))!=8):
            raise ValueError('Unexpected AMI pack')
        expected.remove(name)
        sha256(row['source_sha256'])
        for h in row['media_hashes']:
            if sources.setdefault(sha256(h),uid)!=uid:
                raise ValueError('Reused AMI media')
        path=inputs/(name+'.npz')
        if path.is_symlink() or path.stat().st_size>8*1024**2 or digest_file(path)!=row['sha256']:
            raise ValueError('Shared pack changed')
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(ARRAY_FIELDS)|{'late_asd','weak_speaker'}:
                raise ValueError('Unexpected shared pack fields')
            a={k:z[k] for k in z.files}
        t=a['times']
        n=((seconds if split=='train' else 60)-1)*2
        shapes=dict(times=(n,),visual=(n,4,space['feature_dim']),late_asd=(n,4,WIDTH))
        if (row['ticks']!=n or not np.array_equal(t,1+np.arange(n)/2)
                or any(v.shape!=shapes.get(k,(n,4)) or (k!='weak_speaker' and not np.isfinite(v).all())
                       for k,v in a.items())):
            raise ValueError('Invalid shared pack shapes or time grid')
        for key in ('video','audio'):
            end,ready=a[key+'_end_s'],a[key+'_available_s']
            if ((a[key+'_mask']!=1).any() or (end>ready+1e-6).any()
                    or (ready>t[:,None]+1e-6).any() or (end<t[:,None]-1).any()):
                raise ValueError('Invalid AMI clocks or missing data')
        validate_shared(a,t[:,None])
        late=dict(a,visual=np.concatenate((a['visual'][...,:-WIDTH],a['late_asd']),-1))
        validate_shared(late,t[:,None])
        y=a['weak_speaker']
        known=np.isfinite(y).all(1)
        if ((a['late_asd'][0]!=0).any() or not np.isnan(y[~known]).all() or not np.isin(y[known],[0,1]).all()
                or (y[known].sum(1)!=1).any() or known.sum()!=row['labelled']):
            raise ValueError('Invalid weak speaker or late audio control')
        batches[split].append(a)
    if expected:
        raise ValueError('Missing shared training inputs')
    return manifest,batches


def speaker_prior(training):
    """Train-only diagonal discriminant on tracked weak labels. Not a calibrated probability."""
    x=np.concatenate([s['visual'][...,-WIDTH:] for s in training])
    y=np.concatenate([s['weak_speaker'] for s in training])
    known=np.isfinite(y).all(1)
    tracked=(x[...,5]==1)
    positive=(y==1)&tracked
    accepted=positive.any(1)
    negative=(y==0)&tracked&accepted[:,None]
    pos,neg=x[positive,:4].astype(float),x[negative,:4].astype(float)
    if min(len(pos),len(neg))<8:
        raise ValueError('Insufficient tracked train examples')
    diff=pos.mean(0)-neg.mean(0)
    direction=diff.clip(min=0)/(pos.var(0)+neg.var(0)+.05)
    separation=direction@diff
    if separation<1e-4:
        raise ValueError('Training scores do not separate visible speakers')
    # Normalize class centers to +0.5 and -1.5; preserve the same guard scale.
    w=2*direction/separation
    prior=(*w.tolist(),float(.5-w@pos.mean(0)))
    audit=dict(split='train',labelled=int(known.sum()),retained=int(accepted.sum()),
               unverified=int((known&~accepted).sum()),retained_by_slot=positive.sum(0).tolist(),
               tracked_negatives=len(neg),speaker_prior=prior,
               note='Track presence is not identity. Excludes loss only, never changes raw labels, PGM or validation denominator.')
    return prior,audit


def raw_diagnostic(samples):
    """Paired argmax with no PGM or guard. Missing detections count as misses, not exclusions."""
    scores=np.concatenate([s['visual'][...,-WIDTH:] for s in samples])
    delayed=np.concatenate([s['late_asd'] for s in samples])
    labels=np.concatenate([s['weak_speaker'] for s in samples])
    times=np.concatenate([s['times'] for s in samples])
    usable=np.isfinite(labels).all(1)&(times>=1.5)
    y=labels[usable].argmax(1)
    hits={}
    for name,source,col in [('av_recent',scores,0),('av_window',scores,1),('visual_recent',scores,2),
                            ('visual_window',scores,3),('late_recent',delayed,0),('late_window',delayed,1)]:
        available=source[usable,:,-1]>0
        pred=np.where(available,source[usable,:,col],-13.).argmax(1)
        hits[name]=float(np.mean((y==pred)&available.any(1)))
    return dict(labelled_after_warmup=len(y),scores=hits,face_camera_ticks=int(scores[...,-1].sum()),
                camera_ticks=int(scores[...,-1].size),true_speaker_visible_rate=float(scores[usable,y,-1].mean()))


@torch.no_grad()
def review(inputs,checkpoint,output):
    from .ami_review_v2 import IDS,summarize
    from .decision_v2 import DECISION_VERSION
    from .features_v2 import ARRAY_FIELDS
    from .policy_runtime_v2 import StreamingDirector
    import csv
    manifest,batches=read_shared(inputs)
    samples=batches['validation']
    packs=[p for p in manifest['packs'] if p['split']=='validation']
    torch.set_num_threads(1)
    actor=StreamingDirector(checkpoint,min_hold_s=2.)
    if (not actor.model.config.shared_mix or actor.checkpoint['qualification']!='weak_ami_only'
            or actor.checkpoint['feature_space_id']!=manifest['feature_space_id']
            or actor.checkpoint['corpus_sha256']!=fingerprint(manifest)):
        raise ValueError('Expected the corresponding shared-mix weak checkpoint')
    output=Path(output)
    empty_output(output)
    results={}
    modes=('learned','hold_valid','raw_asd','visual_scores','delayed_audio','speaker_muted','memory_reset_each_step')
    for mode in modes:
        rows=[]
        actor=StreamingDirector(checkpoint,min_hold_s=2.,diagnostic=mode if mode in
                                ('speaker_muted','memory_reset_each_step') else 'full')
        for sample,pack in zip(samples,packs):
            for initial in IDS:
                current,previous,last=initial,None,float(sample['times'][0])
                for i,stamp in enumerate(sample['times']):
                    t=float(stamp)
                    held=t-last
                    visual=sample['visual'][i].copy()
                    if mode=='visual_scores':
                        visual[:,-WIDTH:-WIDTH+2]=visual[:,-WIDTH+2:-WIDTH+4]
                    if mode=='delayed_audio':
                        visual[:,-WIDTH:]=sample['late_asd'][i]
                    packet={k:sample[k][i].tolist() for k in ARRAY_FIELDS[1:]}
                    packet.update(format='camix_feature_packet_v2',clock=CLOCK,event_time_s=t,
                                  current_program=current,camera_ids=IDS,visual=visual.tolist(),
                                  held_seconds=held,style_features=[0.]*3,feature_space_id=manifest['feature_space_id'],
                                  generation=mode+'-'+pack['stem']+'-'+initial)
                    result=actor.step(packet)
                    selected=result['selected_camera']
                    if mode in ('hold_valid','raw_asd'):
                        valid=result['eligible_video']
                        selected=current if current in valid else (valid[0] if valid else None)
                        if mode=='raw_asd' and held>=2.:
                            eligible=[j for j,c in enumerate(IDS) if c in result['eligible_audio'] and visual[j,-1]]
                            if eligible:
                                selected=IDS[max(eligible,key=lambda j:visual[j,-WIDTH+1])]
                    cut=bool(selected and selected!=current)
                    y=sample['weak_speaker'][i]
                    rows.append(dict(clip=pack['stem'],initial=initial,time_s=t,before=current,selected=selected,
                                     cut=cut,rapid=cut and selected==previous and held<=3.,fault=bool(result['media_faults']),
                                     reason=result['reason'] if mode not in ('hold_valid','raw_asd') else mode,
                                     target_tracked=bool(np.isfinite(y).all() and sample['visual'][i,y.argmax(),-1]),
                                     selected_untracked=bool(selected and not sample['visual'][i,IDS.index(selected),-1]),
                                     weak_speaker=IDS[y.argmax()] if np.isfinite(y).all() else None))
                    if cut:
                        previous,current,last=current,selected,t
        if mode=='learned':
            with (output/'timeline.csv').open('x',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        results[mode]=dict(all=summarize(rows),tracked_target=summarize([r for r in rows if r['target_tracked']]),
                           untracked_target=summarize([r for r in rows if r['weak_speaker'] and not r['target_tracked']]),
                           cuts_to_untracked=sum(r['cut'] and r['selected_untracked'] for r in rows),
                           untracked_pgm_ticks=sum(r['selected_untracked'] for r in rows),prefix=summarize([r for r in rows if r['time_s']<16]),
                           continuation=summarize([r for r in rows if r['time_s']>=16]),
                           by_clip={p['stem']:summarize([r for r in rows if r['clip']==p['stem']]) for p in packs},
                           guarded=sum(r['reason']=='shared_speaker_unconfirmed' for r in rows))
        print(mode,results[mode]['all'],flush=True)
    report=dict(format='camix_ami_shared_diagnostic_v2',results=results,raw=raw_diagnostic(samples),
                decision_version=DECISION_VERSION,input_manifest_sha256=digest_file(Path(inputs)/'shared-packs.json'),
                checkpoint_sha256=digest_file(checkpoint),timeline_sha256=digest_file(output/'timeline.csv'),
                feature_space_id=manifest['feature_space_id'],qualification='weak_ami_only',
                validation_compute_s=sum(p['compute_s'] for p in packs),initial_pgms=IDS,minimum_hold_s=2.,
                warning='One validation meeting, repeated starts. Visual-score and 500ms late-association controls keep shared RMS. Not expert, real-time or test evidence.',
                production_approved=False,execute_allowed=False)
    atomic_json(output/'validation-report.json',report)
    return report


if __name__=='__main__':
    import argparse
    from .ami_pretrain_v2 import fit
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',default='.')
    parser.add_argument('--allow-weak',action='store_true',required=True)
    parser.add_argument('--output',required=True)
    sub=parser.add_subparsers(dest='mode',required=True)
    cmd=sub.add_parser('prepare')
    cmd.add_argument('--encoder',required=True)
    cmd.add_argument('--seconds',type=int,default=16)
    cmd=sub.add_parser('train')
    cmd.add_argument('--inputs',required=True)
    cmd.add_argument('--epochs',type=int,default=15)
    cmd.add_argument('--unfiltered-baseline',action='store_true')
    cmd=sub.add_parser('review')
    cmd.add_argument('--inputs',required=True)
    cmd.add_argument('--checkpoint',required=True)
    args=parser.parse_args()
    root=Path(args.workspace).resolve()
    def path(name):
        value=(root/name).resolve()
        if not value.is_relative_to(root/'runs/v2'):
            raise ValueError('Use runs/v2 for research inputs and outputs')
        return value
    if args.mode=='prepare':
        prepare(root,path(args.output),root/args.encoder,args.seconds)
    elif args.mode=='train':
        fit(path(args.inputs),path(args.output),args.epochs,shared=True,unfiltered_baseline=args.unfiltered_baseline)
    else:
        review(path(args.inputs),path(args.checkpoint),path(args.output))
