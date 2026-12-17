"""Explicit weak-supervision pretraining on the AMI four-headset packs only.

Never consumes V2 preview projects, manufactures reviews or reads a test split.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .ami_originals import validate_entry
from .contracts_v2 import fingerprint, integer, load_json
from .data import read_pack
from .features_v2 import encoder_identity, FrozenEncoder
from .media import video_samples
from .perception_schema_v2 import EXTRA_DIM, GROUPS, validate_perception
from .runtime import atomic_json
from .storage import digest_file
from .train import load_checkpoint

SESSIONS = {'ES2006a':'train','ES2007a':'train','ES2008a':'validation'}
CLOCK = {'mode':'strict_live','delay_s':0.}


def prepare(root,output,weights,seconds=16,validation_only=False):
    from .ami_originals import CONFIG
    from .config import ModelConfig
    from .perception_v2 import Perception, WindowStream, specification
    seconds = integer(seconds,'episode seconds',8,60)
    root=Path(root).resolve()
    base=root/'data/ami_originals_576'
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose a new directory for weak features')
    sha=digest_file(weights)
    visual=FrozenEncoder(root,'v1_visual',weights,sha)
    _,encoder_payload=load_checkpoint(weights)
    prior=encoder_payload['training']['provenance']
    if not prior or any(r['session_id'] in SESSIONS or r['session_id']=='ES2009a' for r in prior):
        raise ValueError('Use a nonoverlapping visual encoder with known provenance')
    config=ModelConfig(**CONFIG)
    spec=specification(visual.feature_dim,'en')
    space=dict(encoder_identity('v1_visual',sha),perception=spec,feature_dim=visual.feature_dim+EXTRA_DIM,
               image_size=visual.image_size)
    torch.set_num_threads(3)
    backend=Perception(root,'en')
    entries=load_json(base/'source-manifest.json')['entries']
    packs=[]
    for uid,split in SESSIONS.items():
        if validation_only and split!='validation':
            continue
        cams=[]
        for agent in 'ABCD':
            sources={}
            for row in entries:
                if row['meeting']==uid and row['agent']==agent:
                    path=base/validate_entry(row)
                    if row['split']!=split or digest_file(path)!=row['sha256']:
                        raise ValueError('Source identity changed')
                    sources[row['kind']]=path.relative_to(root).as_posix()
                    sources[row['kind']+'_sha256']=row['sha256']
            cams.append(dict(sources,id=agent,video_delay_s=0.,audio_delay_s=0.))
        for ordinal in range(4):
            stem=f'{uid}_{ordinal:02}'
            path=base/'prepared_224_4x60'/(stem+'.npz')
            data,m=read_pack(path,config,allow_weak=True)
            if (m['session_id']!=uid or m['split']!=split or m['supervision']!='weak_single_speaker_transcript_all_four'
                    or m['camera_ids']!=list('ABCD') or m.get('human_reviewed') is not False):
                raise ValueError('Unexpected AMI pack')
            stop=int(np.searchsorted(data['times'],seconds))
            t=data['times'][:stop]
            start=m['source_start_seconds']
            vectors=[]
            for i,c in enumerate(cams):
                c.update(video_offset_s=start,audio_offset_s=start)
                if any(c[k+'_sha256']!=m['source_media_sha256'][c['id']][k] for k in ['video','audio']):
                    raise ValueError('AMI pack source mismatch')
                frames,valid,ages=video_samples(root/c['video'],start,t,visual.image_size)
                if not np.allclose(ages,data['media_age'][:stop,i,0]) or not valid.all():
                    raise ValueError('AMI frame clock mismatch')
                vectors.append(visual.encode(frames))
            ve=t[:,None]-data['media_age'][:stop,:,0]
            ae=t[:,None]-data['media_age'][:stop,:,1]
            arrays=dict(times=t, visual=np.stack(vectors,axis=1), video_end_s=ve, video_available_s=ve,
                        audio_end_s=ae,audio_available_s=ae,video_mask=data['camera_mask'][:stop],
                        audio_mask=data['modality_mask'][:stop,:,1],audio_rms=np.sqrt(np.mean(data['audio'][:stop]**2,-1)))
            arrays['audio_rms'] *= arrays['audio_mask']
            records=[]
            WindowStream(backend,cams).append(arrays,0.,records.append)
            validate_perception(arrays,spec,t[:,None])
            target=data['preferences'][:stop,1:]
            pack=output/(stem+'.npz')
            np.savez_compressed(pack,**arrays,weak_speaker=target)
            atomic_json(output/(stem+'.json'),dict(window_records=records,cameras=cams))
            packs.append(dict(stem=stem,session=uid,split=split,sha256=digest_file(pack),source_sha256=m['pack_sha256'],
                              media_hashes=sorted(c[k+'_sha256'] for c in cams for k in ['video','audio']),
                              ticks=stop,records_sha256=digest_file(output/(stem+'.json')),
                              group_ticks=dict(zip(GROUPS,arrays['visual'][...,-len(GROUPS):].sum((0,1)).tolist())),
                              labelled=int(np.isfinite(target).all(1).sum())))
            print(stem,packs[-1]['group_ticks'],flush=True)
    if specification(visual.feature_dim,'en')!=spec:
        raise ValueError('Perception identity changed during feature extraction')
    atomic_json(output/'weak-packs.json',dict(packs=packs,feature_space=space,feature_space_id=fingerprint(space),
                encoder_sessions=sorted({p['session_id'] for p in prior}),human_reviewed=False,validation_only=validation_only,
                supervision='weak_single_speaker_transcript_all_four',production_approved=False,execute_allowed=False))


def read_weak(packs,manifest,validation_only=False):
    from .perception_v2 import specification
    space=manifest['feature_space']
    if (manifest.get('human_reviewed') is not False or manifest.get('supervision')!='weak_single_speaker_transcript_all_four'
            or not manifest.get('encoder_sessions') or 'ES2009a' in manifest['encoder_sessions']
            or manifest['feature_space_id']!=fingerprint(space)
            or space['perception']!=specification(space['feature_dim']-EXTRA_DIM,'en')):
        raise ValueError('Weak feature layout or provenance changed')
    if manifest.get('validation_only',False) is not validation_only:
        raise ValueError('Validation-only packs cannot train a model')
    expected={f'{uid}_{n:02}' for n in range(4) for uid,split in SESSIONS.items()
              if not validation_only or split=='validation'}
    seen=set()
    batches={'train':[],'validation':[]}
    for row in manifest['packs']:
        name=row['stem']
        uid=row['session']
        if (name not in expected or uid!=name.split('_')[0] or row['split']!=SESSIONS[uid]
                or uid in manifest['encoder_sessions'] or len(row['media_hashes'])!=8):
            raise ValueError('Unrecognized AMI pack or session overlap')
        expected.remove(name)
        path=packs/(name+'.npz')
        if digest_file(path)!=row['sha256']:
            raise ValueError('Weak pack changed')
        if 'records_sha256' in row and digest_file(path.with_suffix('.json'))!=row['records_sha256']:
            raise ValueError('Weak window records changed')
        with np.load(path,allow_pickle=False) as z:
            sample={k:z[k] for k in z.files}
        t=sample['times']
        n=len(t)
        if (not 14<=n<=118 or t.shape!=(n,) or not np.array_equal(t,1+np.arange(n)/2)
                or row['ticks']!=n or sample['visual'].shape!=(n,4,space['feature_dim'])
                or sample['weak_speaker'].shape!=(n,4) or any(v.shape!=(n,4) for k,v in sample.items()
                    if k not in ('times','visual')) or any(not np.isfinite(v).all()
                    for k,v in sample.items() if k!='weak_speaker')
                or not np.isin(sample['audio_mask'],[0,1]).all()
                or (sample['audio_rms']<0).any() or (sample['audio_rms']>1.0001).any()):
            raise ValueError('Invalid weak pack shapes, timing or audio')
        for kind in ('audio','video'):
            end=sample[kind+'_end_s']
            ready=sample[kind+'_available_s']
            if np.any((sample[kind+'_mask']>0)&((end>ready+1e-6)|(ready>t[:,None]+1e-6)|(end<t[:,None]-1))):
                raise ValueError('Invalid weak pack source timing')
        validate_perception(sample,space['perception'],t[:,None])
        # Early prefixes may contain a padded waveform outside the valid mask.
        sample['audio_rms'] *= sample['audio_mask']
        y=sample['weak_speaker']
        known=np.isfinite(y).all(1)
        if (not np.isnan(y[~known]).all() or not np.isin(y[known],[0,1]).all()
                or (y[known].sum(-1)!=1).any() or not (sample['video_mask']==1).all()
                or not np.isfinite(sample['visual']).all()):
            raise ValueError('Invalid weak training examples')
        if any((h,uid) not in seen and any(h==other for other,_ in seen) for h in row['media_hashes']):
            raise ValueError('AMI media reused under another session')
        seen.update((h,uid) for h in row['media_hashes'])
        batches[row['split']].append(sample)
    if expected:
        raise ValueError('Incomplete AMI training inputs')
    if len({len(s['times']) for group in batches.values() for s in group})!=1:
        raise ValueError('Mismatched AMI clip lengths')
    return batches


def weak_pass(model,samples,epoch=None,ablation='full'):
    """Four initial PGMs per clip. Feed back only previous actions, never the speaker labels."""
    from .model_v2 import action_log_probs
    from .decision_v2 import choose_action, SmoothedAudio, speaker_supported
    from .perception_schema_v2 import slices
    batch=len(samples)*4
    state=model.initial_state(batch)
    current=torch.arange(4).repeat(len(samples))
    held=torch.zeros(batch,1)
    committed=torch.zeros_like(held)
    completed=torch.zeros_like(held)
    smooth=[SmoothedAudio() for _ in range(batch)]
    terms=[]
    hits=labelled=cuts=0
    keep=torch.rand(batch,len(GROUPS))>.35 if epoch is not None else None
    for j,t in enumerate(samples[0]['times']):
        def field(key):
            return torch.tensor(np.stack([s[key][j] for s in samples]),dtype=torch.float32).repeat_interleave(4,0)
        visual=field('visual')
        audio=field('audio_rms')
        audio_mask=field('audio_mask')
        if ablation=='mixed_audio':
            audio=audio.mean(1,keepdim=True).expand_as(audio)*audio_mask
        if ablation=='audio_muted':
            audio.zero_()
            audio_mask.zero_()
        if ablation=='video_content_muted':
            visual[:,:,:model.base_dim]=0
        if model.config.shared_mix:
            if keep is not None:
                visual[:,:,:model.base_dim]*=keep[:,0,None,None]
            if ablation in ('speaker_muted','audio_muted','video_content_muted'):
                visual[:,:,model.base_dim:]=0
        for key,sl,i in (slices(model.base_dim) if model.config.perception else ()):
            if keep is not None:
                visual[:,:,sl]*=keep[:,i,None,None]
                visual[:,:,i]*=keep[:,i,None]
            if (ablation in ('perception_muted',key+'_muted')
                    or (ablation=='video_content_muted' and key!='speech')
                    or (ablation=='audio_muted' and key in ('speech','speaker'))):
                visual[:,:,sl]=0
                visual[:,:,i]=0
        pgm=torch.nn.functional.one_hot(current,4).float()
        vm=field('video_mask')
        if ablation=='memory_reset_each_step':
            state=model.initial_state(batch)
        age=torch.where(audio_mask>.5,t-field('audio_end_s'),30.)
        out=model(visual,audio,vm,audio_mask,t-field('video_end_s'),age,
                  pgm,held,committed,completed,torch.full_like(held,float(j%10==0)),torch.zeros(batch,3),*state)
        state=out[4:]
        target=field('weak_speaker')
        valid=target.isfinite().all(1)
        y=target.nan_to_num().argmax(1)
        if epoch is not None and model.config.shared_mix and model.config.speaker_prior is not None:
            # Speech transcripts do not guarantee that the speaker is still in frame.
            # Keep the causal observation and state; withhold only the unsupported training loss.
            valid &= visual[:,:,-1].gather(1,y[:,None])[:,0]>.5
        if valid.any():
            action=torch.where(current==y,0,y+1)
            logp,_=action_log_probs(out[0],out[1],vm,pgm)
            losses=-logp.gather(1,action[:,None])[:,0]
            # Class reweighting is internal to the weak warm-up only.
            terms.append((losses*torch.where(action==0,2.,1.))[valid])
        choice=choose_action(out[0],out[1],vm,pgm)
        next_camera=torch.where(choice>0,choice-1,current)
        if model.config.shared_mix:
            supported=speaker_supported(visual[:,:,model.base_dim:],vm,audio_mask,audio,choice,model.config.speaker_prior)
            next_camera=torch.where(supported,next_camera,current)
        if ablation in ('audio_ema','audio_rms'):
            def select(s,a,m,c):
                valid={k:float(x) for k,x in enumerate(a) if m[k]}
                if ablation=='audio_ema':
                    return s.select(float(t),valid,c)
                return max(valid,key=lambda k:(valid[k],k==c)) if valid else c
            next_camera=torch.tensor([select(s,a,m,int(c)) for s,a,m,c in zip(smooth,audio,audio_mask,current)])
        if ablation=='hold':
            next_camera=current
        next_camera=torch.where(held[:,0]>=2.,next_camera,current)
        hits+=int(((next_camera==y)&valid).sum())
        labelled+=int(valid.sum())
        committed=(current!=next_camera).float()[:,None]
        cuts+=int(committed.sum())
        completed=committed*held
        held=(1-committed)*held+.5
        current=next_camera
    if not terms:
        raise ValueError('No labelled AMI speaker ticks')
    loss=torch.cat(terms).mean()
    if not torch.isfinite(loss):
        raise ValueError('Non-finite weak training loss')
    return loss,dict(loss=None if ablation in ('hold','audio_ema','audio_rms') else float(loss.detach()),speaker_match=hits/labelled,
                     labelled_ticks=labelled//4,mean_cuts=cuts/4)


def fit(inputs,output,epochs=25,*,shared=False,unfiltered_baseline=False):
    from .model_v2 import FeatureDirector,PolicyConfig,CHECKPOINT_FORMAT,MODEL_FAMILY
    from .training_state import save_torch
    from .train_v2 import training_code
    from .policy_io_v2 import load_policy
    integer(epochs,'epochs',1,500)
    inputs,output=Path(inputs),Path(output)
    if shared:
        from .ami_shared_v2 import read_shared
        manifest,batches=read_shared(inputs)
    else:
        manifest=load_json(inputs/'weak-packs.json')
        batches=read_weak(inputs,manifest)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Refusing to overwrite training output')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    prior=None
    if shared and not unfiltered_baseline:
        from .ami_shared_v2 import speaker_prior
        prior,audit=speaker_prior(batches['train'])
        atomic_json(output/'label-audit.json',audit)
    cfg=PolicyConfig(speaker_prior=prior,visual_dim=manifest['feature_space']['feature_dim'],perception=not shared,shared_mix=shared,max_cameras=4,
                     hidden_dim=32,heads=4,layers=1,short_tokens=8,shot_tokens=4,slow_tokens=4,aligned_mics=not shared)
    model=FeatureDirector(cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    history=[]
    best=None
    seen=[dict(original_event_id=uid,split=split,source='real',review=None,
               media_hashes=sorted({h for row in manifest['packs'] if row['session']==uid for h in row['media_hashes']}))
          for uid,split in SESSIONS.items()]
    # Propagate these IDs to every subsequent teacher/student, not just this run.
    seen.extend(dict(original_event_id=uid,split='train',source='real',review=None,
                     media_hashes=[],role='visual_encoder_pretraining') for uid in manifest['encoder_sessions'])
    settings=dict(epochs=epochs,mode='weak_ami_speaker_only',seed=42,device='cpu',lr=.002,
                  selection='validation speaker match, then fewer cuts',group_dropout=.35,minimum_hold_s=2)
    if shared:
        settings.update(selection='fixed final epoch; no validation selection',mode='weak_ami_shared_mix',
                        group_dropout=None,base_visual_dropout=.35,
                        train_label_policy='tracked_target_only' if prior else 'all_weak_labels')
        if prior:
            settings['label_audit_sha256']=digest_file(output/'label-audit.json')
    identity=dict(format=CHECKPOINT_FORMAT,model_family=MODEL_FAMILY,config=cfg.to_dict(),clock_profiles=[CLOCK],
                  feature_space=manifest['feature_space'],feature_space_id=manifest['feature_space_id'],
                  seen_data=seen,encoder_sessions=manifest['encoder_sessions'],settings=settings,
                  training_code=dict(training_code(),ami_pretrain=digest_file(__file__)),corpus_sha256=fingerprint(manifest),
                  head_supervision={'weak_speaker_only':True},qualification='weak_ami_only',
                  production_approved=False,execute_allowed=False)
    if shared:
        identity['training_code']['ami_shared_v2.py']=digest_file(Path(__file__).with_name('ami_shared_v2.py'))
    atomic_json(output/'run-manifest.json',identity)
    for epoch in range(1,epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss,training=weak_pass(model,batches['train'],epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if shared and epoch<epochs:
            history.append(dict(epoch=epoch,train=training,validation=None))
            print(epoch,'train',training,flush=True)
            continue
        model.eval()
        with torch.no_grad():
            _,validation=weak_pass(model,batches['validation'])
        history.append(dict(epoch=epoch,train=training,validation=validation))
        rank=(validation['speaker_match'],-validation['mean_cuts'])
        if best is None or rank>best:
            best=rank
            save_torch(output/'best.pt',dict(identity,model_state=model.state_dict(),completed_epochs=epoch))
        print(epoch,validation,flush=True)
    winner,payload=load_policy(output/'best.pt')
    modes=['full','audio_ema','audio_rms','hold','audio_muted','video_content_muted','memory_reset_each_step']
    modes+=['speaker_muted'] if shared else ['mixed_audio','perception_muted']+[k+'_muted' for k in GROUPS]
    with torch.no_grad():
        results={k:weak_pass(winner,batches['validation'],ablation=k)[1] for k in modes}
    report=dict(qualification=identity['qualification'],production_approved=False,execute_allowed=False,
                status='completed',config=cfg.to_dict(),settings=settings,history=history,diagnostic=results,
                checkpoint_sha256=digest_file(output/'best.pt'),best_epoch=payload['completed_epochs'],
                warning='One validation meeting used for selection. Four repeated starts. Weak single-speaker labels only. No test, expert or production evidence.')
    if shared:
        report['warning']='Fixed last epoch. One validation meeting, four repeated starts; weak speaker labels only. No expert or test evidence.'
    atomic_json(output/'training-report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',default='.')
    parser.add_argument('--allow-weak',action='store_true',required=True)
    parser.add_argument('--output',required=True)
    sub=parser.add_subparsers(dest='mode',required=True)
    cmd=sub.add_parser('prepare')
    cmd.add_argument('--encoder',required=True)
    cmd.add_argument('--seconds',type=int,default=16)
    cmd.add_argument('--validation-only',action='store_true')
    cmd=sub.add_parser('train')
    cmd.add_argument('--inputs',required=True)
    cmd.add_argument('--epochs',type=int,default=25)
    args=parser.parse_args()
    root=Path(args.workspace).resolve()
    def run_path(name):
        result=(root/name).resolve()
        if not result.is_relative_to(root/'runs/v2'):
            raise ValueError('Use runs/v2 for research inputs and outputs')
        return result
    if args.mode=='prepare':
        prepare(root,run_path(args.output),root/args.encoder,args.seconds,args.validation_only)
    else:
        fit(run_path(args.inputs),run_path(args.output),args.epochs)
