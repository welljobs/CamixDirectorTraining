"""Development-only P4: true shared-mix observations; weak labels on the loss side only."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .ami_originals import validate_entry
from .ami_shared_v2 import empty_output, read_shared
from .contracts_v2 import fingerprint, load_json
from .runtime import atomic_json
from .shared_asd_v2 import SharedSpeaker, WIDTH, identity
from .storage import digest_file, metadata_only

IDS = list('ABCD')
TIMES = np.arange(1.,60.,.5)


def sources(root,shared):
    base = root/'data/ami_originals_576'
    entries = load_json(base/'source-manifest.json')['entries']
    checked = set()
    for pack in shared['packs']:
        stem,uid = pack['stem'],pack['session']
        original = base/'prepared_224_4x60'/(stem+'.npz')
        meta = metadata_only(original)
        if (meta['session_id']!=uid or meta['split']!=pack['split'] or meta['camera_ids']!=IDS
                or digest_file(original)!=pack['source_sha256'] or meta['human_reviewed'] is not False):
            raise ValueError('Mismatched development pack')
        cameras = []
        for who in IDS:
            cam = dict(id=who)
            for kind in ('video','audio'):
                row = next(e for e in entries if e['meeting']==uid and e['agent']==who and e['kind']==kind)
                path = base/validate_entry(row)
                if (not path.resolve().is_relative_to(base/'raw'/uid) or row['split']!=pack['split']
                        or row['sha256'] not in pack['media_hashes']
                        or row['sha256']!=meta['source_media_sha256'][who][kind]
                        or (path not in checked and digest_file(path)!=row['sha256'])):
                    raise ValueError('Unexpected AMI source')
                checked.add(path)
                cam[kind] = path.relative_to(root).as_posix()
                cam[kind+'_sha256'] = row['sha256']
                cam[kind+'_delay_s'] = 0.
                cam[kind+'_offset_s'] = meta['source_start_seconds']
            cameras.append(cam)
        yield pack,cameras


def extend(root,inputs,output):
    """Reuse all existing observations. Only decode the missing training suffix."""
    shared,_ = read_shared(inputs)
    empty_output(output)
    torch.set_num_threads(4)
    probe = SharedSpeaker(root)
    records = {}
    for pack,cameras in sources(root,shared):
        stem = pack['stem']
        with np.load(inputs/(stem+'.npz'),allow_pickle=False) as z:
            x = z['visual'][...,-WIDTH:]
            ends = z['audio_end_s'][:,0]
        if len(x)<len(TIMES):
            if pack['split']!='train':
                raise ValueError('Do not extend evaluation scenes')
            r = probe.extract(cameras,TIMES[len(x):],60.)
            if not r['valid'].all():
                raise ValueError('Incomplete shared waveform')
            x = np.concatenate((x,r['asd']))
            ends = np.concatenate((ends,r['end_s']))
        if not np.allclose(ends,np.floor(TIMES*25)/25,rtol=0,atol=1e-6):
            raise ValueError('Unexpected ASD clock')
        path = output/(stem+'.npz')
        np.savez_compressed(path,asd=x,ends=ends)
        records[stem] = digest_file(path)
        print(stem,'shared waveform ticks',len(x),flush=True)
    atomic_json(output/'extension.json',dict(shared=fingerprint(shared),spec=identity(),records=records,
                                           production_approved=False,execute_allowed=False))


def speech(root,inputs,output):
    from .narrative_speech_v2 import SpeechProbe, SpeechClock, spec
    shared,_ = read_shared(inputs)
    empty_output(output)
    torch.set_num_threads(2)
    probe = SpeechProbe(root,'en')
    records = {}
    for pack,cameras in sources(root,shared):
        clock = SpeechClock(probe,cameras)
        x,ends = zip(*(clock.step(t,60.,np.floor(t*25)/25,True) for t in TIMES))
        path = output/(pack['stem']+'.npz')
        np.savez_compressed(path,cues=np.stack(x),ends=np.array(ends))
        records[pack['stem']] = digest_file(path)
        print(pack['stem'],'speech windows',len(set(e for e,v in zip(ends,x) if v[0])),flush=True)
    atomic_json(output/'speech.json',dict(shared=fingerprint(shared),spec=spec('en'),records=records,
                                         production_approved=False,execute_allowed=False))


def read_windows(directory,name,shared,schema):
    doc = load_json(directory/(name+'.json'))
    if (doc['spec']!=schema or doc['shared']!=fingerprint(shared)
            or doc['production_approved'] is not False or doc['execute_allowed'] is not False):
        raise ValueError('Mismatched narrative '+name)
    for pack in shared['packs']:
        stem = pack['stem']
        path = directory/(stem+'.npz')
        if path.is_symlink() or path.stat().st_size>1024**2 or digest_file(path)!=doc['records'][stem]:
            raise ValueError('Changed narrative observations')
        with np.load(path,allow_pickle=False) as z:
            ends = z['ends']
            if name=='extension':
                x = z['asd']
                expected = np.floor(TIMES*25)/25
                shape = (118,4,WIDTH)
            else:
                from .narrative_speech_v2 import SPEECH
                x = z['cues']
                expected = np.floor((TIMES-.5)/2)*2
                expected[expected<4] = 0
                shape = (118,len(SPEECH))
            if (not np.array_equal(ends,expected) or x.shape!=shape or not np.isfinite(x).all()
                    or (x[ends==0]!=0).any()):
                raise ValueError('Clock or shape error in narrative observations')
            yield stem,(x,ends)


def evidence(inputs,features,extension,speech_dir):
    from .ami_action_v2 import WINDOWS
    return dict(shared=digest_file(inputs/'shared-packs.json'),body=digest_file(features/'actions.json'),
                voice=digest_file(extension/'extension.json'),speech=digest_file(speech_dir/'speech.json'),
                windows=fingerprint(WINDOWS))


def read_pictures(root,inputs,pictures,observations):
    from .ami_aesthetics_v2 import read_features
    images = {}
    for pack,original,_ in read_features(inputs,pictures):
        stem = pack['stem']
        path = root/'data/ami_originals_576/prepared_224_4x60'/(stem+'.npz')
        if digest_file(path)!=pack['source_sha256']:
            raise ValueError('Fusion source changed')
        with np.load(path,allow_pickle=False) as z:
            if not np.allclose(TIMES[:,None]-z['media_age'][:,:,0],observations[stem][1],atol=1e-5,rtol=0):
                raise ValueError('Mismatched fusion frame clocks')
        images[stem] = original
    return images


def weak_target(stem,weak,j):
    from .ami_action_v2 import WINDOWS
    from .narrative_model_v2 import ROLES
    visible = next((v for lo,hi,v in WINDOWS[stem] if lo<=TIMES[j]<hi),None)
    y = np.zeros((4,len(ROLES)),bool)
    if visible:
        for c in visible:
            y[IDS.index(c),ROLES.index('action')] = True
    elif visible=='' and np.isfinite(weak[j]).all() and weak[j].sum()==1:
        y[:,ROLES.index('subject')] = weak[j]>.5
    return y


def crosscheck(rows,packs,sources):
    """Leave one *training* meeting out, not one clip. Never fit on ES2008a."""
    from .fusion_model_v2 import fit
    train = {p['stem']:p for p in packs if p['split']=='train'}
    sessions = {p['session'] for p in train.values()}
    if sessions!={'ES2006a','ES2007a'} or any(r.clip not in train for r in rows):
        raise ValueError('Cross-check requires the two original development training meetings')
    folds = {}
    for held in sorted(sessions):
        groups = dict(train=[],validation=[])
        media = dict(train=set(),validation=set())
        for row in rows:
            pack = train[row.clip]
            split = 'validation' if pack['session']==held else 'train'
            groups[split].append(row)
            media[split].update(pack['media_hashes'])
        if media['train']&media['validation']:
            raise ValueError('Repeated media across subject cross-check folds')
        info = dict(training_media=sorted(media['train']),sources=sources,held_out=held)
        report = fit(groups,None,'ami_weak_fusion_only',info,balance_subject=True,diagnostic_only=True)
        values = report['validation']
        folds[held] = dict(base=values['unbalanced'],balanced=values['full'],
                           comparison=report['balance_comparison'],blockers=report['blockers'])
    return folds


def train(root,inputs,features,extension,speech_dir,output,*,episode=False,pictures=None,balance_subject=False,
          calibrate=False,training_scenes=None,scenes=None):
    from .ami_action_v2 import read_features
    from .narrative_model_v2 import StoryMemory,fit
    from .narrative_speech_v2 import spec
    if episode or pictures:
        from .episode_v2 import EpisodeMemory
        from .episode_model_v2 import fit,HORIZON
    shared,observations = read_features(inputs,features)
    director = training_scenes is not None
    if director:
        from .ami_director_scenes_v2 import read
        from .ami_rhythm_v2 import inputs_for_review
        from .director_training_v2 import Availability,EvidenceHistory,spec as director_spec
        from collections import Counter
        if not pictures or not scenes or episode:
            raise ValueError('Integrated director needs training and validation scenes and pictures')
        masks = read(training_scenes,shared)
        _,clips = inputs_for_review(root,inputs,scenes)
        masks.update({s['stem']:s['observations'] for s,_ in clips})
        coverage = {k:Counter() for k in ('train','validation')}
    if pictures:
        from .fusion_model_v2 import Example,fit,join
        images = read_pictures(root,inputs,pictures,observations)
    spoken = dict(read_windows(speech_dir,'speech',shared,spec('en')))
    voice = dict(read_windows(extension,'extension',shared,identity()))
    groups = {'train':[],'validation':[]}
    media = set()
    for pack in shared['packs']:
        stem,split = pack['stem'],pack['split']
        if split=='train':
            media.update(pack['media_hashes'])
        original = root/'data/ami_originals_576/prepared_224_4x60'/(stem+'.npz')
        if digest_file(original)!=pack['source_sha256']:
            raise ValueError('Training sources changed')
        with np.load(original,allow_pickle=False) as z:
            weak = z['preferences'][:,1:]
            if not np.array_equal(z['times'],TIMES) or weak.shape!=(118,4):
                raise ValueError('Unmatched weak supervision')
        memory = StoryMemory()
        if director:
            availability = Availability(IDS)
            recent = EvidenceHistory()
            times,ends,_ = observations[stem]
            arrays = dict(times=times,video_mask=np.ones_like(ends),video_end_s=ends,video_available_s=ends)
        if episode or pictures:
            history = EpisodeMemory()
        for i,(x,valid,_) in enumerate(observations[stem][2]):
            t = TIMES[i]
            asd = voice[stem][0][i]
            if director:
                valid,asd,_ = availability.step(masks[stem][i],arrays,i,valid,asd)
                coverage[split][str(int(valid.sum()))] += 1
            state = memory.step(t,x,asd,spoken[stem][0][i],valid)
            j = i
            if episode or pictures:
                state,_ = history.step(t,state,valid,spoken[stem][0][i],spoken[stem][1][i])
                j = int(np.searchsorted(TIMES,t+HORIZON))
                if j<len(TIMES) and TIMES[j]!=t+HORIZON:
                    raise ValueError('Unmatched future label clock')
                if pictures:
                    vector,mask = join(state,valid,IDS,images[stem][i])
                    past = recent.step(t,vector,mask) if director else ()
                    y = weak_target(stem,weak,i)
                    if mask.sum()>=2 and (y&mask[:,None]).any():
                        future = weak_target(stem,weak,j) if j<len(TIMES) else None
                        groups[split].append(Example(vector,mask,y,future,clip=stem,t=t,period=.5,
                                                     event=pack['session'],past=past))
                    elif director and y.any():
                        coverage[split]['skipped_labelled'] += 1
                    continue
                if j>=len(TIMES):
                    continue
            # This is weak supervision, not ground truth of camera identity or editorial taste.
            y = weak_target(stem,weak,j)
            if (y&valid[:,None]).any():
                groups[split].append((state,valid,y))
    info = dict(sources=evidence(inputs,features,extension,speech_dir),training_media=sorted(media),
                supervision='developer activity intervals else single speaking seat in explicit negatives',
                human_director_reviewed=False)
    qualification = 'ami_weak_episode_only' if episode else 'ami_weak_story_only'
    if pictures:
        qualification = 'ami_weak_fusion_only'
        info['sources']['pictures'] = digest_file(pictures/'measurements.json')
        if director:
            info.update(availability_spec=director_spec(),scene_ticks=coverage,
                        training_scenes=digest_file(training_scenes/'training-scenes.json'))
            info['sources']['validation_scenes'] = digest_file(scenes/'scene-manifest.json')
        elif balance_subject:
            info['training_meeting_folds'] = crosscheck(groups['train'],shared['packs'],info['sources'])
    options = dict(balance_subject=balance_subject,calibrate=calibrate,director=director) if pictures else {}
    report = fit(groups,output,qualification,info,**options)
    if director:
        print('Director training',coverage,report['confidence']['thresholds'],flush=True)
    else:
        print(report['train'],report['validation'],flush=True)
    return report


class StoryPass:
    """Adapt P4 to the unchanged P2 replay harness. No access to event labels."""
    def __init__(self,model,roles,activity,spoken,mode,episode=None,fusion=None,images=None):
        from .narrative_v2 import NarrativeReview
        self.story = NarrativeReview(model,roles,IDS,IDS,mode,episode=episode)
        self.activity = activity
        self.windows = {mode+'-'+stem+'-'+initial:data for stem,data in spoken.items() for initial in IDS}
        self.fusion = fusion
        if fusion:
            self.pictures = {mode+'-'+stem+'-'+initial:x for stem,x in images.items() for initial in IDS}
        self.records = []

    def apply(self,p,r,sample):
        i = int((p['event_time_s']-1)*2)
        cues,ends = self.windows[p['generation']]
        # P2 may choose an approved activity alternative first.  P4 can only
        # delay the remaining ordinary learned proposal; it never vetoes P2.
        self.activity.apply(p,r,sample)
        self.story.apply(p,r,sample,cues[i],float(ends[i]),duration=60.)
        if self.fusion:
            result = self.fusion.score(p,r,self.story.evidence,self.pictures[p['generation']][i],60.)
            r['narrative'].update({'fusion_'+k:v for k,v in result.items()})
        self.records.append(r['narrative'])


class IsolatedTrial:
    """Adapt either the legacy hold-only probe or the complete isolated director."""
    def __init__(self,layer):
        from .director_trial_v2 import SimulatedEdit
        self.layer = layer
        fusion = getattr(layer,'fusion',None)
        self.edit = SimulatedEdit(IDS if fusion and fusion.info['director'] else ())

    def apply(self,p,r,sample):
        self.layer.apply(p,r,sample)
        score = {k[7:]:v for k,v in self.layer.records[-1].items() if k.startswith('fusion_')}
        self.edit.apply(p,r,score)


def trial_summary(rows,reference,baseline):
    from .ami_rhythm_v2 import matched_turns,summarize,turns
    changed = set()
    for r,old in zip(rows,reference,strict=True):
        if any(r[k]!=old[k] for k in ('clip','initial','time_s')):
            raise ValueError('Unmatched confidence trial tick')
        # Attach evaluation labels only after the entire trial has finished.
        for k in ('words','weak_speaker','activity_target'):
            r[k] = old[k]
        r['reference_camera'] = old['actual']
        if r['actual']!=old['actual']:
            changed.add((r['clip'],r['time_s']))
    segments = list(turns(rows))
    stats = summarize(rows,segments)
    stats['activity_hits'] = sum(r['actual'] in r['activity_target'] for r in rows if r['activity_target'])
    shifts = matched_turns(list(turns(reference)),segments)
    blockers = [k for k in ('unsafe_cuts','manual_ticks','mean_rapid_returns','vacant_ticks')
                if stats[k]>baseline[k]]
    for key in ('short','long'):
        if shifts[key]['lost']>shifts[key]['gained'] or shifts[key]['delayed']>shifts[key]['earlier']:
            blockers.append(key+'_turns')
    for key in ('activity_hits','speaker_match'):
        if stats[key]<baseline[key]:
            blockers.append(key)
    holds = sum(r['reason']=='simulation_confidence_hold' for r in rows)
    handoffs = sum(r['reason']=='simulation_subject_handoff' for r in rows)
    if not holds and not handoffs:
        if changed:
            raise ValueError('Isolated trial diverged without an intervention')
        blockers.append('no_eligible_intervention')
    return dict(stats=stats,turns=shifts,direct_holds=holds,direct_handoffs=handoffs,unique_changed=len(changed),
                changed=sum(r['actual']!=r['reference_camera'] for r in rows),blockers=blockers,
                offline_only=True,production_approved=False,execute_allowed=False)


def review_intervals(rows):
    """Post-replay review priorities, not new annotations. Collapse repeated starts by source interval."""
    from .ami_rhythm_v2 import turns
    intervals = {}
    for turn in turns(rows):
        key = turn['clip'],turn['start_s'],turn['speaker']
        item = intervals.setdefault(key,dict(clip=key[0],start_s=key[1],end_s=key[1]+turn['duration_s'],
            weak_seat=key[2],missed_starts='',delayed_starts='',longest_wait_s=0.))
        if not turn['covered']:
            item['missed_starts'] += turn['initial']
        elif turn['delay_or_miss_s']>0:
            item['delayed_starts'] += turn['initial']
        item['longest_wait_s'] = max(item['longest_wait_s'],turn['delay_or_miss_s'])
    return sorted((v for v in intervals.values() if v['longest_wait_s']),
                  key=lambda v:(-len(v['missed_starts']),-v['longest_wait_s'],v['clip'],v['start_s']))


def paired_diagnostic(rows,stats,baseline,segments,original):
    """Compare closed-loop paths, counting repeated starts separately from unique moments."""
    from .ami_rhythm_v2 import matched_turns
    shifts = matched_turns(original,segments)
    starts = {}
    for initial in IDS:
        part = [r for r in rows if r['initial']==initial]
        def net(key):
            return sum(int(r['actual'] in r[key])-int(r['p2'] in r[key]) for r in part if r[key])
        starts[initial] = dict(changed=sum(r['changed'] for r in part),
                               speaker_delta=net('weak_speaker'),activity_delta=net('activity_target'))
    regressions = [key for key in ('unsafe_cuts','manual_ticks','mean_rapid_returns','vacant_ticks')
                   if stats[key]>baseline[key]]
    for key in ('speaker_delta','activity_delta'):
        if any(s[key]<0 for s in starts.values()):
            regressions.append(key)
    for label,shift in shifts.items():
        if shift['lost']>shift['gained']:
            regressions.append(label+'_turns')
    def unique(key):
        return len({(r['clip'],r['time_s']) for r in rows if r.get(key)})
    return dict(by_start=starts,turns=shifts,unique_held=unique('held'),unique_changed=unique('changed'),
                regressions=regressions,non_regression=not regressions)


def forecast_diagnostic(rows,labels,windows,horizon):
    """Score after replay; the four starting cameras are not independent observations."""
    unique = {}
    for r in rows:
        key = (r['clip'],r['time_s'])
        prediction = tuple(r.get(k) for k in ('future_view','future_role','future_time_s','episode_event'))
        if unique.setdefault(key,prediction)!=prediction:
            raise ValueError('Episode observations changed across starting cameras')
    hits = scored = known = 0
    for (clip,t),(view,role,stamp,_) in unique.items():
        future = t+horizon
        if view is not None and (stamp!=future or (clip,future) not in labels):
            raise ValueError('Episode forecast target outside replay clock')
        if (clip,future) not in labels:
            continue
        visible = next((v for lo,hi,v in windows[clip] if lo<=future<hi),None)
        words = labels[clip,future]
        if not visible and not (visible=='' and len(words)==1):
            continue
        known += 1
        if view is not None:
            scored += 1
            hits += int(view in (visible or words) and role==('action' if visible else 'subject'))
    return dict(unique_ticks=len(unique),labelled=known,scored=scored,abstained=known-scored,joint_hits=hits)


def compare_fusion(rows,windows,audit):
    """Paired comparisons on the same P4 trajectory, not a new closed loop."""
    from .fusion_v2 import Comparison
    calibrated = audit.comparison.reliability is not None
    by_start = {c:Comparison(calibrated) for c in IDS}
    by_intent = {k:Comparison(calibrated) for k in ('subject','action')}
    unique,reviewed,gains,losses = set(),set(),set(),set()
    for r in rows:
        t = r['time_s']
        visible = next((v for lo,hi,v in windows[r['clip']] if lo<=t<hi),None)
        if not visible and not (visible=='' and r['weak_speaker']):
            continue
        key = (r['clip'],t)
        unique.add(key)
        record = dict(view=r.get('fusion_view'),status=r['fusion_status'])
        if r.get('fusion_confidence') is not None:
            for k in ('raw_confidence','confidence','confident','valid_views'):
                record[k] = r['fusion_'+k]
        accepted = visible or r['weak_speaker']
        if record['status']=='review':
            reviewed.add(key)
            before = r['selected'] is not None and r['selected'] in accepted
            after = record['view'] in accepted
            if before!=after:
                (gains if after else losses).add(key)
        for group in (audit.comparison,by_start[r['initial']],by_intent['action' if visible else 'subject']):
            group.add(r['selected'],record,accepted)
    # One moment can gain for one start and lose for another. Report both.
    return dict(unique_labelled=len(unique),unique_review=len(reviewed),
                unique_review_gains=len(gains),unique_review_losses=len(losses),
                by_start={k:v.report() for k,v in by_start.items()},
                by_intent={k:v.report() for k,v in by_intent.items()})


def review(root,inputs,features,extension,speech_dir,scenes,motion,policy,activity,head,reference,output,
           episode=None,fusion=None,pictures=None,confidence_loop=False):
    from .ami_action_v2 import read_features,WINDOWS
    from .ami_rhythm_v2 import inputs_for_review,motion_spec,replay,transcript,summarize,turns
    from .activity_model_v2 import load_head as load_activity
    from .activity_v2 import ActivityReview
    from .cutlist_v2 import save_shots
    from .policy_runtime_v2 import StreamingDirector
    from .narrative_model_v2 import load_head
    from .narrative_speech_v2 import spec
    shared,data = read_features(inputs,features)
    _,clips = inputs_for_review(root,inputs,scenes)
    prior = load_json(reference/'validation-report.json')
    trace = reference/'timeline.csv'
    if (prior['format']!='camix_ami_activity_diagnostic_v2' or prior['timeline_sha256']!=digest_file(trace)
            or digest_file(policy)!=prior['policy_sha256'] or digest_file(activity)!=prior['activity_sha256']):
        raise ValueError('Unmatched P2 reference')
    with trace.open(encoding='utf-8-sig') as f:
        baseline = [r for r in csv.DictReader(f) if r['mode']=='learned']
    model,p = load_head(head)
    training = load_json(head.with_name('narrative-training.json'))
    if (p['qualification']!='ami_weak_story_only' or training['checkpoint_sha256']!=digest_file(head)
            or fingerprint(training['provenance'])!=p['provenance_id']
            or training['provenance']['sources']!=evidence(inputs,features,extension,speech_dir)
            or any(set(v['media_hashes'])&set(p['training_media']) for v in shared['packs'] if v['split']=='validation')):
        raise ValueError('Unmatched training or evaluation media')
    spoken = dict(read_windows(speech_dir,'speech',shared,spec('en')))
    audit = joint = images = None
    held_out = {h for v in shared['packs'] if v['split']=='validation' for h in v['media_hashes']}
    if episode is not None:
        from .episode_model_v2 import EpisodeAudit
        audit = EpisodeAudit(episode,'en',weak_sources=(training['provenance']['sources'],held_out))
    if fusion is not None:
        from .fusion_v2 import FusionAudit
        source = dict(training['provenance']['sources'],pictures=digest_file(pictures/'measurements.json'))
        if load_json(fusion.with_name('fusion-training.json')).get('director'):
            source['validation_scenes'] = digest_file(scenes/'scene-manifest.json')
        joint = FusionAudit(fusion,'en',IDS,weak_sources=(source,held_out))
        images = read_pictures(root,inputs,pictures,data)
    if confidence_loop and (joint is None or joint.stability is None):
        raise ValueError('Isolated trial needs a calibrated development fusion checkpoint')
    probe = load_json(motion/'motion.json')
    if any(probe[k]!=v for k,v in motion_spec(scenes).items()):
        raise ValueError('Unmatched motion observations')
    observations,samples = {},{}
    for scene,a in clips:
        stem = scene['stem']
        times,ends,observations[stem] = data[stem]
        path = motion/(stem+'.json')
        if (not np.array_equal(times,a['times']) or not np.allclose(a['video_end_s'],ends,atol=1e-5,rtol=0)
                or digest_file(path)!=probe['records'][stem]):
            raise ValueError('Mismatched narrative frame or motion clock')
        samples[stem] = load_json(path)
    torch.set_num_threads(1)
    action,_ = load_activity(activity)
    actor = StreamingDirector(policy,min_hold_s=2.)
    if actor.checkpoint['corpus_sha256']!=fingerprint(shared):
        raise ValueError('Shared policy changed')
    labels = transcript(root/'data/ami_originals_576/sources/ami_public_manual_1.6.2.zip',clips)
    empty_output(output)
    groups,records,paths = {},[],{}
    for mode in ('learned','rule','visual_only','no_language','no_history','full'):
        layer = ActivityReview(action,IDS,IDS)
        if mode!='learned':
            layer = StoryPass(model,p['roles'],layer,spoken,mode,audit if mode=='full' else None,
                              joint if mode=='full' else None,images)
        rows,edits,_ = replay(actor,mode,clips,samples,activity=layer,observations=observations)
        for i,(r,old) in enumerate(zip(rows,baseline,strict=True)):
            if any(str(r[k])!=old[k] for k in ('clip','initial','time_s')):
                raise ValueError('Unmatched reference tick')
            if mode=='learned' and any(str(r[k])!=old[k] for k in ('pgm','reason','actual','status','immediate_low')):
                raise ValueError('Protected P2 baseline diverged')
            if mode!='learned':
                r.update(layer.records[i])
            t = r['time_s']
            words = labels[r['clip'],t]
            target = next((v for lo,hi,v in WINDOWS[r['clip']] if lo<=t<hi),None)
            r.update(words=words,weak_speaker=words if len(words)==1 else '',activity_target=target or '',
                     p2=old['actual'],changed=int(old['actual']!=r['actual']))
        segments = list(turns(rows))
        stats = summarize(rows,segments)
        positive = [r for r in rows if r['activity_target']]
        stats.update(activity_ticks=len(positive),activity_hits=sum(r['actual'] in r['activity_target'] for r in positive),
                     changes=sum(r['changed'] for r in rows),counts=dict(layer.story.counts) if mode!='learned' else {})
        if mode=='learned':
            original = segments
        else:
            stats['paired'] = paired_diagnostic(rows,stats,groups['learned'],segments,original)
        if mode=='full':
            stats['unique_episode_events'] = len({(r['clip'],r['time_s']) for r in rows if r.get('episode_event')})
            if audit:
                stats['forecast'] = forecast_diagnostic(rows,labels,WINDOWS,audit.info['horizon_s'])
            if joint:
                stats['fusion'] = compare_fusion(rows,WINDOWS,joint)
        paths[mode] = [r['actual'] for r in rows]
        groups[mode] = stats
        print(mode,stats['activity_hits'],stats['speaker_match'],stats['mean_cuts'],stats['changes'],flush=True)
        records.extend(rows)
    def export(name,items,schema=None):
        path = output/name
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w = csv.DictWriter(f,fieldnames=schema or list(dict.fromkeys(k for r in records for k in r)))
            w.writeheader()
            w.writerows(items)
        return digest_file(path)
    timeline = export('timeline.csv',records)
    issues = export('review.csv',[r for r in records if r.get('held') or r.get('changed')
                                  or r.get('topic_review') or r.get('reaction_review') or r.get('blocked_reason')
                                  or r.get('episode_event') or r.get('fusion_status')=='review'])
    edit = save_shots(output/'A-start-preview.csv',edits) if len({e['clip'] for e in edits})==4 else None
    trial = None
    if confidence_loop:
        independent = FusionAudit(fusion,'en',IDS,weak_sources=(source,held_out))
        if (independent.sha!=joint.sha or digest_file(policy)!=prior['policy_sha256']
                or digest_file(activity)!=prior['activity_sha256'] or digest_file(head)!=training['checkpoint_sha256']):
            raise ValueError('Checkpoint changed between replays')
        trial_story = StoryPass(model,p['roles'],ActivityReview(action,IDS,IDS),spoken,'full',
                                fusion=independent,images=images)
        candidate,_,_ = replay(StreamingDirector(policy,min_hold_s=2.),'full',clips,samples,
                               activity=IsolatedTrial(trial_story),observations=observations)
        for row,story in zip(candidate,trial_story.records,strict=True):
            row.update({k:v for k,v in story.items() if k.startswith('fusion_')})
        trial = trial_summary(candidate,[r for r in records if r['mode']=='full'],groups['full'])
        trial['audit'] = independent.report()
        trial['timeline_sha256'] = export('isolated-timeline.csv',candidate,
                                          list(dict.fromkeys(k for r in candidate for k in r)))
        if joint.info['director']:
            queue = review_intervals(candidate)
            trial['review_intervals'] = len(queue)
            trial['intervals_sha256'] = export('director-issues.csv',queue,
                ['clip','start_s','end_s','weak_seat','missed_starts','delayed_starts','longest_wait_s'])
            trial['blockers'] += ['weak_labels_only','single_development_event']
            trial['training_blockers'] = load_json(fusion.with_name('fusion-training.json'))['blockers']
            trial['trial_code'] = digest_file(Path(__file__).with_name('director_trial_v2.py'))
    atomic_json(output/'validation-report.json',dict(format='camix_ami_narrative_diagnostic_v2',
        results=groups,timeline_sha256=timeline,review_sha256=issues,preview=edit,baseline_sha256=digest_file(trace),
        policy_sha256=digest_file(policy),activity_sha256=digest_file(activity),checkpoint_sha256=digest_file(head),
        runtime_sha256=digest_file(Path(__file__).with_name('narrative_v2.py')),
        activity_runtime_sha256=digest_file(Path(__file__).with_name('activity_v2.py')),
        episode_runtime_sha256=digest_file(Path(__file__).with_name('episode_v2.py')),
        episode=audit.report() if audit else None,
        fusion=joint.report() if joint else None,
        confidence_loop=trial,
        identical_to_full=[k for k,v in paths.items() if k!='full' and v==paths['full']],
        speech_windows=sum(len(set(ends[cues[:,0]==1])) for stem,(cues,ends) in spoken.items() if stem in samples),
        production_approved=False,execute_allowed=False,professional_evidence=False,independent_test=False,
        warning='Single validation event. Four repeated starts, not four meetings. Weak seats and developer activity intervals.'))


def director(root,inputs,output,training_scenes=None,**args):
    """One reproducible development job. Never change the protected reference or access test events."""
    empty_output(output)
    if training_scenes is None:
        from .ami_director_scenes_v2 import prepare
        training_scenes = output/'training-scenes'
        prepare(root,inputs,training_scenes)
    params = {k:args[k] for k in ('features','extension','speech_dir','pictures','scenes')}
    train(root,inputs,output=output/'training',training_scenes=training_scenes,**params)
    review(root,inputs,output=output/'review',fusion=output/'training/fusion.pt',confidence_loop=True,**args)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-weak',action='store_true',required=True)
    parser.add_argument('--confirm-narrative',action='store_true',required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    sub = parser.add_subparsers(dest='mode',required=True)
    for name in ('extend','speech','train','episode-train','fusion-train','review','director'):
        cmd = sub.add_parser(name)
        keys = ['features','extension','speech-dir'] if name not in ('extend','speech') else []
        if name in ('fusion-train','review','director'):
            cmd.add_argument('--pictures',type=Path,required=name!='review')
            cmd.add_argument('--confirm-aesthetic',action='store_true')
        if name=='fusion-train':
            cmd.add_argument('--balance-subject',action='store_true')
            cmd.add_argument('--calibrate',action='store_true')
        if name in ('review','director'):
            keys.extend(['scenes','motion','policy','activity','head','reference'])
            cmd.add_argument('--episode',type=Path)
        if name=='director':
            cmd.add_argument('--training-scenes',type=Path)
        if name=='review':
            cmd.add_argument('--confidence-loop',action='store_true')
            cmd.add_argument('--fusion',type=Path)
        for key in keys:
            cmd.add_argument('--'+key,type=Path,required=True)
    args = vars(parser.parse_args())
    args.pop('allow_weak')
    args.pop('confirm_narrative')
    mode = args.pop('mode')
    balance = args.pop('balance_subject',False)
    calibrate = args.pop('calibrate',False)
    trial = args.pop('confidence_loop',False)
    if (args.pop('confirm_aesthetic',False)!=bool(args.get('pictures')) or
            (mode=='review' and bool(args.get('pictures'))!=bool(args.get('fusion')))):
        parser.error('Fusion needs --pictures, --confirm-aesthetic and (for review) --fusion')
    fn = dict(extend=extend,speech=speech,train=train,review=review,director=director)['train' if mode in ('episode-train','fusion-train') else mode]
    root = Path.cwd()
    if any(path is not None and not path.resolve().is_relative_to(root/'runs/v2') for path in args.values()):
        parser.error('Use workspace runs/v2 paths')
    if mode=='episode-train':
        args['episode'] = True
    if mode=='fusion-train':
        args['balance_subject'] = balance
        args['calibrate'] = calibrate
    if trial:
        args['confidence_loop'] = True
    fn(root,**args)
