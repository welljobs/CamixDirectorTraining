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


def train(root,inputs,features,extension,speech_dir,output):
    from .ami_action_v2 import WINDOWS,read_features
    from .narrative_model_v2 import ROLES,StoryMemory,fit
    from .narrative_speech_v2 import spec
    shared,observations = read_features(inputs,features)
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
        for i,(x,valid,_) in enumerate(observations[stem][2]):
            t = TIMES[i]
            state = memory.step(t,x,voice[stem][0][i],spoken[stem][0][i],valid)
            # This is weak supervision, not ground truth of camera identity or editorial taste.
            visible = next((v for lo,hi,v in WINDOWS[stem] if lo<=t<hi),None)
            y = np.zeros((4,len(ROLES)),bool)
            if visible:
                for c in visible:
                    y[IDS.index(c),ROLES.index('action')] = True
            elif visible=='' and np.isfinite(weak[i]).all() and weak[i].sum()==1:
                y[:,ROLES.index('subject')] = weak[i]>.5
            if (y&valid[:,None]).any():
                groups[split].append((state,valid,y))
    info = dict(sources=evidence(inputs,features,extension,speech_dir),training_media=sorted(media),
                supervision='developer activity intervals else single speaking seat in explicit negatives',
                human_director_reviewed=False)
    report = fit(groups,output,'ami_weak_story_only',info)
    print(report['train'],report['validation'],flush=True)


class StoryPass:
    """Adapt P4 to the unchanged P2 replay harness. No access to event labels."""
    def __init__(self,model,roles,activity,spoken,mode):
        from .narrative_v2 import NarrativeReview
        self.story = NarrativeReview(model,roles,IDS,IDS,mode)
        self.activity = activity
        self.windows = {mode+'-'+stem+'-'+initial:data for stem,data in spoken.items() for initial in IDS}
        self.records = []

    def apply(self,p,r,sample):
        i = int((p['event_time_s']-1)*2)
        cues,ends = self.windows[p['generation']]
        # P2 may choose an approved activity alternative first.  P4 can only
        # delay the remaining ordinary learned proposal; it never vetoes P2.
        self.activity.apply(p,r,sample)
        self.story.apply(p,r,sample,cues[i],float(ends[i]))
        self.records.append(r['narrative'])


def review(root,inputs,features,extension,speech_dir,scenes,motion,policy,activity,head,reference,output):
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
    groups,records = {},[]
    for mode in ('learned','rule','visual_only','no_language','no_history','full'):
        layer = ActivityReview(action,IDS,IDS)
        if mode!='learned':
            layer = StoryPass(model,p['roles'],layer,spoken,mode)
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
        stats = summarize(rows,list(turns(rows)))
        positive = [r for r in rows if r['activity_target']]
        stats.update(activity_ticks=len(positive),activity_hits=sum(r['actual'] in r['activity_target'] for r in positive),
                     changes=sum(r['changed'] for r in rows),counts=dict(layer.story.counts) if mode!='learned' else {})
        groups[mode] = stats
        print(mode,stats['activity_hits'],stats['speaker_match'],stats['mean_cuts'],stats['changes'],flush=True)
        records.extend(rows)
    def export(name,items):
        path = output/name
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            w.writeheader()
            w.writerows(items)
        return digest_file(path)
    timeline = export('timeline.csv',records)
    issues = export('review.csv',[r for r in records if r.get('held') or r.get('changed')
                                  or r.get('topic_review') or r.get('reaction_review')])
    edit = save_shots(output/'A-start-preview.csv',edits) if len({e['clip'] for e in edits})==4 else None
    atomic_json(output/'validation-report.json',dict(format='camix_ami_narrative_diagnostic_v2',
        results=groups,timeline_sha256=timeline,review_sha256=issues,preview=edit,baseline_sha256=digest_file(trace),
        policy_sha256=digest_file(policy),activity_sha256=digest_file(activity),checkpoint_sha256=digest_file(head),
        runtime_sha256=digest_file(Path(__file__).with_name('narrative_v2.py')),
        speech_windows=sum(len(set(ends[cues[:,0]==1])) for stem,(cues,ends) in spoken.items() if stem in samples),
        production_approved=False,execute_allowed=False,professional_evidence=False,independent_test=False,
        warning='Single validation event. Four repeated starts, not four meetings. Weak seats and developer activity intervals.'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-weak',action='store_true',required=True)
    parser.add_argument('--confirm-narrative',action='store_true',required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    sub = parser.add_subparsers(dest='mode',required=True)
    for name in ('extend','speech','train','review'):
        cmd = sub.add_parser(name)
        keys = ['features','extension','speech-dir'] if name in ('train','review') else []
        if name=='review':
            keys.extend(['scenes','motion','policy','activity','head','reference'])
        for key in keys:
            cmd.add_argument('--'+key,type=Path,required=True)
    args = vars(parser.parse_args())
    args.pop('allow_weak')
    args.pop('confirm_narrative')
    fn = dict(extend=extend,speech=speech,train=train,review=review)[args.pop('mode')]
    root = Path.cwd()
    if any(not path.resolve().is_relative_to(root/'runs/v2') for path in args.values()):
        parser.error('Use workspace runs/v2 paths')
    fn(root,**args)
