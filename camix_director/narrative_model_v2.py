"""Time-based visual/audio story memory and set-supervised shot-intent learning."""
from collections import Counter
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn

from .action_tracks_v2 import FIELDS, feature_spec
from .contracts_v2 import fingerprint, integer, load_json, sha256
from .narrative_speech_v2 import SPEECH, spec as speech_spec
from .runtime import atomic_json
from .shared_asd_v2 import WIDTH, identity
from .storage import digest_file
from .training_state import save_torch

ROLES = ('subject','action','reaction','detail')
QUALIFICATIONS = ('reviewed_narrative_research','synthetic_smoke_only','ami_weak_story_only')
FORMAT = 'camix_narrative_head_v2'
VIEW = len(FIELDS)+WIDTH
STEP = VIEW+len(SPEECH)
SIZE = 3*STEP


def spec(language):
    return dict(code=digest_file(Path(__file__)),language=language,roles=list(ROLES),views=feature_spec(),
                speech=speech_spec(language),speaker=identity(),width=SIZE)


class StoryMemory:
    """No slot IDs or reference PGM. Separate 3s and 18s histories, in event time."""
    def __init__(self):
        self.last = self.short = self.long = self.valid = None

    def step(self,t,body,asd,speech,valid):
        n = len(valid)
        if (not math.isfinite(t) or valid.shape!=(n,) or valid.dtype!=np.bool_
                or body.shape!=(n,len(FIELDS)) or asd.shape!=(n,WIDTH) or speech.shape!=(len(SPEECH),)
                or not all(np.isfinite(v).all() for v in (body,asd,speech))
                or np.any((body<0)|(body>1)) or np.abs(asd).max()>12 or np.abs(speech).max()>1):
            raise ValueError('Invalid narrative evidence')
        if self.last is not None and (t<=self.last or self.valid.shape!=valid.shape):
            raise ValueError('Reversed narrative time or changed slots')
        voice = asd.astype(np.float32,copy=True)
        voice[:,:4] = np.tanh(voice[:,:4]/2.)
        now = np.concatenate((body,voice,np.broadcast_to(speech,(n,len(speech)))),1).astype(np.float32)
        now[~valid] = 0.
        if self.last is None or t-self.last>1.01:
            self.short = self.long = now
        else:
            active = (self.valid & valid)[:,None]
            def ema(old,tau):
                keep = math.exp(-(t-self.last)/tau)*active
                return (now+(old-now)*keep).astype(np.float32)
            self.short,self.long = ema(self.short,3.),ema(self.long,18.)
        self.last,self.valid = t,valid.copy()
        return np.concatenate((now,self.short,self.long),1)


class StoryHead(nn.Module):
    """Joint score for each camera/intent, equivariant to camera order."""
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(SIZE,32),nn.GELU())
        self.joint = nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,len(ROLES)))

    def forward(self,x,valid,roles):
        v = self.view(x)*valid.unsqueeze(-1)
        context = v.sum(-2,keepdim=True)/valid.sum(-1,keepdim=True).unsqueeze(-1).clamp_min(1)
        scores = self.joint(torch.cat((v,context.expand_as(v)),-1))
        return scores.masked_fill(~(valid.unsqueeze(-1)&roles),-1e6)


def target(ids,preferences,t):
    """Union alternatives, not independent negatives. Abstain on conflicting intentions."""
    accepted = np.zeros((len(ids),len(ROLES)),bool)
    for r in preferences:
        window = r['cut_window_s']
        if (r['context_program'] is not None or r['intent'] not in ROLES
                or (window and not window[0]<=t<=window[1])):
            continue
        for c in r['acceptable_cameras']:
            accepted[ids.index(c),ROLES.index(r['intent'])] = True
    if accepted.any(0).sum()!=1:
        return None
    return accepted


def batch(examples):
    if not examples:
        raise ValueError('No usable reviewed narrative targets')
    n = max(len(m) for _,m,_ in examples)
    x = np.zeros((len(examples),n,SIZE),np.float32)
    valid = np.zeros(x.shape[:2],bool)
    y = np.zeros((*x.shape[:2],len(ROLES)),bool)
    for i,(row,m,labels) in enumerate(examples):
        x[i,:len(m)],valid[i,:len(m)],y[i,:len(m)] = row,m,labels
    y &= valid[:,:,None]
    if not np.isfinite(x).all() or not (y.any(1).sum(1)==1).all():
        raise ValueError('Missing or conflicting narrative intent')
    return tuple(torch.from_numpy(z) for z in (x,valid,y))


def objective(scores,y):
    """Negative log probability of the entire set of acceptable camera/intent pairs."""
    all_scores = scores.flatten(1)
    good = all_scores.masked_fill(~y.flatten(1),-torch.inf)
    return (all_scores.logsumexp(1)-good.logsumexp(1)).mean()


def ablate(x,mode):
    if mode=='full':
        return x
    parts = x.clone().reshape(*x.shape[:-1],3,STEP)
    if mode=='no_language':
        parts[...,VIEW:] = 0
    elif mode=='no_history':
        parts[...,1:,:] = parts[...,:1,:].clone()
    elif mode=='no_body':
        parts[...,:len(FIELDS)] = 0
    elif mode=='no_speaker':
        parts[...,len(FIELDS):VIEW] = 0
    else:
        raise ValueError('Unknown narrative control')
    return parts.reshape_as(x)


@torch.inference_mode()
def evaluate(model,data,roles,mode='full'):
    x,valid,y = data
    scores = model(ablate(x,mode),valid,roles)
    best = scores.flatten(1).argmax(1)
    hits = y.flatten(1).gather(1,best[:,None]).squeeze(1)
    truth = y.any(1)
    predicted = best%len(ROLES)
    return dict(ticks=len(x),joint_hits=int(hits.sum()),loss=float(objective(scores,y)),
                intent_hits=int(truth.gather(1,predicted[:,None]).sum()),
                by_intent={k:dict(ticks=int(truth[:,i].sum()),joint_hits=int((hits&truth[:,i]).sum()),
                                 predicted=int((predicted==i).sum())) for i,k in enumerate(ROLES)})


def fit(groups,output,qualification,evidence,language='en',epochs=50,stop_file=None):
    integer(epochs,'narrative epochs',1,500)
    if qualification not in QUALIFICATIONS:
        raise ValueError('Unknown narrative supervision')
    train,val = (batch(groups[s]) for s in ('train','validation'))
    roles = train[2].any((0,1))
    if not roles[:2].all() or not val[2].any((0,1))[:2].all() or (val[2].any((0,1))&~roles).any():
        raise ValueError('Need subject and action on both splits; train every validation role')
    output = Path(output)
    output.mkdir(exist_ok=True,parents=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty narrative output')
    torch.set_num_threads(2)
    x,valid,y = train
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = StoryHead()
        optim = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
        for _ in range(epochs):
            for ids in torch.randperm(len(x)).split(128):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Narrative training stopped')
                loss = objective(model(x[ids],valid[ids],roles),y[ids])
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optim.step()
    model.eval()
    info = dict(qualification=qualification,epochs=epochs,seed=42,spec=spec(language),roles=roles.tolist(),
                training_media=sorted(set(evidence['training_media'])),provenance_id=fingerprint(evidence),
                professional_evidence=False,offline_only=True,production_approved=False,execute_allowed=False)
    report = dict(format='camix_narrative_training_v2',**info,train=evaluate(model,train,roles),
                  validation={k:evaluate(model,val,roles,k) for k in
                              ('full','no_language','no_history','no_body','no_speaker')},provenance=evidence)
    path = output/'narrative.pt'
    save_torch(path,dict(format=FORMAT,**info,state=model.state_dict()))
    report['checkpoint_sha256'] = digest_file(path)
    atomic_json(output/'narrative-training.json',report)
    return report


def load_head(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size>4*1024**2:
        raise ValueError('Missing or excessive narrative weights')
    p = torch.load(path,map_location='cpu',weights_only=True)
    if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('qualification') not in QUALIFICATIONS
            or p.get('offline_only') is not True or not isinstance(p.get('spec'),dict)
            or any(p.get(k) is not False for k in ('professional_evidence','execute_allowed','production_approved'))
            or p['spec']!=spec(p['spec'].get('language')) or not isinstance(p.get('roles'),list)
            or len(p['roles'])!=len(ROLES) or any(type(v)!=bool for v in p['roles']) or not all(p['roles'][:2])
            or not isinstance(p.get('training_media'),list) or not p['training_media']):
        raise ValueError('Not a compatible offline narrative model')
    sha256(p['provenance_id'])
    for h in p['training_media']:
        sha256(h)
    model = StoryHead()
    model.load_state_dict(p['state'],strict=True)
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError('Non-finite narrative weight')
    return model.eval(),p


def train_reviewed(root,corpus,output,epochs=50,language='auto',allow_synthetic=False,stop_file=None):
    from .action_probe_v2 import ActionProbe
    from .action_tracks_v2 import ActionTracks
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus, corpus_identity
    from .features_v2 import iter_features
    from .narrative_speech_v2 import SpeechClock, SpeechProbe
    from .prepare_v2 import IntervalCursor
    from .v2 import artifact_path
    doc = load_json(artifact_path(root,str(corpus)))
    groups = {'train':[],'validation':[]}
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in groups:
            raise ValueError('Omit sealed test events from narrative training')
    events = load_corpus(root,doc,allow_synthetic)
    for split in groups:
        intents = {r['intent'] for e in events if e.manifest['split']==split
                   for r in e.manifest['shot_preferences'] if r['context_program'] is None}
        if not {'subject','action'}<=intents:
            raise ValueError('Need reviewed absolute subject and action intervals on both splits')
    if any('shared_mix' not in e.header['identity'] or e.header['decision_hz']<1. for e in events):
        raise ValueError('Narrative training requires shared waveform events at 1 Hz or more')
    torch.set_num_threads(2)
    schema = spec(language)
    speech,body = SpeechProbe(root,language),ActionProbe(root)
    media,counts = set(),Counter()
    for e in events:
        m = e.manifest
        cams = m['cameras']
        ids = [c['id'] for c in cams]
        delay = m['clock']['delay_s']
        group = groups[m['split']]
        track,clock,memory = ActionTracks(ids),SpeechClock(speech,cams),StoryMemory()
        cursor = IntervalCursor(m['shot_preferences'])
        if m['split']=='train':
            media.update(c[k] for c in cams for k in ('audio_sha256','video_sha256') if c[k])
        for _,a in iter_features(root,e.cache_id):
            for i,block in enumerate(body.observe(cams,a,delay,stop_file)):
                t = float(a['times'][i])
                x,valid,_ = track.step(t,block)
                cue,_ = clock.step(t+delay,m['duration_s'],a['audio_end_s'][i,0],a['audio_mask'][i,0],stop_file)
                state = memory.step(t,x,a['visual'][i,:,-WIDTH:],cue,valid)
                labels = target(ids,cursor.at(t),t)
                if labels is not None and (labels&valid[:,None]).any():
                    group.append((state,valid,labels))
                    counts[m['split']+'_with_speech'] += int(cue[0])
                    if len(group)>50000:
                        raise ValueError('Limit narrative runs to 50000 supervised ticks per split')
        bind_media(root,m,verify=True)
    if schema!=spec(language):
        raise ValueError('Narrative extraction changed during training')
    qualification = 'synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_narrative_research'
    return fit(groups,output,qualification,dict(training_media=sorted(media),corpus=corpus_identity(events),
                                               counts=dict(counts)),language,epochs,stop_file)
