"""Offline P4.2 competing risks on reviewed preferences, never an instruction to cut."""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn

from .contracts_v2 import fingerprint, integer, load_json, sha256
from .narrative_model_v2 import ROLES, SIZE, StoryMemory, spec as story_spec
from .runtime import atomic_json
from .storage import digest_file
from .training_state import save_torch

FORMAT = 'camix_shot_timing_v2'
OUTCOMES = ('hold','cut_in','return','other_cut')
QUALIFICATIONS = ('reviewed_timing_research','synthetic_smoke_only')
MAX_SECONDS = 8
IGNORE = -100
LIMITS = dict(offline_only=True,professional_evidence=False,production_approved=False,execute_allowed=False)


def spec(language):
    return dict(code=digest_file(Path(__file__)),story=story_spec(language),outcomes=list(OUTCOMES),
                max_seconds=MAX_SECONDS,bin_seconds=1)


@dataclass
class Shot:
    start: float
    end: float
    camera: str
    role: str
    outcome: str | None = None


def timeline(preferences):
    """Only exact, unambiguous intervals. Never bridge even a sub-tick gap."""
    changes = {}
    for row in preferences:
        for key in ('start_s','end_s'):
            changes.setdefault(row[key],[]).append((key,row))
    edges = sorted(changes)
    active,shots = {},[]
    for start,end in zip(edges,edges[1:]):
        for key,row in changes[start]:
            if key=='start_s':
                active[row['id']] = row
            else:
                active.pop(row['id'])
        if len(active)!=1:
            continue
        row = next(iter(active.values()))
        role = row['intent']
        if (row['cut_window_s'] is not None or row['context_program'] is not None
                or role not in ROLES or len(row['acceptable_cameras'])!=1):
            continue
        camera = row['acceptable_cameras'][0]
        if shots and (shots[-1].end,shots[-1].camera,shots[-1].role)==(start,camera,role):
            shots[-1].end = end
        else:
            shots.append(Shot(start,end,camera,role))
    for i,(a,b) in enumerate(zip(shots,shots[1:])):
        if a.end!=b.start or a.camera==b.camera:
            continue
        if a.role=='subject' and b.role!='subject':
            a.outcome = 'cut_in'
        elif a.role!='subject' and b.role=='subject':
            # A true return requires the previous observed subject, not any speaker.
            if not i or shots[i-1].outcome!='cut_in':
                continue
            a.outcome = 'return' if shots[i-1].camera==b.camera else 'other_cut'
        else:
            a.outcome = 'other_cut'
    return shots


def labels(shot,t):
    """Conditional transitions for (0,1], (1,2], ... . Unknown boundary is censored."""
    if not shot.start<=t<shot.end:
        raise ValueError('Tick outside reviewed interval')
    index = math.ceil(shot.end-t)-1
    y = np.full(MAX_SECONDS,IGNORE,np.int64)
    y[:index] = 0
    if shot.outcome is not None and index<MAX_SECONDS:
        y[index] = OUTCOMES.index(shot.outcome)
    return y


def features(state,valid,current):
    """Same causal P4 memory on both paths. No target, timestamp or camera ID features."""
    if not valid[current] or valid.sum()<2:
        return None
    others = valid.copy()
    others[current] = False
    return np.concatenate((state[current],state[others].mean(axis=0)))


class TimingHead(nn.Module):
    def __init__(self,horizon,other_cut):
        super().__init__()
        self.other_cut = other_cut
        self.net = nn.Sequential(nn.Linear(SIZE*2,32),nn.GELU(),nn.Linear(32,horizon*len(OUTCOMES)))

    def forward(self,x):
        logits = self.net(x).reshape(len(x),-1,len(OUTCOMES))
        if not self.other_cut:
            logits = torch.cat((logits[:,:,:3],torch.full_like(logits[:,:,3:],-1e6)),2)
        return logits


def forecast(prob):
    """Integrate conditional hazards. Hold probability is survival, not another cut."""
    survival = prob[:,:,0].cumprod(1)
    before = torch.cat((torch.ones_like(survival[:,:1]),survival[:,:-1]),1)
    mass = before.unsqueeze(-1)*prob[:,:,1:]
    within_two = torch.cat((survival[:,1:2],mass[:,:2].sum(1)),1)
    # Use bin midpoints for observed exits; survival after H contributes exactly H.
    seconds = ((before+survival)*.5).sum(1)
    return within_two,seconds


def batch(rows):
    if not rows:
        raise ValueError('No observed timing intervals')
    x,y,remaining = (torch.from_numpy(np.stack(part)) for part in zip(*rows))
    if (x.shape!=(len(rows),SIZE*2) or not torch.isfinite(x).all() or y.shape!=(len(rows),MAX_SECONDS)
            or (y[:,0]==IGNORE).any() or not torch.isfinite(remaining).all()
            or not all((y==i).any() for i in (0,1,2))):
        raise ValueError('Need observed hold, cut-in and return on both splits')
    return x,y,remaining


@torch.inference_mode()
def evaluate(prob,y,remaining):
    horizon = prob.size(1)
    p,seconds = forecast(prob)
    event = y.max(1).values
    known = (event>0) | (y[:,1]!=IGNORE)
    truth = y[:,:2].max(1).values[known]
    chosen = p[known].argmax(1)
    observed = (event>0) | (y[:,-1]==0)
    error = (seconds[observed]-remaining[observed].clamp_max(horizon)).abs()
    return dict(ticks=len(y),at_risk=(y!=IGNORE).sum(0).tolist(),
                duration_targets=int(observed.sum()),remaining_mae_s=float(error.mean()),
                evaluated_2s=int(known.sum()),hits_2s=int((chosen==truth).sum()),
                brier_2s=float((p[known]-nn.functional.one_hot(truth,len(OUTCOMES))).square().sum(1).mean()),
                by_outcome={k:dict(targets=int((truth==i).sum()),predicted=int((chosen==i).sum()),
                                   hits=int(((truth==i)&(chosen==i)).sum())) for i,k in enumerate(OUTCOMES)})


def fit(groups,output,qualification,evidence,language='auto',epochs=50,stop_file=None):
    integer(epochs,'timing epochs',1,500)
    if qualification not in QUALIFICATIONS or not evidence['training_media']:
        raise ValueError('Missing timing provenance')
    for h in evidence['training_media']:
        sha256(h)
    x,y,remaining = batch(groups['train'])
    vx,vy,vr = batch(groups['validation'])
    horizon = int((y!=IGNORE).any(0).sum())
    if horizon<2:
        raise ValueError('Need at least two seconds of observed timing support')
    y,vy = y[:,:horizon],vy[:,:horizon]
    if any(not (vy==k).any() for k in (1,2)) or ((vy==3).any() and not (y==3).any()):
        raise ValueError('Need matching cut-in and return support within learned horizon')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty timing output')
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = TimingHead(horizon,bool((y==3).any()))
        optimizer = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
        for _ in range(epochs):
            for ids in torch.randperm(len(x)).split(128):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Timing training stopped')
                logits = model(x[ids]).transpose(1,2)
                loss = nn.functional.cross_entropy(logits,y[ids],ignore_index=IGNORE)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
    model.eval()
    info = dict(qualification=qualification,epochs=epochs,seed=42,spec=spec(language),horizon_s=horizon,
                other_cut=model.other_cut,
                training_media=evidence['training_media'],provenance_id=fingerprint(evidence),**LIMITS)
    # A constant transition distribution trained without features is the control.
    counts = torch.stack([(y==i).sum(0) for i in range(len(OUTCOMES))],1)
    prior = (counts/counts.sum(1,keepdim=True)).expand(len(vx),-1,-1)
    with torch.inference_mode():
        report = dict(format='camix_timing_training_v2',**info,provenance=evidence,
                      train=evaluate(model(x).softmax(-1),y,remaining),
                      validation=evaluate(model(vx).softmax(-1),vy,vr),
                      constant=evaluate(prior,vy,vr))
    path = output/'timing.pt'
    save_torch(path,dict(format=FORMAT,**info,state=model.state_dict()))
    report['checkpoint_sha256'] = digest_file(path)
    atomic_json(output/'timing-training.json',report)
    return report


def train_reviewed(root,corpus,output,epochs=50,language='auto',allow_synthetic=False,stop_file=None):
    from .action_probe_v2 import ActionProbe
    from .action_tracks_v2 import ActionTracks
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus, corpus_identity
    from .features_v2 import iter_features
    from .narrative_speech_v2 import SpeechClock, SpeechProbe
    from .shared_asd_v2 import WIDTH
    from .v2 import artifact_path
    integer(epochs,'timing epochs',1,500)
    doc = load_json(artifact_path(root,str(corpus)))
    groups = {'train':[],'validation':[]}
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in groups:
            raise ValueError('Omit sealed test events from timing training')
    events = load_corpus(root,doc,allow_synthetic)
    if any('shared_mix' not in e.header['identity'] or e.header['decision_hz']<1. for e in events):
        raise ValueError('Timing requires shared waveform events at 1 Hz or more')
    timelines = [timeline(e.manifest['shot_preferences']) for e in events]
    support = {}
    for split in groups:
        outcomes = [s.outcome for e,shots in zip(events,timelines) if e.manifest['split']==split for s in shots]
        support[split] = {k:outcomes.count(k) for k in OUTCOMES[1:]}
        if not {'cut_in','return'}<=set(outcomes):
            raise ValueError('Need contiguous reviewed subject / insert / same subject on '+split)
    schema = spec(language)
    torch.set_num_threads(2)
    speech,body = SpeechProbe(root,language),ActionProbe(root)
    media = set()
    for e,shots in zip(events,timelines):
        m = e.manifest
        cams,delay = m['cameras'],m['clock']['delay_s']
        ids = [c['id'] for c in cams]
        group = groups[m['split']]
        track,clock,memory = ActionTracks(ids),SpeechClock(speech,cams),StoryMemory()
        if m['split']=='train':
            media.update(c[k] for c in cams for k in ('audio_sha256','video_sha256') if c[k])
        pos = 0
        for _,a in iter_features(root,e.cache_id):
            for i,block in enumerate(body.observe(cams,a,delay,stop_file)):
                t = float(a['times'][i])
                x,valid,_ = track.step(t,block)
                cue,_ = clock.step(t+delay,m['duration_s'],a['audio_end_s'][i,0],a['audio_mask'][i,0],stop_file)
                state = memory.step(t,x,a['visual'][i,:,-WIDTH:],cue,valid)
                while pos<len(shots) and t>=shots[pos].end:
                    pos += 1
                if pos==len(shots) or t<shots[pos].start:
                    continue
                shot = shots[pos]
                vector = features(state,valid,ids.index(shot.camera))
                target = labels(shot,t)
                if vector is not None and target[0]!=IGNORE:
                    group.append((vector,target,shot.end-t))
                    if len(group)>50000:
                        raise ValueError('Limit timing runs to 50000 supervised ticks per split')
        bind_media(root,m,verify=True)
    if schema!=spec(language):
        raise ValueError('Timing extraction changed during training')
    qualification = 'synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_timing_research'
    evidence = dict(training_media=sorted(media),corpus=corpus_identity(events),transitions=support,
                    supervision='contiguous singleton absolute preferences; not actual TAKE times')
    return fit(groups,output,qualification,evidence,language,epochs,stop_file)


class TimingAudit:
    """Read-only forecast on the actual PGM before the current decision."""
    def __init__(self,path,manifest,language):
        self.path = Path(path)
        if not self.path.is_file() or self.path.stat().st_size>4*1024**2:
            raise ValueError('Missing or excessive timing weights')
        self.sha = digest_file(self.path)
        p = torch.load(self.path,map_location='cpu',weights_only=True)
        if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('qualification') not in QUALIFICATIONS
                or any(p.get(k) is not v for k,v in LIMITS.items()) or p.get('spec')!=spec(language)
                or type(p.get('other_cut')) is not bool
                or not isinstance(p.get('training_media'),list) or not p['training_media']):
            raise ValueError('Incompatible offline timing model or speech language')
        sha256(p['provenance_id'])
        for h in p['training_media']:
            sha256(h)
        if p['qualification']=='synthetic_smoke_only' and manifest['source']!='synthetic':
            raise ValueError('Synthetic timing head cannot score real replay')
        media = {c[k] for c in manifest['cameras'] for k in ('video_sha256','audio_sha256') if c[k]}
        if manifest['split']!='train' and media.intersection(p['training_media']):
            raise ValueError('Timing training source in validation or test')
        horizon = integer(p['horizon_s'],'timing horizon',2,MAX_SECONDS)
        self.model = TimingHead(horizon,p['other_cut'])
        self.model.load_state_dict(p['state'],strict=True)
        if not all(torch.isfinite(t).all() for t in self.model.parameters()):
            raise ValueError('Non-finite timing weights')
        self.model.eval()
        self.ticks = 0
        self.info = dict(checkpoint_sha256=self.sha,horizon_s=horizon,qualification=p['qualification'],
                         other_cut=p['other_cut'],
                         provenance_id=p['provenance_id'],**LIMITS)

    @torch.inference_mode()
    def predict(self,state,valid,current):
        vector = features(state,valid,current)
        if vector is None:
            return None
        logits = self.model(torch.from_numpy(vector[None]))
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite timing forecast')
        probs,seconds = forecast(logits.softmax(-1))
        self.ticks += 1
        return dict(remaining_s=round(float(seconds[0]),4),
                    within_2s={k:round(float(v),6) for k,v in zip(OUTCOMES,probs[0])})

    def report(self):
        if digest_file(self.path)!=self.sha:
            raise ValueError('Timing checkpoint changed')
        return dict(self.info,scored_ticks=self.ticks)
