"""Train a two-second look-ahead intent probe and a matched short-memory control."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .contracts_v2 import fingerprint, integer, load_json, sha256
from .episode_v2 import AGES, BIN, EVENTS, WIDTH, EpisodeMemory
from .narrative_model_v2 import ROLES, SIZE, StoryMemory, objective, spec as story_spec, target
from .runtime import atomic_json
from .storage import digest_file
from .training_state import save_torch

HORIZON = 2.
FORMAT = 'camix_episode_head_v2'
QUALIFICATIONS = ('reviewed_episode_research','synthetic_smoke_only','ami_weak_episode_only')
LIMITS = dict(offline_only=True,professional_evidence=False,production_approved=False,execute_allowed=False)


def spec(language):
    return dict(code=digest_file(Path(__file__)),memory=digest_file(Path(__file__).with_name('episode_v2.py')),
                story=story_spec(language),horizon_s=HORIZON,ages_s=list(AGES),events=list(EVENTS),width=WIDTH)


class EpisodeHead(nn.Module):
    """Shared view encoder, ordered history bands, symmetric cross-view context."""
    def __init__(self):
        super().__init__()
        self.short = nn.Sequential(nn.Linear(SIZE,32),nn.GELU())
        self.history = nn.Sequential(nn.Linear(WIDTH-SIZE,24,bias=False),nn.GELU())
        self.joint = nn.Sequential(nn.Linear(112,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,len(ROLES)))

    def forward(self,x,valid,roles):
        v = torch.cat((self.short(x[...,:SIZE]),self.history(x[...,SIZE:])),dim=-1)
        v = v*valid.unsqueeze(-1)
        context = v.sum(-2,keepdim=True)/valid.sum(-1,keepdim=True).unsqueeze(-1).clamp_min(1)
        scores = self.joint(torch.cat((v,context.expand_as(v)),-1))
        return scores.masked_fill(~(valid.unsqueeze(-1)&roles),-1e6)


def batch(rows):
    if not rows:
        raise ValueError('No usable two-second episode targets')
    n = max(len(v) for _,v,_ in rows)
    if n*len(rows)>250000:
        raise ValueError('Limit episode training to 250000 padded camera ticks per split')
    x = np.zeros((len(rows),n,WIDTH),np.float32)
    valid = np.zeros(x.shape[:2],bool)
    y = np.zeros((*x.shape[:2],len(ROLES)),bool)
    for i,(vector,mask,labels) in enumerate(rows):
        x[i,:len(mask)],valid[i,:len(mask)],y[i,:len(mask)] = vector,mask,labels
    y &= valid[:,:,None]
    if not np.isfinite(x).all() or not (y.any(1).sum(1)==1).all():
        raise ValueError('Invalid or ambiguous episode examples')
    return tuple(torch.from_numpy(v) for v in (x,valid,y))


def masked(x,bands,mode):
    x = x.clone()
    history = x[...,SIZE:].view(*x.shape[:-1],len(AGES),BIN)
    history[...,~bands,:] = 0
    if mode=='short_only':
        history.zero_()
    elif mode=='no_far':
        history[...,2:,:] = 0
    elif mode=='no_events':
        history[...,-len(EVENTS):] = 0
    elif mode!='full':
        raise ValueError('Unknown episode control')
    return x


@torch.inference_mode()
def evaluate(model,data,roles,bands,mode):
    x,valid,y = data
    scores = torch.cat([model(masked(a,bands,mode),m,roles) for a,m in zip(x.split(256),valid.split(256))])
    best = scores.flatten(1).argmax(1)
    hits = y.flatten(1).gather(1,best[:,None]).squeeze(1)
    intent = best%len(ROLES)
    truth = y.any(1)
    result = dict(ticks=len(y),joint_hits=int(hits.sum()),loss=float(objective(scores,y)),
                  intent_hits=int(truth.gather(1,intent[:,None]).sum()),
                  by_intent={k:dict(ticks=int(truth[:,i].sum()),joint_hits=int((hits&truth[:,i]).sum()))
                             for i,k in enumerate(ROLES)})
    return result,hits


def fit(groups,output,qualification,evidence,language='en',epochs=50,stop_file=None):
    integer(epochs,'episode epochs',1,500)
    if qualification not in QUALIFICATIONS or not evidence['training_media']:
        raise ValueError('Missing episode provenance')
    for h in evidence['training_media']:
        sha256(h)
    torch.set_num_threads(2)
    train,val = (batch(groups[s]) for s in ('train','validation'))
    x,valid,y = train
    roles,required = y.any((0,1)),val[2].any((0,1))
    if not roles[:2].all() or not required[:2].all() or (required&~roles).any():
        raise ValueError('Need subject and action on both splits and support for every validation intent')
    def coverage(a):
        history = a[...,SIZE:].reshape(*a.shape[:-1],len(AGES),BIN)
        return (history[...,0]>0).any(1)
    bands = coverage(x).any(0)
    if not bands[0]:
        raise ValueError('Missing episode history')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty episode output')

    def optimize(mode):
        # Identical initialization, batches, parameter count and schedule.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = EpisodeHead()
            optim = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
            for _ in range(epochs):
                for ids in torch.randperm(len(x)).split(128):
                    if stop_file and Path(stop_file).exists():
                        raise InterruptedError('Episode training stopped')
                    scores = model(masked(x[ids],bands,mode),valid[ids],roles)
                    loss = objective(scores,y[ids])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                    optim.step()
        return model.eval()

    model = optimize('full')
    control = optimize('short_only')
    validation,hits = {},{}
    for mode in ('full','short_only','no_far','no_events'):
        validation[mode],hits[mode] = evaluate(control if mode=='short_only' else model,val,roles,bands,mode)
    far = (coverage(val[0])[:,2:]&bands[2:]).any(1)
    def paired(mask):
        a,b = hits['full'][mask],hits['short_only'][mask]
        return dict(ticks=len(a),gains=int((a&~b).sum()),losses=int((b&~a).sum()))
    reasons = []
    if validation['full']['joint_hits']<=validation['short_only']['joint_hits']:
        reasons.append('no_joint_gain')
    if validation['full']['loss']>=validation['short_only']['loss']:
        reasons.append('no_loss_reduction')
    if not far.any():
        reasons.append('no_long_examples')
    elif paired(far)['gains']<=paired(far)['losses']:
        reasons.append('no_long_gain')
    if validation['full']['joint_hits']<=validation['no_far']['joint_hits']:
        reasons.append('no_far_context_gain')
    info = dict(spec=spec(language),epochs=epochs,seed=42,qualification=qualification,roles=roles.tolist(),
                bands=bands.tolist(),training_media=sorted(set(evidence['training_media'])),
                provenance_id=fingerprint(evidence),**LIMITS)
    report = dict(format='camix_episode_training_v2',**info,provenance=evidence,
                  train=evaluate(model,train,roles,bands,'full')[0],validation=validation,
                  paired=paired(torch.ones_like(far)),paired_over_18s=paired(far),
                  comparison=dict(improved=not reasons,blockers=reasons),
                  band_ticks={k:coverage(a[0]).sum(0).tolist() for k,a in [('train',train),('validation',val)]})
    path = output/'episode.pt'
    save_torch(path,dict(format=FORMAT,**info,state=model.state_dict()))
    report['checkpoint_sha256'] = digest_file(path)
    atomic_json(output/'episode-training.json',report)
    return report


def train_reviewed(root,corpus,output,epochs=50,language='auto',allow_synthetic=False,stop_file=None):
    from .action_probe_v2 import ActionProbe
    from .action_tracks_v2 import ActionTracks
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus,corpus_identity
    from .features_v2 import iter_features
    from .narrative_speech_v2 import SpeechClock,SpeechProbe
    from .prepare_v2 import IntervalCursor
    from .shared_asd_v2 import WIDTH as ASD
    from .v2 import artifact_path
    integer(epochs,'episode epochs',1,500)
    doc = load_json(artifact_path(root,str(corpus)))
    groups = {'train':[],'validation':[]}
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in groups:
            raise ValueError('Omit sealed test events from episode training')
    events = load_corpus(root,doc,allow_synthetic)
    if any('shared_mix' not in e.header['identity'] or e.header['decision_hz']<1. for e in events):
        raise ValueError('Episode training requires shared waveform events at 1 Hz or more')
    schema = spec(language)
    torch.set_num_threads(2)
    speech,body = SpeechProbe(root,language),ActionProbe(root)
    media = set()
    skipped = dict.fromkeys(groups,0)
    for e in events:
        m = e.manifest
        cams,delay,split = m['cameras'],m['clock']['delay_s'],m['split']
        ids = [c['id'] for c in cams]
        track,clock = ActionTracks(ids),SpeechClock(speech,cams)
        short,memory = StoryMemory(),EpisodeMemory()
        cursor = IntervalCursor(m['shot_preferences'])
        if split=='train':
            media.update(c[k] for c in cams for k in ('audio_sha256','video_sha256') if c[k])
        for _,a in iter_features(root,e.cache_id):
            for i,block in enumerate(body.observe(cams,a,delay,stop_file)):
                t = float(a['times'][i])
                x,valid,_ = track.step(t,block)
                cue,end = clock.step(t+delay,m['duration_s'],a['audio_end_s'][i,0],a['audio_mask'][i,0],stop_file)
                state = short.step(t,x,a['visual'][i,:,-ASD:],cue,valid)
                vector,_ = memory.step(t+delay,state,valid,cue,end)
                # The target is strictly after publication, even with buffered inputs.
                future = t+delay+HORIZON
                y = target(ids,cursor.at(future),future) if future<m['duration_s'] else None
                if y is None or not (y&valid[:,None]).any():
                    skipped[split] += 1
                    continue
                groups[split].append((vector,valid,y))
                if len(groups[split])>50000:
                    raise ValueError('Limit episode runs to 50000 supervised ticks per split')
        bind_media(root,m,verify=True)
    if spec(language)!=schema:
        raise ValueError('Episode extraction changed')
    qualification = 'synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_episode_research'
    return fit(groups,output,qualification,dict(training_media=sorted(media),corpus=corpus_identity(events),
                                               skipped_ticks=skipped),language,epochs,stop_file)


class EpisodeAudit:
    def __init__(self,path,language,manifest=None,*,weak_sources=None):
        self.path = Path(path)
        if not self.path.is_file() or self.path.stat().st_size>4*1024**2:
            raise ValueError('Missing or excessive episode weights')
        self.sha = digest_file(self.path)
        p = torch.load(self.path,map_location='cpu',weights_only=True)
        if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('qualification') not in QUALIFICATIONS
                or any(p.get(k) is not v for k,v in LIMITS.items()) or p.get('spec')!=spec(language)
                or not isinstance(p.get('training_media'),list) or not p['training_media']):
            raise ValueError('Incompatible offline episode model or language')
        for key,n in (('roles',len(ROLES)),('bands',len(AGES))):
            if not isinstance(p.get(key),list) or len(p[key])!=n or any(type(v)!=bool for v in p[key]):
                raise ValueError('Invalid episode mask')
        if not all(p['roles'][:2]) or not p['bands'][0]:
            raise ValueError('Missing episode support')
        sha256(p['provenance_id'])
        for h in p['training_media']:
            sha256(h)
        if manifest is not None:
            if p['qualification']=='synthetic_smoke_only' and manifest['source']!='synthetic':
                raise ValueError('Synthetic episode head cannot score real replay')
            media = {c[k] for c in manifest['cameras'] for k in ('video_sha256','audio_sha256') if c[k]}
            if manifest['split']!='train' and media.intersection(p['training_media']):
                raise ValueError('Episode training source in validation or test')
        elif weak_sources is not None:
            training = load_json(self.path.with_name('episode-training.json'))
            if (p['qualification']!='ami_weak_episode_only' or training['checkpoint_sha256']!=self.sha
                    or fingerprint(training['provenance'])!=p['provenance_id']
                    or training['provenance']['sources']!=weak_sources[0]
                    or set(p['training_media']).intersection(weak_sources[1])):
                raise ValueError('Unmatched episode diagnostic sources')
        else:
            raise ValueError('Missing episode replay provenance')
        self.model = EpisodeHead()
        self.model.load_state_dict(p['state'],strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.parameters()):
            raise ValueError('Non-finite episode weights')
        self.model.eval()
        self.roles,self.bands = torch.tensor(p['roles']),torch.tensor(p['bands'])
        self.ticks = 0
        self.info = dict(checkpoint_sha256=self.sha,horizon_s=HORIZON,qualification=p['qualification'],
                         bands=p['bands'],provenance_id=p['provenance_id'],**LIMITS)

    @torch.inference_mode()
    def predict(self,vector,valid,ids,approved):
        if not valid.any():
            return None
        x = masked(torch.from_numpy(vector),self.bands,'full')
        z = self.model(x,torch.from_numpy(valid),self.roles).flatten()
        if not torch.isfinite(z).all():
            raise ValueError('Non-finite episode forecast')
        prob = z.softmax(0)
        k = int(prob.argmax())
        camera = ids[k//len(ROLES)]
        if camera not in approved:
            return None
        self.ticks += 1
        return dict(future_view=camera,future_role=ROLES[k%len(ROLES)],future_score=round(float(prob[k]),5))

    def report(self):
        if digest_file(self.path)!=self.sha:
            raise ValueError('Episode checkpoint changed')
        return dict(self.info,scored_ticks=self.ticks)
