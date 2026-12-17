"""V2 camera-equivariant auxiliary head. Labels are only used on the loss side."""
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .action_tracks_v2 import FIELDS,feature_spec
from .contracts_v2 import fingerprint,integer
from .runtime import atomic_json
from .storage import digest_file
from .training_state import save_torch

FORMAT='camix_v2_activity_head_v1'
QUALIFICATIONS=('reviewed_research','synthetic_smoke_only','ami_visual_weak_only')


class ActivityHistory:
    """A local time-based EMA, independent of how the feature reader chunks an event."""
    def __init__(self):
        self.last=self.memory=self.mask=None

    def step(self,t,x,valid):
        if (x.shape!=(len(valid),len(FIELDS)) or not np.isfinite(x).all() or (x<0).any()
                or (x>1).any() or valid.dtype!=np.bool_ or not math.isfinite(t)):
            raise ValueError('Invalid body/activity features')
        if self.last is not None and (t<=self.last or self.memory.shape!=x.shape):
            raise ValueError('Activity input changed or reversed')
        active=valid[:,None]
        features=x*active
        if self.last is None or t-self.last>1.01:
            self.memory=features.copy()
        else:
            keep=np.exp(-(t-self.last)/.8)*(self.mask & active)
            self.memory=(keep*self.memory+(1.-keep)*features).astype(np.float32)
        self.mask,self.last=active,t
        return np.concatenate([features,self.memory],axis=1)


class ActivityHead(nn.Module):
    """Per-view scores from current/temporal evidence plus symmetric cross-view context."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4*len(FIELDS),16),nn.GELU(),nn.Linear(16,1))

    def forward(self,x,valid):
        m=valid.unsqueeze(-1)
        x=x*m
        others=(x.sum(-2,keepdim=True)-x)/(m.sum(-2,keepdim=True)-m.float()).clamp_min(1.)
        return self.net(torch.cat([x,others],-1)).squeeze(-1).masked_fill(~valid,-100.)


def targets(ids,active_events,valid):
    """No row = unknown. An explicit positive-weight empty set = no visible activity."""
    peak=max((row['importance'] for row in active_events),default=0.)
    y=np.zeros(len(ids),np.float32)
    if not peak:
        return y,0.
    for e in active_events:
        for k,c in enumerate(ids):
            if c in e['visible_cameras']:
                y[k]=max(y[k],e['importance']/peak)
    if y.any() and not y[valid].any():
        return y,0.
    return y,peak


def sequences(ids,stream,events):
    from .prepare_v2 import IntervalCursor
    memory=ActivityHistory()
    cursor=IntervalCursor(events)
    for t,(x,valid,_) in stream:
        state=memory.step(t,x,valid)
        y,w=targets(ids,cursor.at(t),valid)
        if w and valid.any():
            yield state,valid,y,w


def batch(rows):
    if not rows:
        raise ValueError('No supervised activity samples')
    n=max(len(row[1]) for row in rows)
    x=np.zeros((len(rows),n,2*len(FIELDS)),np.float32)
    valid=np.zeros((len(rows),n),bool)
    y=np.zeros((len(rows),n),np.float32)
    weights=np.zeros(len(rows),np.float32)
    for i,(features,mask,target,importance) in enumerate(rows):
        k=len(mask)
        x[i,:k],valid[i,:k],y[i,:k],weights[i]=features,mask,target,importance
    return tuple(torch.from_numpy(v) for v in (x,valid,y,weights))


def objective(scores,valid,y,weights,positive_weight):
    # A ranking objective alone cannot learn to reject an entirely inactive event.
    bce=F.binary_cross_entropy_with_logits(scores,y,pos_weight=positive_weight,reduction='none')
    binary=(bce*valid).sum(1)/valid.sum(1).clamp_min(1)
    mass=(y*valid)
    prob=mass/mass.sum(1,keepdim=True).clamp_min(1e-6)
    rank=-(prob*F.log_softmax(scores.masked_fill(~valid,-100.),1)).sum(1)
    return ((binary+.3*rank)*weights).sum()/weights.sum().clamp_min(1e-6)


def metrics(scores,valid,y):
    predicted=(scores>=.5)&valid
    positive=(y>0)&valid
    active=positive.any(1)
    top=positive.gather(1,scores.masked_fill(~valid,-1.).argmax(1,keepdim=True)).squeeze(1)
    tp=int((predicted & positive).sum())
    return dict(ticks=len(valid),positive_ticks=int(active.sum()),negative_ticks=int((~active).sum()),
                top1_hits=int(top.sum()),tp=tp,fp=int((predicted & ~positive).sum()),
                fn=int((~predicted & positive).sum()),false_alarm_ticks=int((~active & predicted.any(1)).sum()))


def model_spec():
    return dict(implementation=digest_file(Path(__file__)),observations=feature_spec())


def load_head(path):
    path=Path(path)
    if not path.is_file() or path.stat().st_size>4*1024**2:
        raise ValueError('Invalid activity checkpoint size')
    p=torch.load(path,map_location='cpu',weights_only=True)
    if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('spec')!=model_spec()
            or p.get('qualification') not in QUALIFICATIONS or p.get('execute_allowed') is not False
            or p.get('production_approved') is not False or not isinstance(p.get('training_media'),list)):
        raise ValueError('Not a matching V2 offline activity checkpoint')
    model=ActivityHead()
    model.load_state_dict(p['state'],strict=True)
    if not all(torch.isfinite(v).all() for v in model.parameters()):
        raise ValueError('Non-finite activity model')
    return model.eval(),p


def fit(train,validation,output,qualification,provenance,epochs=80,stop_file=None):
    """Fixed training schedule. No picking thresholds, weights or epochs on validation."""
    integer(epochs,'activity epochs',1,1000)
    if qualification not in QUALIFICATIONS:
        raise ValueError('Unknown activity supervision')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty activity model directory')
    x,valid,y,w=batch(train)
    vx,vm,vy,_=batch(validation)
    pos=(y*valid).sum()
    neg=((1.-y)*valid).sum()
    if not pos or not neg or not (vy*vm).any():
        raise ValueError('Activity training requires positive and negative views and independent validation positives')
    weight=(neg/pos).sqrt().clamp(1.,6.)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model=ActivityHead()
        optim=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.02)
        for epoch in range(epochs):
            if stop_file and Path(stop_file).exists():
                raise InterruptedError('Stopped activity training')
            order=torch.randperm(len(x))
            for slots in order.split(256):
                scores=model(x[slots],valid[slots])
                loss=objective(scores,valid[slots],y[slots],w[slots],weight)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optim.step()
    with torch.no_grad():
        model.eval()
        training=metrics(model(x,valid).sigmoid(),valid,y)
        evaluation=metrics(model(vx,vm).sigmoid(),vm,vy)
    info=dict(qualification=qualification,spec=model_spec(),epochs=epochs,seed=42,
              provenance_id=fingerprint(provenance),training_media=sorted(set(provenance['training_media'])),
              production_approved=False,execute_allowed=False)
    path=output/'activity.pt'
    save_torch(path,dict(format=FORMAT,**info,state=model.state_dict()))
    report=dict(format='camix_activity_training_v2',**info,checkpoint_sha256=digest_file(path),
                train=training,validation=evaluation,provenance=provenance,
                warning='Activity visibility, not identity, calibrated probabilities or expert camera preference')
    atomic_json(output/'activity-training.json',report)
    return report


def train_reviewed(root,corpus,output,epochs=80,allow_synthetic=False,stop_file=None):
    from .action_probe_v2 import ActionProbe
    from .action_tracks_v2 import ActionTracks
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus,corpus_identity
    from .features_v2 import iter_features
    from .contracts_v2 import load_json
    from .v2 import artifact_path
    # This stage does not need even the feature cache of the sealed test split.
    doc=load_json(artifact_path(root,str(corpus)))
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in ('train','validation'):
            raise ValueError('Use an activity-only train/validation corpus; omit sealed test sources')
    events=load_corpus(root,doc,allow_synthetic)
    if {e.manifest['split'] for e in events}!={'train','validation'}:
        raise ValueError('Need independent activity train and validation events')
    if len(set(e.manifest['original_event_id'] for e in events))!=len(events):
        raise ValueError('Use one reviewed visibility annotation per original event')
    if any(e.header['decision_hz']<1. or 'shared_mix' not in e.header['identity'] for e in events):
        raise ValueError('Use shared-mix interview events at 1 Hz or more')
    torch.set_num_threads(4)
    detector=ActionProbe(root)
    groups={'train':[],'validation':[]}
    media=set()
    for e in events:
        m=e.manifest
        ids=[cam['id'] for cam in m['cameras']]
        tracks=ActionTracks(ids)
        group=groups[m['split']]
        if m['split']=='train':
            media.update(c['video_sha256'] for c in m['cameras'])
        def stream():
            for _,a in iter_features(root,e.cache_id):
                blocks=detector.observe(m['cameras'],a,m['clock']['delay_s'],stop_file)
                for t,b in zip(a['times'],blocks,strict=True):
                    yield float(t),tracks.step(float(t),b)
        for row in sequences(ids,stream(),m['events']):
            group.append(row)
            if len(group)>100000:
                raise ValueError('Limit activity research runs to 100000 supervised ticks per split')
        bind_media(root,m,verify=True)
    qualification='synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_research'
    return fit(groups['train'],groups['validation'],output,qualification,
               dict(corpus=corpus_identity(events),training_media=sorted(media)),epochs,stop_file)
