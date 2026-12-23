"""P4.5: isolate current subject ranking from composition and future/cut supervision."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .action_tracks_v2 import FIELDS
from .narrative_model_v2 import ROLES, SIZE, STEP, VIEW
from .storage import digest_file

SUBJECT = ROLES.index('subject')
MIX = .80


def spec():
    return dict(code=digest_file(Path(__file__)),mode='conditional_subject_v1',mix=MIX)


def observations(x,valid):
    """Only transient AV evidence and short history. No detector strength, slot, body or framing."""
    story = x[...,:SIZE].reshape(*x.shape[:-1],3,STEP)
    voice = story[...,len(FIELDS):VIEW]
    active = valid & (voice[...,0,-1]>.5)
    recent = voice[...,0,:4]
    # Missing tracks contribute zero to the underlying EMA. Normalize by
    # observed history, or a newly recovered quiet track can look louder.
    smooth = voice[...,1,:4]/voice[...,1,-1:].clamp_min(1e-5)
    values = torch.cat((recent,smooth,recent-smooth),-1)
    values = values.masked_fill(~active[...,None],0.)
    center = values.sum(1)/active.sum(1,keepdim=True).clamp_min(1)
    deltas = (values-center[:,None]).masked_fill(~active[...,None],0.)
    return deltas,active


class SubjectExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(12,12),nn.Tanh(),nn.Linear(12,1,bias=False))

    def forward(self,delta,active):
        return self.rank(delta).squeeze(-1).masked_fill(~active,-1e6)


class BalancedFusion(nn.Module):
    """Keep intent mass, non-subject scores and auxiliary heads unchanged."""
    def __init__(self,base,expert=None):
        super().__init__()
        self.base = base
        self.expert = expert if expert is not None else SubjectExpert()

    def forward(self,x,valid,roles,held):
        now,future,cut = self.base(x,valid,roles,held)
        delta,active = observations(x,valid)
        # A missing track cannot earn expert mass. Keep the original branch
        # as a residual, and fall back to it fully without competing tracks.
        subject = now[...,SUBJECT]
        intent = now.logsumexp(1).softmax(1)
        eligible = ((intent[:,SUBJECT]>.5)&(active.sum(1)>=2)&
                    (delta[...,:2].abs().amax((1,2))>1e-6))
        scores = self.expert(delta,active)
        mass = subject.logsumexp(1,keepdim=True)
        expert = scores.log_softmax(1)+mass
        mixed = torch.logaddexp(subject+np.log1p(-MIX),expert+np.log(MIX))
        adjusted = now.clone()
        adjusted[...,SUBJECT] = torch.where(eligible[:,None]&valid,mixed,subject)
        return adjusted,future,cut


def subject_runs(rows):
    """Contiguous single-target runs. Never infer a change through a gap, edit or clip boundary."""
    previous = None
    for i,row in enumerate(rows):
        if not row.clip or not np.isfinite([row.t,row.period]).all() or row.period<=0:
            raise ValueError('Missing subject timeline')
        labels = row.accepted[:,SUBJECT]
        if labels.sum()!=1:
            previous = None
            continue
        slot = int(labels.argmax())
        adjacent = (previous is not None and previous[0]==row.clip and
                    abs(row.t-previous[1]-row.period)<1e-5 and previous[3]==row.period)
        if not adjacent or previous[2]!=slot:
            yield i,slot,bool(adjacent)
        previous = row.clip,row.t,slot,row.period


def sample_weights(rows,accepted,active):
    """Balance observed training targets within each event; equalize long and short utterances softly."""
    singles = accepted.sum(1)==1
    usable = (singles & (active.sum(1)>=2) & (active&accepted).any(1)).tolist()
    starts = {i:change for i,_,change in subject_runs(rows)}
    slots = accepted.long().argmax(1).tolist()
    groups,runs = Counter(),Counter()
    keys = {}
    for i,row in enumerate(rows):
        if i in starts:
            start = i
        if usable[i] and row.accepted[:,SUBJECT].sum()==1:
            group = row.clip,slots[i]
            keys[i] = group,start
            groups[group] += 1
            runs[start] += 1
    weights = torch.zeros(len(rows))
    for i,(group,start) in keys.items():
        # Geometric mean of inverse-frequency corrections, not inverse-square weighting.
        w = (groups[group]*runs[start])**(-.25)
        if starts[start] and rows[i].t-rows[start].t<1.:
            w *= 2.
        weights[i] = w
    if not keys or len({k[1] for k in groups})<2:
        raise ValueError('Subject balancing needs tracked training examples for at least two subject slots')
    weights /= weights[weights>0].mean()
    return weights.clamp_max(4.),dict(usable=len(keys),runs=len(runs),clip_slot_groups=len(groups),
                                      adjacent_changes=sum(starts[k] for k in runs))


def fit_expert(rows,data,epochs,stop_file,*,uniform=False):
    x,valid,y,_,_,_ = data
    delta,active = observations(x,valid)
    accepted = y[...,SUBJECT]
    weights,info = sample_weights(rows,accepted,active)
    use = weights.nonzero().flatten()
    if uniform:
        weights = torch.ones_like(weights)
    target = accepted.long().argmax(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        expert = SubjectExpert()
        optimizer = torch.optim.AdamW(expert.parameters(),lr=.01,weight_decay=.03)
        for _ in range(epochs):
            for ids in use[torch.randperm(len(use))].split(64):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Subject balancing stopped')
                scores = expert(delta[ids],active[ids])
                loss = nn.functional.cross_entropy(scores,target[ids],reduction='none')
                optimizer.zero_grad(set_to_none=True)
                (loss*weights[ids]).mean().backward()
                nn.utils.clip_grad_norm_(expert.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
    return expert.eval(),info


def compare(rows,before,after):
    """Validation only. Unique target macro recall; first-hit latency charges misses the entire run."""
    metrics = {}
    for name,hits in (('base',before.tolist()),('balanced',after.tolist())):
        counts = Counter()
        correct = Counter()
        starts = list(subject_runs(rows))
        handoffs = covered = 0
        delay = 0.
        for i,slot,change in starts:
            if not change:
                continue
            handoffs += 1
            j = i
            while j<len(rows):
                row = rows[j]
                if (row.clip!=rows[i].clip or abs(row.t-rows[i].t-(j-i)*rows[i].period)>1e-5 or
                        row.accepted[:,SUBJECT].sum()!=1 or not row.accepted[slot,SUBJECT]):
                    break
                if hits[j]:
                    covered += 1
                    break
                delay += row.period
                j += 1
        for row,hit in zip(rows,hits,strict=True):
            target = row.accepted[:,SUBJECT]
            if target.sum()==1:
                key = (row.clip,int(target.argmax()))
                counts[key] += 1
                correct[key] += int(hit)
        metrics[name] = dict(clip_slot_macro=float(np.mean([correct[k]/v for k,v in counts.items()])) if counts else None,
                             groups=len(counts),handoffs=handoffs,covered=covered,delay_or_miss_s=round(delay,5))
    return dict(**metrics,gains=int((after&~before).sum()),losses=int((before&~after).sum()))
