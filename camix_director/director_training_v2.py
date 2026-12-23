"""Integrated offline director: match scene availability and emphasize scarce subject onsets."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .contracts_v2 import fingerprint
from .decision_v2 import MediaHealth
from .scene_guard_v2 import ScenePlan, _History, validate_scene
from .shared_asd_v2 import WIDTH as ASD
from .storage import digest_file
from .subject_balance_v2 import SUBJECT, subject_runs


def spec():
    return dict(mode='scene_aligned_interview',code=digest_file(Path(__file__)),
                scene=fingerprint(ScenePlan().specification()),
                health=digest_file(Path(__file__).with_name('decision_v2.py')))


class Availability:
    """Same occupied/recovery history as replay. No program camera or reference events."""
    def __init__(self,ids,delay=0.):
        self.ids,self.delay = tuple(ids),delay
        self.history = [_History() for _ in ids]
        self.health = MediaHealth()

    def step(self,scene,arrays,i,valid,voice):
        t = float(arrays['times'][i])
        packet = dict(camera_ids=self.ids,event_time_s=t,clock=dict(delay_s=self.delay))
        for key in ('video_mask','video_end_s','video_available_s'):
            packet[key] = arrays[key][i].tolist()
        validate_scene(packet,scene)
        video = np.array(packet['video_mask'],bool)
        audio = np.ones_like(video)
        if 'visual' in arrays:
            # The health filter zeroes failed inputs in place. Never touch the cache.
            a = {k:arrays[k][i:i+1].copy() for k in
                 ('video_mask','video_end_s','audio_mask','audio_end_s','visual','audio_rms')}
            self.health.filter(a,self.ids,t+self.delay,a['visual'].shape[-1]-ASD)
            video = a['video_mask'][0].astype(bool)
            audio = a['audio_mask'][0].astype(bool)&video
        fresh = np.zeros_like(video)
        for j,c in enumerate(self.ids):
            h = self.history[j]
            item = scene['cameras'][c]
            prior = h.last
            state = h.update(item,video[j],bool(voice[j,-1]),t+self.delay)
            fresh[j] = state=='occupied' and (prior is None or item['frame_s']>prior)
        return valid & fresh,np.where(audio[:,None],voice,0.),bool(audio.any())


def segments(rows):
    """Split single-target runs at a gap, edit or ambiguous label."""
    starts = {i:(slot,changed) for i,slot,changed in subject_runs(rows)}
    for i,(slot,changed) in starts.items():
        first = rows[i]
        j = i+1
        while j<len(rows) and j not in starts:
            r = rows[j]
            if (r.clip!=first.clip or r.event!=first.event or r.period!=first.period or
                    abs(r.t-first.t-(j-i)*r.period)>1e-5 or r.accepted[:,SUBJECT].sum()!=1
                    or not r.accepted[slot,SUBJECT]):
                break
            j += 1
        yield i,j,slot,changed


def priority(rows):
    """Loss only. Never feed label duration into view ranking."""
    runs = list(segments(rows))
    counts = Counter()
    for i,j,slot,_ in runs:
        counts[rows[i].event,rows[i].clip,slot] += j-i
    w = torch.ones(len(rows))
    short = 0
    for i,j,slot,changed in runs:
        first = rows[i]
        brief = (j-i)*first.period<=2.+1e-6
        short += brief
        scale = counts[first.event,first.clip,slot]**(-.25)
        for k in range(i,j):
            onset = rows[k].t-first.t<1.-1e-6
            w[k] = scale*(1.5 if brief else 1.)*(1.5 if onset and (brief or changed) else 1.)
    subject = torch.tensor([bool(r.accepted[:,SUBJECT].sum()==1) for r in rows])
    if subject.any():
        w[subject] = (w[subject]/w[subject].mean()).clamp(.5,3.)
    return w,dict(subject_segments=len(runs),short_segments=int(short),target_groups=len(counts),
                  adjacent_changes=sum(int(s[3]) for s in runs))


def auxiliary_loss(model,x,valid,roles,held,y,weight):
    """Stress one missing input in training only. Do not invent a replacement label."""
    dropout = torch.rand(valid.shape).masked_fill(~valid,-1.).argmax(1)
    mask = valid.clone()
    mask.scatter_(1,dropout[:,None],False)
    target = y.any(2)&mask
    use = (mask.sum(1)>=2)&target.any(1)
    if not use.any():
        return x.new_zeros(())
    reduced = x[use].masked_fill(~mask[use,:,None],0.)
    scores = model(reduced,mask[use],roles,held[use])[0].logsumexp(2)
    nll = scores.logsumexp(1)-scores.masked_fill(~target[use],-torch.inf).logsumexp(1)
    return (weight[use]*nll).mean()


def segment_scores(rows,hits):
    """Per contiguous labelled run, not the four repeated simulated program starts."""
    groups = {'short':Counter(),'long':Counter()}
    for i,j,_,_ in segments(rows):
        period = rows[i].period
        matches = hits[i:j].tolist()
        c = groups['short' if period*len(matches)<=2.+1e-6 else 'long']
        c.update(segments=1,covered=int(any(matches)),first_tick=int(matches[0]),
                 wait_or_miss_s=period*(matches.index(True) if any(matches) else len(matches)))
    return {k:dict(v) for k,v in groups.items()}


def preflight(events):
    """Fail before inference; visibility events cannot be inferred from speaker or edit labels."""
    manifests = [e.manifest for e in events]
    if len({m['original_event_id'] for m in manifests if m['split']=='train'})<2:
        raise ValueError('Director requires at least two independent training events')
    if len({m['original_event_id'] for m in manifests})!=len(manifests):
        raise ValueError('Use one reviewed visibility track per original event for director training')
    for split in ('train','validation'):
        part = [m for m in manifests if m['split']==split]
        if not any(e['visible_cameras'] and e['importance']>0 for m in part for e in m['events']):
            raise ValueError('Director needs reviewed positive activity visibility on '+split)
        roles = {r['intent'] for m in part for r in m['shot_preferences'] if r['context_program'] is None}
        if not {'subject','action'}<=roles:
            raise ValueError('Director needs absolute subject and action preferences on '+split)


def train_heads(output,groups,activity,evidence,synthetic,language,epochs,stop_file):
    """One extraction pass, three compatible checkpoints. Publish the joint checkpoint last."""
    from .activity_model_v2 import fit as fit_activity
    from .narrative_model_v2 import SIZE,fit as fit_narrative
    story = {s:[(r.vector[:,:SIZE],r.valid,r.accepted) for r in items] for s,items in groups.items()}
    a = fit_activity(activity['train'],activity['validation'],output/'activity',
                     'synthetic_smoke_only' if synthetic else 'reviewed_research',evidence,epochs,stop_file)
    n = fit_narrative(story,output/'story','synthetic_smoke_only' if synthetic else 'reviewed_narrative_research',
                      evidence,language,epochs,stop_file)
    return dict(activity=a['checkpoint_sha256'],narrative=n['checkpoint_sha256'])


class EvidenceHistory:
    """Retain observations, never labels, over a bounded causal window. Gaps restart it."""
    def __init__(self):
        self.previous = []
        self.mask = None

    def step(self,t,vector,valid):
        if (not np.array_equal(valid,self.mask) or
                (self.previous and not 0<t-self.previous[-1][0]<=1.01)):
            self.previous.clear()
        self.mask = valid.copy()
        self.previous.append((t,vector))
        while len(self.previous)>1 and t-self.previous[1][0]>=2.:
            self.previous.pop(0)
        # 30 Hz maximum in the V2 feature contract.
        if len(self.previous)>62:
            raise ValueError('Unexpected director evidence cadence')
        return tuple((t-s,a) for s,a in reversed(self.previous[:-1]))


@torch.inference_mode()
def history_logits(model,rows,roles,bands):
    """Score each earlier unlabelled frame once, only with the model for its held-out event."""
    from .fusion_model_v2 import inputs
    frames = {}
    for r in rows:
        for _,a in r.past:
            frames[id(a)] = a,r.valid
    grouped = {}
    for k,(a,v) in frames.items():
        grouped.setdefault(len(v),[]).append(k)
    logits = {}
    for keys in grouped.values():
        for i in range(0,len(keys),256):
            ids = keys[i:i+256]
            x = torch.from_numpy(np.stack([frames[k][0] for k in ids]))
            valid = torch.from_numpy(np.stack([frames[k][1] for k in ids]))
            z = model(inputs(x,bands,'full'),valid,roles,torch.zeros(len(ids)))[0].logsumexp(2).double()
            if not torch.isfinite(z).all():
                raise ValueError('Invalid prior view scores')
            logits.update(zip(ids,z,strict=True))
    return [[(age,logits[id(x)]) for age,x in r.past] for r in rows]
