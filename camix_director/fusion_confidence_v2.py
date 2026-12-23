"""P4.6: event-held calibration of current camera scores, never of TAKE or cut timing."""
from collections import Counter
from pathlib import Path
import math

import numpy as np
import torch

from .contracts_v2 import fingerprint
from .storage import digest_file

TEMPERATURES = (1.,1.25,1.5,2.,2.5,3.,4.,6.,8.)
THRESHOLDS = (.80,.85,.90,.925,.95,.975,.99,.995)
MIN_PRECISION = .95
MIN_COVERAGE = .10
MIN_SAMPLES = 10
WINDOWS = (0.,.5,1.,1.5,2.)
FRAME_ONLY_CODE = 'a08e40f7d3ea2ade771532896f2e8274202050bc6d90271728e46ededfec649a'


def spec():
    return dict(code=digest_file(Path(__file__)),method='event_held_camera_temperature_v1',
                min_precision=MIN_PRECISION,min_coverage=MIN_COVERAGE,min_samples=MIN_SAMPLES)


def validate(config):
    if (not isinstance(config,dict) or config.get('spec') not in (spec(),dict(spec(),code=FRAME_ONLY_CODE))
            or type(config.get('temperature'))!=float or config['temperature'] not in TEMPERATURES
            or not isinstance(config.get('thresholds'),dict)
            or any(k not in {str(i) for i in range(2,17)} or type(v)!=float or v not in THRESHOLDS
                   for k,v in config['thresholds'].items())):
        raise ValueError('Invalid fusion confidence settings')
    if 'window_s' in config:
        w = config['window_s']
        if (config['spec']!=spec() or not isinstance(w,dict) or w.keys()!=config['thresholds'].keys()
                or any(type(v)!=float or v not in WINDOWS for v in w.values())):
            raise ValueError('Invalid temporal confidence window')


def folds(rows):
    """Partition original events, never individual windows, trajectories or camera slots."""
    by_clip = {}
    for row in rows:
        if not row.event or not row.clip or by_clip.setdefault(row.clip,row.event)!=row.event:
            raise ValueError('Missing or inconsistent calibration event identity')
    events = sorted(set(by_clip.values()),key=fingerprint)
    if len(events)<2:
        raise ValueError('Calibration requires at least two independent training events')
    count = min(4,len(events))
    for k in range(count):
        held = set(events[k::count])
        yield [r for r in rows if r.event not in held],[r for r in rows if r.event in held]


@torch.inference_mode()
def observe(model,data,rows,roles,bands,history=None):
    from .fusion_model_v2 import inputs,winners
    x,valid,y,_,held,_ = data
    logits = torch.cat([model(inputs(a,bands,'full'),v,roles,d)[0].logsumexp(-1)
                        for a,v,d in zip(x.split(256),valid.split(256),held.split(256),strict=True)])
    if not torch.isfinite(logits).all():
        raise ValueError('Non-finite calibration observation')
    _,unique = winners(logits)
    # Multi-acceptable labels are not single-camera ground truth, even if
    # only one alternative happens to be visible in this particular tick.
    use = unique & torch.tensor([bool(r.accepted.any(1).sum()==1) for r in rows],dtype=torch.bool)
    events = np.array([r.event for r in rows])
    result = {}
    for event in sorted(set(events)):
        keep = use & torch.from_numpy(events==event)
        result[event] = (logits[keep].double(),y[keep].any(2).long().argmax(1),valid[keep].sum(1))
        if history is not None:
            from .director_training_v2 import history_logits
            history[event] = history_logits(model,[rows[i] for i in keep.nonzero().flatten().tolist()],roles,bands)
    return result


def metrics(prob,hits):
    """Top-label calibration, 10 equal-width bins, with abstention counted separately."""
    prob = np.asarray(prob,dtype=np.float64)
    hits = np.asarray(hits,dtype=np.float64)
    if not len(prob):
        return dict(ticks=0,hits=0,brier=None,ece=None)
    bins = np.minimum(9,(prob*10).astype(int))
    return dict(ticks=len(prob),hits=int(hits.sum()),brier=float(np.mean((prob-hits)**2)),
                ece=float(np.abs(np.bincount(bins,weights=prob-hits)).sum()/len(prob)))


def support(z,temperature,history):
    """A persistent lead must not already be fading versus its trailing mean."""
    prob = (z/temperature).softmax(1).amax(1)
    result = {0.:prob}
    if history is None:
        return result
    windows = torch.zeros(len(WINDOWS),len(z),dtype=prob.dtype)
    cache = {}
    for i,(slot,frames) in enumerate(zip(z.argmax(1).tolist(),history,strict=True)):
        level = current = float(prob[i])
        total = 0.
        j = 1
        for n,(age,earlier) in enumerate(frames,1):
            if id(earlier) not in cache:
                cache[id(earlier)] = (earlier/temperature).softmax(0).tolist()
            prior = cache[id(earlier)][slot]
            total += prior
            level = min(level,prior)
            while j<len(WINDOWS) and age>=WINDOWS[j]-1e-6:
                windows[j,i] = level if current>=total/n else 0.
                j += 1
    result.update({s:windows[i] for i,s in enumerate(WINDOWS) if i})
    return result


def fit(observed,history=None):
    """Conservative softening only. No validation examples or per-slot offsets."""
    if len(observed)<2 or any(len(y)<MIN_SAMPLES for _,y,_ in observed.values()):
        raise ValueError('Need at least ten unique-top single-target samples per training event for calibration')
    def objective(temp):
        return np.mean([float(torch.nn.functional.cross_entropy(z/temp,y)) for z,y,_ in observed.values()])
    temperature = min(TEMPERATURES,key=objective)
    sizes = sorted({k for _,_,counts in observed.values() for k in counts.tolist()})
    predictions = [(support(z,temperature,history[k] if history is not None else None),z.argmax(1)==y,counts)
                   for k,(z,y,counts) in observed.items()]
    thresholds,windows = {},{}
    for size in sizes:
        # Prefer frame-only support, then the shortest qualifying persistence.
        for seconds in predictions[0][0]:
            groups = [(p[seconds][counts==size],hit[counts==size])
                      for p,hit,counts in predictions if (counts==size).any()]
            if len(groups)<2:
                break
            for level in THRESHOLDS:
                def passes(p,hit):
                    kept = p>=level
                    return (int(kept.sum())>=max(MIN_SAMPLES,math.ceil(len(p)*MIN_COVERAGE))
                            and float(hit[kept].double().mean())>=MIN_PRECISION)
                if all(passes(p,hit) for p,hit in groups):
                    thresholds[str(size)] = level
                    windows[str(size)] = seconds
                    break
            if str(size) in thresholds:
                break
    config = dict(spec=spec(),temperature=temperature,thresholds=thresholds)
    if history is not None:
        config['window_s'] = windows
    return config


def summarize(observed,config,history=None):
    groups = []
    for event,(z,y,counts) in observed.items():
        raw = z.softmax(1).amax(1)
        prob = (z/config['temperature']).softmax(1).amax(1)
        hits = z.argmax(1)==y
        limits = torch.tensor([config['thresholds'].get(str(n),2.) for n in counts.tolist()],dtype=torch.double)
        evidence = prob.clone()
        if 'window_s' in config:
            scores = support(z,config['temperature'],history[event])
            for n,seconds in config['window_s'].items():
                match = counts==int(n)
                evidence[match] = scores[seconds][match]
        keep = evidence>=limits
        by_target = []
        for slot in y.unique().tolist():
            target = y==slot
            by_target.append(dict(slot=slot,ticks=int(target.sum()),kept=int((target&keep).sum()),
                                  hits=int((target&keep&hits).sum())))
        groups.append(dict(event_id=fingerprint(event),raw=metrics(raw,hits),calibrated=metrics(prob,hits),
                           kept=metrics(prob[keep],hits[keep]),by_target=by_target,
                           by_valid_views={str(n):int((counts==n).sum()) for n in counts.unique().tolist()}))
    return groups


class Reliability:
    """Decisions are already made when review labels reach this accumulator."""
    def __init__(self):
        self.raw,self.prob,self.hit,self.keep = [],[],[],[]
        self.sizes = Counter()

    def add(self,record,correct):
        self.raw.append(record['raw_confidence'])
        self.prob.append(record['confidence'])
        self.hit.append(bool(correct))
        self.keep.append(record['confident'])
        self.sizes[str(record['valid_views'])] += 1

    def report(self):
        selected = np.array(self.keep,bool)
        return dict(raw=metrics(self.raw,self.hit),calibrated=metrics(self.prob,self.hit),by_valid_views=dict(self.sizes),
                    kept=metrics(np.asarray(self.prob)[selected],np.asarray(self.hit)[selected]))


class Stability:
    """A confidence filter can suppress review hints, never authorize a protected edit."""
    def __init__(self,config):
        validate(config)
        self.config = config
        self.counts = Counter()
        self.series = []
        self.reset()

    def reset(self):
        self.key = self.last = self.start = None

    def annotate(self,p,r,record):
        if 'view' not in record:
            self.series.clear()
            self.reset()
            return
        limit = self.config['thresholds'].get(str(record['valid_views']))
        t = p['event_time_s']
        evidence = record['confidence']
        if 'window_s' in self.config:
            window = self.config['window_s'].get(str(record['valid_views']),0.)
            identity = p['generation'],tuple(p['camera_ids']),tuple(record['valid_slots']),record['view']
            if (r['reset_reason'] or r.get('media_faults') or (self.series and
                    (self.series[-1][2]!=identity or not 0<t-self.series[-1][0]<=1.01))):
                self.series.clear()
            self.series.append((t,evidence,identity))
            while len(self.series)>1 and t-self.series[1][0]>=window-1e-6:
                self.series.pop(0)
            if window:
                past = [v for _,v,_ in self.series[:-1]]
                if not past or t-self.series[0][0]<window-1e-6 or evidence<sum(reversed(past))/len(past):
                    evidence = 0.
                else:
                    evidence = min(evidence,min(past))
            record.update(window_s=window,support=evidence)
        confident = limit is not None and evidence>=limit
        key = (p['generation'],tuple(p['camera_ids']),p['current_program'],record['view'],record['role'],
               tuple(record['valid_slots']))
        reason = None
        if not confident:
            reason = 'unsupported_coverage' if limit is None else 'low_confidence'
        elif (record['status']=='blocked' or r['reset_reason'] or r['scene_intervention']
              or r['rhythm_intervention'] or r['activity_intervention'] or r['narrative']['held']
              or r['possible_overlap'] or r['clean_handoff'] or r.get('media_faults')
              or r['voice_tail'] or r.get('activity_source') or r['reason']!='learned_suggestion'
              or record['role'] is None):
            reason = 'protected_tick'
        if reason:
            self.reset()
        else:
            if self.key!=key or not 0<t-self.last<=1.01:
                self.start = t
            self.key,self.last = key,t
            if t-self.start<.5-1e-6:
                reason = 'await_confirmation'
        record.update(confident=confident,stability=reason or 'stable')
        self.counts[record['stability']] += 1
        if reason and record['status']=='review':
            record.update(status='blocked',reason=reason)
