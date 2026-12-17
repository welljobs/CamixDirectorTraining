"""Offline A/B ranker: frame utility plus adjacent edit costs, not a live control."""
from collections import Counter
from pathlib import Path
import math

import numpy as np
import torch
from torch.nn import functional as F

from .aesthetic_probe_v2 import AestheticProbe, TECH, FRAME, CUT, FIELDS, space, transition
from .contracts_v2 import fingerprint, integer, load_json, program_at, sha256
from .runtime import atomic_json
from .storage import digest_file
from .training_state import save_torch

FORMAT = 'camix_shot_ranker_v2'
WEAK = 'weak_technical_only'
QUALIFICATIONS = (WEAK, 'reviewed_visual_research', 'synthetic_smoke_only')
VISUAL = {'technical', 'aesthetics', 'continuity'}


def specification():
    return dict(probe=space(), model=digest_file(Path(__file__)), pooling='mean_ticks_with_adjacent_edits')


def vector(row, edge):
    return np.array([row[k] for k in FRAME]+[edge[k] for k in CUT],np.float32)


def descriptor(times, blocks, variant):
    path = [program_at(variant['initial_program'],variant['cuts'],t) for t in times]
    # Do not silently collapse off-grid inserts or compare different subsets of A and B.
    actual = [p for j,p in enumerate(path) if j and p!=path[j-1]]
    requested = [c['camera_id'] for c in variant['cuts'] if c['time_s']>times[0]]
    if actual != requested or sum(c['time_s']<=times[0] for c in variant['cuts'])>1:
        return None
    values = []
    last = None
    for i,(p,b) in enumerate(zip(path,blocks,strict=True)):
        if p not in b:
            return None
        edge = transition(last if i and path[i-1]!=p else None,b[p])
        values.append(vector(b[p],edge))
        last = b[p]
    return np.mean(values,axis=0)


def reviewed_pair(root,event,row,probe,stop_file):
    from .features_v2 import iter_features
    hz = event.header['decision_hz']
    begin = math.ceil(row['start_s']*hz)
    end = min(event.index['ticks'],math.ceil(row['end_s']*hz))
    if end<=begin or end-begin>512:
        raise ValueError('Visual comparison must span 1..512 decision ticks')
    m = event.manifest
    blocks, times = [], []
    probe.previous.clear()
    # One context sample for motion, never a cut across the clip boundary.
    for chunk,arrays in iter_features(root,event.cache_id,max(0,begin-1),end):
        lo = max(0,begin-1-chunk['tick_start'])
        hi = end-chunk['tick_start']
        part = {k:v[lo:hi] for k,v in arrays.items()}
        observed = probe.observe(m['cameras'],part,m['clock']['delay_s'],stop_file)
        for t,block in zip(part['times'],observed,strict=True):
            if row['start_s']<=t<row['end_s']:
                times.append(float(t))
                blocks.append(block)
    if len(times)!=end-begin:
        raise ValueError('Incomplete comparison clock')
    a,b = (descriptor(times,blocks,row[key]) for key in ('a','b'))
    if a is None or b is None or np.array_equal(a,b):
        return None
    return a-b


def tensors(examples):
    if not examples:
        raise ValueError('Need usable visual A/B pairs in train and validation')
    ids, differences, labels, tags = zip(*examples)
    x = torch.from_numpy(np.stack(differences).astype(np.float32))
    y = torch.tensor([{'a':1., 'b':-1., 'tie':0.}[k] for k in labels])
    if not y.any():
        raise ValueError('Need directional visual preferences, not only ties')
    if x.shape!=(len(ids),len(FIELDS)) or not torch.isfinite(x).all() or x.abs().max()>1.00001:
        raise ValueError('Invalid visual feature difference')
    counts = Counter(ids)
    weights = torch.tensor([1./counts[i]/len(counts) for i in ids])
    return x,y,weights,np.asarray(tags)


def loss(logits,y,w):
    return (torch.where(y==0,logits.square(),F.softplus(-logits*y))*w).sum()


def metrics(data,coef):
    x,y,w,tags = data
    margin = x@coef
    ok = (margin*y>0).numpy()
    ranked = (y!=0).numpy()
    def counts(mask):
        total = int(ranked[mask].sum())
        correct = int(ok[mask].sum())
        return dict(ranked=total,correct=correct,accuracy=correct/total if total else None,
                    ties=int((~ranked[mask]).sum()))
    return dict(**counts(slice(None)),macro_event_loss=float(loss(margin,y,w)),
                by_reason={k:counts(tags==k) for k in sorted(set(tags.tolist()))})


def fit(groups,output,qualification,evidence,epochs=80,stop_file=None):
    integer(epochs,'aesthetic epochs',1,1000)
    if qualification not in QUALIFICATIONS:
        raise ValueError('Unknown aesthetic supervision')
    train,val = (tensors(groups[s]) for s in ('train','validation'))
    ids = [{r[0] for r in groups[s]} for s in ('train','validation')]
    if ids[0]&ids[1]:
        raise ValueError('Overlapping visual events')
    if qualification==WEAK and any(data[0][:,len(TECH):].any() for data in (train,val)):
        raise ValueError('Synthetic degradations cannot teach composition')
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty aesthetic output')
    # Identifiable pairwise logit (no intercept). Fixed epochs; validation never updates weights.
    torch.set_num_threads(2)
    coef = torch.zeros(len(FIELDS),requires_grad=True)
    optim = torch.optim.Adam([coef],lr=.05)
    x,y,w,_ = train
    for _ in range(epochs):
        if stop_file and Path(stop_file).exists():
            raise InterruptedError('Aesthetic learning stopped')
        objective = loss(x@coef,y,w)+.002*coef.square().sum()
        optim.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_([coef],1.,error_if_nonfinite=True)
        optim.step()
    coef = coef.detach()
    info = dict(qualification=qualification, spec=specification(), epochs=epochs,
                provenance_id=fingerprint(evidence), training_media=sorted(set(evidence['training_media'])),
                professional_evidence=False,production_approved=False,execute_allowed=False,offline_only=True)
    path = output/'aesthetic.pt'
    save_torch(path,dict(format=FORMAT,**info,coef=coef))
    report = dict(format='camix_aesthetic_training_v2',**info,checkpoint_sha256=digest_file(path),
                  train=metrics(train,coef),validation=metrics(val,coef),provenance=evidence,
                  coefficients=dict(zip(FIELDS,coef.tolist())),
                  warning='Pairwise research score, not a probability, expert certificate or authority to cut')
    atomic_json(output/'aesthetic-training.json',report)
    return report


def load_head(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size>8*1024**2:
        raise ValueError('Missing/excessive visual ranker')
    p = torch.load(path,map_location='cpu',weights_only=True)
    if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('qualification') not in QUALIFICATIONS
            or p.get('spec')!=specification() or p.get('offline_only') is not True
            or any(p.get(k) is not False for k in ('production_approved','execute_allowed','professional_evidence'))):
        raise ValueError('Incompatible offline visual ranker')
    sha256(p['provenance_id'])
    for s in p['training_media']:
        sha256(s)
    coef = p['coef']
    if (not isinstance(coef,torch.Tensor) or coef.dtype!=torch.float32 or coef.shape!=(len(FIELDS),)
            or not torch.isfinite(coef).all() or (p['qualification']==WEAK and coef[len(TECH):].any())):
        raise ValueError('Invalid visual ranker coefficients')
    return coef.detach().numpy(),p


def eligible(row):
    reasons = set(row['reason_tags'])
    return row['label']!='uncertain' and bool(reasons) and reasons <= VISUAL


def train_reviewed(root,corpus,output,epochs=80,allow_synthetic=False,stop_file=None):
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus, corpus_identity
    from .v2 import artifact_path
    doc = load_json(artifact_path(root,str(corpus)))
    groups = {'train':[], 'validation':[]}
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in groups:
            raise ValueError('Use train and validation only; omit sealed test sources')
    events = load_corpus(root,doc,allow_synthetic)
    for split in groups:
        if not any(eligible(r) and r['label']!='tie' for e in events if e.manifest['split']==split
                   for r in e.manifest['comparisons']):
            raise ValueError('Both splits need reviewed directional visual A/B: technical, aesthetics or continuity only')
    probe = AestheticProbe(root)
    spec = specification()
    skipped = Counter()
    media = set()
    for event in events:
        m = event.manifest
        group = groups[m['split']]
        for row in m['comparisons']:
            if not eligible(row):
                skipped['uncertain_or_unrelated'] += 1
                continue
            diff = reviewed_pair(root,event,row,probe,stop_file)
            if diff is None:
                skipped['incomplete_or_indistinguishable'] += 1
                continue
            group.append((m['original_event_id'],diff,row['label'],'+'.join(sorted(row['reason_tags']))))
            if len(group)>100000:
                raise ValueError('Limit aesthetic training to 100000 comparisons per split')
        if m['split']=='train':
            media.update(c['video_sha256'] for c in m['cameras'])
        bind_media(root,m,verify=True)
    if spec!=specification():
        raise ValueError('Visual model changed during extraction')
    kind = 'synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_visual_research'
    return fit(groups,output,kind,dict(corpus=corpus_identity(events),skipped=dict(skipped),
                                    training_media=sorted(media)),epochs,stop_file)
