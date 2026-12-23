"""P4.4 offline, multi-task view ranking. No policy outputs or camera IDs as features."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .aesthetic_probe_v2 import FRAME, space
from .contracts_v2 import fingerprint, integer, load_json, sha256
from .episode_model_v2 import HORIZON, LIMITS, masked, spec as episode_spec
from .episode_v2 import AGES, BIN, EVENTS, VISUAL, WIDTH, EpisodeMemory
from .narrative_model_v2 import ROLES, SIZE, StoryMemory, ablate, objective, target
from .runtime import atomic_json
from .shot_timing_v2 import labels, timeline
from .storage import digest_file
from .training_state import save_torch

FORMAT = 'camix_fusion_head_v2'
QUALIFICATIONS = ('reviewed_fusion_research','synthetic_smoke_only','ami_weak_fusion_only')
INPUT = WIDTH+len(FRAME)


def spec(language):
    return dict(code=digest_file(Path(__file__)),episode=episode_spec(language),picture=space(),
                timing=digest_file(Path(__file__).with_name('shot_timing_v2.py')),width=INPUT,cut_horizon_s=1)


def join(vector,valid,ids,pictures):
    """AMI supplies a clock-checked matrix; formal replay supplies keyed frame measurements."""
    if isinstance(pictures,dict):
        valid = valid & np.array([c in pictures for c in ids])
        pictures = np.array([[pictures[c][k] for k in FRAME] if c in pictures else [0.]*len(FRAME)
                             for c in ids],np.float32)
    if (pictures.shape!=(len(ids),len(FRAME)) or not np.isfinite(pictures).all()
            or (pictures<0).any() or (pictures>1).any()):
        raise ValueError('Invalid fusion picture measurements')
    x = np.concatenate((vector,pictures),1).astype(np.float32,copy=False)
    x[~valid] = 0.
    return x,valid


def inputs(x,bands,mode):
    state = masked(x[...,:WIDTH],bands,'short_only' if mode in ('short_only','no_long') else 'full')
    if mode in ('no_body','no_speaker','no_language'):
        state[...,:SIZE] = ablate(state[...,:SIZE],mode)
        history = state[...,SIZE:].reshape(*x.shape[:-1],len(AGES),BIN)
        if mode=='no_body':
            history[...,1:1+len(VISUAL)] = 0
        if mode=='no_speaker':
            history[...,1+len(VISUAL):-len(EVENTS)] = 0
        # Episode events are conditioned on both speech and visible actions.
        if mode!='no_speaker':
            history[...,-len(EVENTS):] = 0
    elif mode not in ('full','short_only','no_long','no_picture'):
        raise ValueError('Unknown fusion ablation')
    picture = x[...,WIDTH:]
    if mode in ('short_only','no_picture'):
        picture = torch.zeros_like(picture)
    return torch.cat((state,picture),-1)


class FusionHead(nn.Module):
    """Set-equivariant scoring. Only the conditional cut head can see elapsed time."""
    def __init__(self):
        super().__init__()
        self.story = nn.Sequential(nn.Linear(SIZE,32),nn.GELU())
        self.long = nn.Sequential(nn.Linear(WIDTH-SIZE,16,bias=False),nn.GELU())
        self.picture = nn.Sequential(nn.Linear(len(FRAME),16,bias=False),nn.GELU())
        self.shared = nn.Sequential(nn.Linear(128,48),nn.GELU(),nn.Dropout(.1))
        self.now = nn.Linear(48,len(ROLES))
        self.future = nn.Linear(48,1)
        self.cut = nn.Sequential(nn.Linear(49,16),nn.GELU(),nn.Linear(16,1))

    def forward(self,x,valid,roles,held):
        v = torch.cat((self.story(x[...,:SIZE]),self.long(x[...,SIZE:WIDTH]),self.picture(x[...,WIDTH:])),dim=-1)
        v = v.masked_fill(~valid[...,None],0.)
        context = v.sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        z = self.shared(torch.cat((v,context[:,None].expand_as(v)),dim=-1))
        duration = (held.clamp(0.,30.)/30.)[:,None,None].expand_as(z[...,:1])
        now = self.now(z).masked_fill(~(valid[...,None]&roles),-1e6)
        future = self.future(z).squeeze(-1).masked_fill(~valid,-1e6)
        cut = self.cut(torch.cat((z,duration),-1)).squeeze(-1).masked_fill(~valid,-1e6)
        return now,future,cut


@dataclass
class Example:
    vector: np.ndarray
    valid: np.ndarray
    accepted: np.ndarray
    future: np.ndarray | None = None
    held: float = 0.
    cut: int = -1
    # Loss/diagnostics only. Never copied into the model input tensor.
    clip: str = ''
    t: float = 0.
    period: float = 0.
    event: str = ''
    past: tuple = ()


def batch(rows):
    if not rows:
        raise ValueError('No usable fusion targets')
    n = max(len(row.valid) for row in rows)
    if n*len(rows)>250000:
        raise ValueError('Limit fusion to 250000 padded camera ticks per split')
    x = np.zeros((len(rows),n,INPUT),np.float32)
    valid = np.zeros(x.shape[:2],bool)
    now = np.zeros((*valid.shape,len(ROLES)),bool)
    future = np.zeros_like(valid)
    held = np.zeros(len(rows),np.float32)
    cut = np.full(len(rows),-1,np.int64)
    for i,row in enumerate(rows):
        m = len(row.valid)
        if (row.valid.shape!=(m,) or row.valid.dtype!=np.bool_ or row.vector.shape!=(m,INPUT)
                or row.accepted.shape!=(m,len(ROLES)) or row.accepted.dtype!=np.bool_
                or (row.future is not None and (row.future.shape!=row.accepted.shape or row.future.dtype!=np.bool_))):
            raise ValueError('Mismatched fusion features or targets')
        x[i,:m],valid[i,:m],now[i,:m] = row.vector,row.valid,row.accepted
        if row.future is not None:
            future[i,:m] = row.future.any(1)
        held[i],cut[i] = row.held,row.cut
    now &= valid[...,None]
    future &= valid
    x[~valid] = 0.
    if (not np.isfinite(x).all() or (valid.sum(1)<2).any() or (now.any(1).sum(1)!=1).any()
            or not np.isfinite(held).all() or (held<0).any() or not np.isin(cut,[-1,0,1]).all()
            or ((cut>=0)&(now.sum((1,2))!=1)).any()):
        raise ValueError('Invalid fusion examples or ambiguous timing')
    return tuple(torch.from_numpy(a) for a in (x,valid,now,future,held,cut))


def loss(outputs,y,future,cut,timing,weight=None):
    scores,forecast,hazard = outputs
    # Marginalize over camera alternatives, not one arbitrary "correct" slot.
    cameras = scores.logsumexp(-1)
    if weight is None:
        camera_loss = objective(cameras,y.any(2))
    else:
        nll = cameras.logsumexp(1)-cameras.masked_fill(~y.any(2),-torch.inf).logsumexp(1)
        camera_loss = (weight*nll).mean()
    value = objective(scores,y)+.5*camera_loss
    known = future.any(1)
    if known.any():
        value = value+.3*objective(forecast[known],future[known])
    known = cut>=0
    if timing and known.any():
        logits = hazard[known][y[known].any(2)]
        value = value+.3*nn.functional.binary_cross_entropy_with_logits(logits,cut[known].float())
    return value


def winners(scores):
    top,idx = scores.topk(2,dim=-1)
    return idx[...,0],(top[...,0]-top[...,1])>1e-6


@torch.inference_mode()
def evaluate(model,data,roles,bands,mode,timing,forecast):
    x,valid,y,future,held,cut = data
    batches = [model(inputs(a,bands,mode),v,roles,d)
               for a,v,d in zip(x.split(256),valid.split(256),held.split(256),strict=True)]
    scores,next_view,hazard = (torch.cat(parts) for parts in zip(*batches,strict=True))
    if not all(torch.isfinite(a).all() for a in (scores,next_view,hazard)):
        raise ValueError('Non-finite fusion score')
    cameras = scores.logsumexp(2)
    top,unique = winners(cameras)
    rows = torch.arange(len(y))
    camera = y.any(2)
    hits = camera[rows,top]&unique
    single = camera&(camera.sum(1,keepdim=True)==1)
    role,certain = winners(scores[rows,top])
    joint = hits&certain&y[rows,top,role]
    truth = y.any(1)
    result = dict(ticks=len(y),camera_hits=int(hits.sum()),joint_hits=int(joint.sum()),ties=int((~unique).sum()),
                  camera_loss=float(objective(cameras,camera)),joint_loss=float(objective(scores,y)),
                  picked_by_slot=top[unique].bincount(minlength=valid.shape[1]).tolist(),
                  accepted_by_slot=camera.sum(0).tolist(),
                  singleton_by_slot=single.sum(0).tolist(),singleton_hits_by_slot=(single&hits[:,None]).sum(0).tolist(),
                  by_intent={k:dict(ticks=int(truth[:,i].sum()),camera_hits=int((hits&truth[:,i]).sum()))
                             for i,k in enumerate(ROLES)})
    if forecast:
        best,certain = winners(next_view)
        result.update(future_ticks=int(future.any(1).sum()),future_hits=int((future[rows,best]&certain).sum()))
    if timing:
        known = cut>=0
        actual = cut[known].bool()
        predicted = hazard[known][camera[known]]>=0
        result['timing'] = dict(ticks=len(actual),cuts=int(actual.sum()),predicted=int(predicted.sum()),
                                cut_hits=int((actual&predicted).sum()),hold_hits=int((~actual&~predicted).sum()))
    return result,hits


@torch.inference_mode()
def check_order(model,data,roles,bands):
    """Run both orders on the same ticks. Position invariance alone does not rule out visual bias."""
    x,valid,_,_,held,_ = data
    error = 0.
    for a,v,d in zip(x.split(256),valid.split(256),held.split(256),strict=True):
        a = inputs(a,bands,'full')
        original = model(a,v,roles,d)
        reversed_slots = model(a.flip(1),v.flip(1),roles,d)
        for u,w in zip(original,reversed_slots,strict=True):
            error = max(error,float((u-w.flip(1)).abs().max()))
    if error>1e-4:
        raise ValueError('Fusion predictions depend on camera order')
    return error


def optimize(train,roles,bands,timing,mode,epochs,stop_file,weights=None):
    if weights is not None:
        from .director_training_v2 import auxiliary_loss
    x,valid,y,future,held,cut = train
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = FusionHead()
        optim = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.03)
        for _ in range(epochs):
            for ids in torch.randperm(len(x)).split(128):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Fusion training stopped')
                features = inputs(x[ids],bands,mode)
                out = model(features,valid[ids],roles,held[ids])
                w = weights[ids] if weights is not None else None
                value = loss(out,y[ids],future[ids],cut[ids],timing,w)
                if w is not None:
                    value = value+.25*auxiliary_loss(model,features,valid[ids],roles,held[ids],y[ids],w)
                optim.zero_grad(set_to_none=True)
                value.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optim.step()
    return model.eval()


def calibrate_events(rows,validation,epochs,stop_file,balance_subject,director=False):
    from . import fusion_confidence_v2 as confidence
    from .subject_balance_v2 import BalancedFusion,fit_expert
    if ({r.event for r in rows}&{r.event for r in validation} or not all(r.event and r.clip for r in validation)
            or {r.clip for r in rows}&{r.clip for r in validation}):
        raise ValueError('Missing event or calibration event overlap with validation')
    observed,matched = {},{}
    history = {} if director else None
    for learning,held_out in confidence.folds(rows):
        data = batch(learning)
        x,_,y,_,_,cut = data
        roles = y.any((0,1))
        if not roles[:2].all():
            raise ValueError('Each calibration training fold needs both subject and action examples')
        bands = (x[...,SIZE:WIDTH].reshape(*x.shape[:2],len(AGES),BIN)[...,0]>0).any((0,1))
        timing = bool((cut==0).any() and (cut==1).any())
        weights = None
        if director:
            from .director_training_v2 import priority
            weights,_ = priority(learning)
        model = optimize(data,roles,bands,timing,'full',epochs,stop_file,weights)
        held = batch(held_out)
        if balance_subject:
            expert,_ = fit_expert(learning,data,epochs,stop_file)
            model = BalancedFusion(model,expert).eval()
        if director:
            base = optimize(data,roles,bands,timing,'full',epochs,stop_file)
            matched.update(confidence.observe(BalancedFusion(base,expert).eval(),held,held_out,roles,bands))
        observed.update(confidence.observe(model,held,held_out,roles,bands,history))
    config = confidence.fit(observed,history)
    control = [dict(event_id=fingerprint(k),raw=confidence.metrics(z.softmax(1).amax(1),z.argmax(1)==y))
               for k,(z,y,_) in matched.items()]
    return config,confidence.summarize(observed,config,history),control


def fit(groups,output,qualification,evidence,language='en',epochs=50,stop_file=None,*,balance_subject=False,
        diagnostic_only=False,calibrate=False,director=False,activity_groups=None):
    integer(epochs,'fusion epochs',1,500)
    if qualification not in QUALIFICATIONS or not evidence['training_media']:
        raise ValueError('Missing fusion provenance')
    for h in evidence['training_media']:
        sha256(h)
    torch.set_num_threads(2)
    train,val = (batch(groups[k]) for k in ('train','validation'))
    x,valid,y,future,held,cut = train
    roles,required = y.any((0,1)),val[2].any((0,1))
    if not roles[:2].all() or not required[:2].all() or (required&~roles).any():
        raise ValueError('Need subject and action on both splits and training support for validation intents')
    bands = (x[...,SIZE:WIDTH].reshape(*x.shape[:2],len(AGES),BIN)[...,0]>0).any((0,1))
    timing = bool((cut==0).any() and (cut==1).any())
    forecast = bool((future.any(1)&(future.sum(1)<valid.sum(1))).any())
    if qualification=='ami_weak_fusion_only' and (cut>=0).any():
        raise ValueError('Weak seat labels cannot supervise shot timing')
    if diagnostic_only:
        if output is not None or qualification!='ami_weak_fusion_only':
            raise ValueError('In-memory cross-check is development only')
    else:
        output = Path(output)
        output.mkdir(parents=True,exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('Choose empty fusion output')

    validation,hits = {},{}
    extra,diagnostics = {},{}
    weights = None
    if director:
        from .director_training_v2 import priority,segment_scores,spec as director_spec
        balance_subject = calibrate = True
        if evidence.get('availability_spec')!=director_spec():
            raise ValueError('Director requires matched scene eligibility at training and replay')
        extra['director'] = director_spec()
        weights,focus = priority(groups['train'])
    if balance_subject:
        from .subject_balance_v2 import BalancedFusion,compare,fit_expert,spec as balance_spec
        expert,support = fit_expert(groups['train'],train,epochs,stop_file)
        extra['subject_balance'] = balance_spec()
    if calibrate:
        from . import fusion_confidence_v2 as confidence
        config,oof,matched = calibrate_events(groups['train'],groups['validation'],epochs,stop_file,balance_subject,director)
        extra['confidence'] = config
        evidence = dict(evidence,calibration_events=sorted(e['event_id'] for e in oof))
    model,control = (optimize(train,roles,bands,timing,mode,epochs,stop_file,weights) for mode in ('full','short_only'))
    if director:
        plain = optimize(train,roles,bands,timing,'full',epochs,stop_file)
        validation['scene_only'],hits['scene_only'] = evaluate(
            BalancedFusion(plain,expert).eval(),val,roles,bands,'full',timing,forecast)
    if balance_subject:
        validation['unbalanced'],hits['unbalanced'] = evaluate(model,val,roles,bands,'full',timing,forecast)
        uniform,_ = fit_expert(groups['train'],train,epochs,stop_file,uniform=True)
        validation['uniform_expert'],hits['uniform_expert'] = evaluate(
            BalancedFusion(model,uniform).eval(),val,roles,bands,'full',timing,forecast)
        model = BalancedFusion(model,expert).eval()
        control = BalancedFusion(control,expert).eval()
    for mode in ('full','short_only','no_picture','no_long','no_language','no_speaker','no_body'):
        head = control if mode=='short_only' else model
        validation[mode],hits[mode] = evaluate(head,val,roles,bands,mode,timing,forecast)
    a,b = hits['full'],hits['short_only']
    full,base = validation['full'],validation['short_only']
    blockers = ['offline_research_only']
    if director:
        runs = {k:segment_scores(groups['validation'],hits[k]) for k in ('scene_only','full')}
        diagnostics['director_review'] = dict(training=focus,validation=runs,held_out_control=matched)
        if any(a['event_id']!=b['event_id'] or a['raw']['hits']<b['raw']['hits']
               for a,b in zip(oof,matched,strict=True)):
            blockers.append('director_training_event_regression')
        if full['camera_hits']<validation['scene_only']['camera_hits']:
            blockers.append('director_regression')
        for key in ('short','long'):
            old,new = runs['scene_only'][key],runs['full'][key]
            if not old:
                blockers.append('no_'+key+'_subjects')
            elif new['covered']<old['covered'] or new['wait_or_miss_s']>old['wait_or_miss_s']:
                blockers.append(key+'_subject_regression')
    if calibrate:
        history = {} if director else None
        scored = confidence.observe(model,val,groups['validation'],roles,bands,history)
        checks = confidence.summarize(scored,config,history)
        diagnostics['calibration'] = dict(training_folds=oof,validation=checks)
        if not config['thresholds']:
            blockers.append('no_supported_confidence_threshold')
        if any(e['kept']['ticks']<max(confidence.MIN_SAMPLES,e['raw']['ticks']*confidence.MIN_COVERAGE)
               for e in checks):
            blockers.append('validation_selective_coverage')
        if any(t['kept']<confidence.MIN_COVERAGE*t['ticks'] for e in checks for t in e['by_target']):
            blockers.append('validation_target_coverage')
        for event in checks:
            retained = event['kept']
            if not retained['ticks'] or retained['hits']<confidence.MIN_PRECISION*retained['ticks']:
                blockers.append('validation_selective_precision')
                break
        if any(not e['raw']['ticks'] or e['calibrated']['brier']>e['raw']['brier'] for e in checks):
            blockers.append('validation_calibration_regression')
    if balance_subject:
        paired = compare(groups['validation'],hits['unbalanced'],a)
        equal = compare(groups['validation'],hits['uniform_expert'],a)
        diagnostics['balance_comparison'] = dict(training=support,uniform=equal['base'],**paired)
        previous = validation['unbalanced']
        if full['camera_hits']<=validation['uniform_expert']['camera_hits']:
            blockers.append('no_gain_over_uniform_expert')
        for i,(current,prior) in enumerate(zip(full['singleton_hits_by_slot'],previous['singleton_hits_by_slot'])):
            if current<prior:
                blockers.append('slot_'+str(i)+'_regression_vs_unbalanced')
        if any(f['balanced']['camera_hits']<f['base']['camera_hits']
               for f in evidence.get('training_meeting_folds',{}).values()):
            blockers.append('training_meeting_regression')
        if not paired['base']['handoffs']:
            blockers.append('no_adjacent_subject_changes')
        elif (paired['balanced']['covered']<paired['base']['covered'] or
              paired['balanced']['delay_or_miss_s']>paired['base']['delay_or_miss_s']):
            blockers.append('handoff_regression')
        if not paired['base']['groups'] or paired['balanced']['clip_slot_macro']<=paired['base']['clip_slot_macro']:
            blockers.append('no_clip_slot_gain')
        if full['camera_hits']<previous['camera_hits']:
            blockers.append('overall_regression_vs_unbalanced')
        for k in ROLES:
            if full['by_intent'][k]['camera_hits']<previous['by_intent'][k]['camera_hits']:
                blockers.append(k+'_regression_vs_unbalanced')
    for other in ('short_only','no_picture','no_long'):
        if full['camera_hits']<=validation[other]['camera_hits']:
            blockers.append('no_gain_over_'+other)
    if full['camera_loss']>=base['camera_loss']:
        blockers.append('no_camera_loss_reduction')
    if not timing:
        blockers.append('no_supervised_timing')
    if not forecast:
        blockers.append('no_future_support')
    elif full['future_hits']<base['future_hits']:
        blockers.append('future_regression')
    for i,(current,previous) in enumerate(zip(full['singleton_hits_by_slot'],base['singleton_hits_by_slot'])):
        if current<previous:
            blockers.append('slot_'+str(i)+'_regression')
    for k in ROLES:
        if full['by_intent'][k]['camera_hits']<base['by_intent'][k]['camera_hits']:
            blockers.append(k+'_regression')
    if director and qualification!='ami_weak_fusion_only':
        from .director_training_v2 import train_heads
        if activity_groups is None:
            raise ValueError('Director needs reviewed activity labels')
        extra['heads'] = train_heads(output,groups,activity_groups,evidence,qualification=='synthetic_smoke_only',
                                     language,epochs,stop_file)
    info = dict(spec=spec(language),qualification=qualification,epochs=epochs,seed=42,roles=roles.tolist(),
                bands=bands.tolist(),timing=timing,forecast=forecast,training_media=sorted(set(evidence['training_media'])),
                provenance_id=fingerprint(evidence),**extra,**LIMITS)
    report = dict(format='camix_fusion_training_v2',**info,provenance=evidence,**diagnostics,
                  train=evaluate(model,train,roles,bands,'full',timing,forecast)[0],validation=validation,
                  paired=dict(gains=int((a&~b).sum()),losses=int((b&~a).sum())),blockers=blockers,
                  reversed_slot_max_error=check_order(model,val,roles,bands))
    if diagnostic_only:
        return report
    path = output/'fusion.pt'
    save_torch(path,dict(format=FORMAT,**info,state=model.state_dict()))
    report['checkpoint_sha256'] = digest_file(path)
    atomic_json(output/'fusion-training.json',report)
    return report


def train_reviewed(root,corpus,output,epochs=50,language='auto',allow_synthetic=False,stop_file=None,*,
                   balance_subject=False,calibrate=False,director=False):
    from .action_probe_v2 import ActionProbe
    from .action_tracks_v2 import ActionTracks
    from .aesthetic_probe_v2 import AestheticProbe
    from .annotations_v2 import bind_media
    from .corpus_v2 import load_corpus,corpus_identity
    from .features_v2 import iter_features
    from .narrative_speech_v2 import SpeechClock,SpeechProbe
    from .prepare_v2 import IntervalCursor
    from .shared_asd_v2 import WIDTH as ASD
    from .v2 import artifact_path
    integer(epochs,'fusion epochs',1,500)
    doc = load_json(artifact_path(root,str(corpus)))
    groups = {'train':[],'validation':[]}
    for item in doc['entries']:
        if load_json(artifact_path(root,item['index']))['document']['manifest']['split'] not in groups:
            raise ValueError('Omit sealed test events from fusion training')
    events = load_corpus(root,doc,allow_synthetic)
    if any('shared_mix' not in e.header['identity'] or e.header['decision_hz']<1. for e in events):
        raise ValueError('Fusion requires shared waveform events at 1 Hz or more')
    extra = {}
    activity_groups = None
    if director:
        from .activity_model_v2 import ActivityHistory,targets
        from .director_training_v2 import Availability,EvidenceHistory,preflight,spec as director_spec
        from .scene_probe_v2 import SceneProbe
        preflight(events)
        activity_groups = {s:[] for s in groups}
        extra['availability_spec'] = director_spec()
        scene_probe = SceneProbe(root)
    schema = spec(language)
    torch.set_num_threads(2)
    speech,body = SpeechProbe(root,language),ActionProbe(root)
    media = set()
    skipped = dict.fromkeys(groups,0)
    for e in events:
        m = e.manifest
        cams,delay,split = m['cameras'],m['clock']['delay_s'],m['split']
        ids = [c['id'] for c in cams]
        if director:
            availability = Availability(ids,delay)
            recent = EvidenceHistory()
            activity,visible = ActivityHistory(),IntervalCursor(m['events'])
        track,clock = ActionTracks(ids),SpeechClock(speech,cams)
        probe,short,memory = AestheticProbe(root),StoryMemory(),EpisodeMemory()
        current,later = (IntervalCursor(m['shot_preferences']) for _ in range(2))
        shots = iter(timeline(m['shot_preferences']))
        shot = next(shots,None)
        if split=='train':
            media.update(c[k] for c in cams for k in ('audio_sha256','video_sha256') if c[k])
        for _,a in iter_features(root,e.cache_id):
            if director:
                scenes = scene_probe.observe(cams,a,delay,stop_file)
            observations = zip(body.observe(cams,a,delay,stop_file),probe.observe(cams,a,delay,stop_file),strict=True)
            for i,(block,pictures) in enumerate(observations):
                t = float(a['times'][i])
                x,valid,_ = track.step(t,block)
                voice,audio = a['visual'][i,:,-ASD:],bool(a['audio_mask'][i,0])
                if director:
                    activity_state = activity.step(t,x,valid)
                    label,weight = targets(ids,visible.at(t),valid)
                    if weight and valid.any():
                        activity_groups[split].append((activity_state,valid,label,weight))
                        if len(activity_groups[split])>100000:
                            raise ValueError('Limit activity runs to 100000 supervised ticks per split')
                    valid,voice,audible = availability.step(scenes[i],a,i,valid,voice)
                    audio = audio and audible
                cue,end = clock.step(t+delay,m['duration_s'],a['audio_end_s'][i,0],audio,stop_file)
                state = short.step(t,x,voice,cue,valid)
                vector,_ = memory.step(t+delay,state,valid,cue,end)
                vector,valid = join(vector,valid,ids,pictures)
                past = recent.step(t,vector,valid) if director else ()
                y = target(ids,current.at(t),t)
                if valid.sum()<2 or y is None or not (y&valid[:,None]).any():
                    skipped[split] += 1
                    continue
                future = t+delay+HORIZON
                following = target(ids,later.at(future),future) if future<m['duration_s'] else None
                row = Example(vector,valid,y,following,clip=e.cache_id,event=m['original_event_id'],t=t,
                              period=1./e.header['decision_hz'],past=past)
                while shot and shot.end<=t:
                    shot = next(shots,None)
                # Time is only a covariate for the current shot's censored cut risk.
                if shot and shot.start<=t and y.sum()==1 and y[ids.index(shot.camera)].any():
                    outcome = labels(shot,t)[0]
                    if outcome>=0:
                        row.held,row.cut = t-shot.start,int(outcome>0)
                groups[split].append(row)
                if len(groups[split])>50000:
                    raise ValueError('Limit fusion runs to 50000 supervised ticks per split')
        bind_media(root,m,verify=True)
    if spec(language)!=schema:
        raise ValueError('Fusion extraction changed')
    qualification = 'synthetic_smoke_only' if any(e.manifest['source']=='synthetic' for e in events) else 'reviewed_fusion_research'
    return fit(groups,output,qualification,dict(training_media=sorted(media),corpus=corpus_identity(events),
                                               skipped_ticks=skipped,**extra),language,epochs,stop_file,
               balance_subject=balance_subject,calibrate=calibrate,director=director,activity_groups=activity_groups)
