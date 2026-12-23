"""Reviewed reference-relative trajectory preferences, not online RL or reward hacking.

Each variant has its own observed PGM/held time and causal recurrent state.
Only its past is fed to the policy; full-clip preferences remain targets.
"""
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .contracts_v2 import program_at
from .features_v2 import iter_features
from .model_v2 import action_log_probs
from .policy_runtime_v2 import CausalSignals, tensors_for_step
from .training_state import TrainingCancelled

MAX_POLICY_CLIP_STEPS = 128


class UnavailableVariant(ValueError):
    pass


def usable_comparisons(event):
    result=[]
    for row in event.manifest['comparisons']:
        if row['label']=='uncertain':continue
        steps=math.ceil((row['end_s']-row['start_s'])*event.index['config']['decision_hz'] - 1e-9)
        if steps>MAX_POLICY_CLIP_STEPS:
            raise ValueError('Preference clip exceeds 128 decision steps; obtain a shorter reviewed comparison, do not silently split its label')
        result.append(row)
    return result


def trajectory_log_likelihood(root, model, event, row, variant, stop_file=None, *, per_step=False):
    device=next(model.parameters()).device
    state=model.initial_state(device=device);signals=CausalSignals()
    ids=[c['id'] for c in event.manifest['cameras']]
    current=event.manifest['initial_program'];last_cut=0.;event_position=0;values=[]
    end_tick=math.ceil(row['end_s']*event.index['config']['decision_hz'])
    for chunk,arrays in iter_features(root,event.cache_id,tick_end=min(end_tick,event.index['ticks'])):
        for local,timestamp in enumerate(arrays['times']):
            t=float(timestamp)
            if t>=row['end_s']:break
            if stop_file and Path(stop_file).exists():raise TrainingCancelled('Preference training stopped at epoch boundary recovery scope')
            before=t<row['start_s']
            cuts=event.manifest['program_events']
            prefix_limit=t if before else row['start_s']
            while event_position<len(cuts) and cuts[event_position]['time_s']<prefix_limit:
                cut=cuts[event_position]
                if current!=cut['camera_id']:current,last_cut=cut['camera_id'],cut['time_s']
                event_position+=1
            pgm=np.zeros((1,len(ids)),np.float32);pgm[0,ids.index(current)]=1
            observed={key:value[local:local+1] for key,value in arrays.items()}
            observed.update(current_program=pgm,held_seconds=np.array([[max(0.,t-last_cut)]],np.float32),
                            style_features=np.array([[event.manifest['style'].get(k,0.) for k in ('pace','reaction_bias','detail_bias')]],np.float32))
            inputs,prepared=tensors_for_step(observed,0,model.config,device,signals,event.manifest['clock'])
            if before:
                with torch.no_grad():outputs=model(*inputs,*state)
                state=tuple(x.detach() for x in outputs[4:])
            else:
                outputs=model(*inputs,*state);state=outputs[4:]
                target=program_at(variant['initial_program'],variant['cuts'],t)
                logp,legal=action_log_probs(outputs[0],outputs[1],prepared['video_mask'],prepared['current_program'])
                action=0 if target==current else ids.index(target)+1
                if not bool(legal[0,action]):raise UnavailableVariant('A/B trajectory selects unavailable video; re-review rather than invent an action')
                values.append(logp[0,action])
                if target!=current:current,last_cut=target,t
    if not values:raise UnavailableVariant('No sampled comparison ticks')
    return torch.stack(values) if per_step else torch.stack(values).mean()


def preference_epoch(root, model, reference, events, beta, optimizer=None, stop_file=None, progress=None):
    model.eval();reference.eval()  # Disable dropout noise in trajectory comparisons, gradients remain enabled.
    groups={};correct=0;count=0;ties=0;skipped=0
    for event_no,event in enumerate(events):
        rows=usable_comparisons(event)
        for row_no,row in enumerate(rows):
            try:
                a=trajectory_log_likelihood(root,model,event,row,row['a'],stop_file)
                b=trajectory_log_likelihood(root,model,event,row,row['b'],stop_file)
                with torch.no_grad():
                    ra=trajectory_log_likelihood(root,reference,event,row,row['a'],stop_file)
                    rb=trajectory_log_likelihood(root,reference,event,row,row['b'],stop_file)
            except UnavailableVariant:
                skipped+=1;continue
            relative=beta*((a-b)-(ra-rb))
            if row['label']=='tie':loss=relative.square();ties+=1
            else:
                sign=1. if row['label']=='a' else -1.
                loss=F.softplus(-sign*relative);correct+=float(sign*relative.detach()>0);count+=1
            if not torch.isfinite(loss):raise ValueError('Non-finite trajectory preference objective')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
            groups.setdefault(event.manifest['original_event_id'],[]).append(float(loss.detach()))
            if progress:progress(phase='preference',event=event_no+1,events=len(events),batch=row_no+1,batches=len(rows))
    if not groups:raise ValueError('No usable reviewed preference trajectories')
    return dict(macro_event_loss=float(np.mean([np.mean(v) for v in groups.values()])),
                action_accuracy=None,preference_relative_sign_accuracy=correct/count if count else None,
                comparisons=count,ties=ties,unavailable_comparisons=skipped,independent_events=len(groups),
                objective='reference_relative_mean_trajectory_loglikelihood_v1; ties constrain relative changes, not unique camera probabilities')


def director_rows(event):
    """Use sampled actions rather than JSON differences; retain the rejoin tick."""
    hz = event.index['config']['decision_hz']
    seen, pairs = set(), []
    for row in usable_comparisons(event):
        if not row['reason_tags']:
            raise ValueError('Director pairs require a reviewed reason tag')
        ticks = [i for i in range(max(0, math.floor(row['start_s']*hz)), math.ceil(row['end_s']*hz))
                 if row['start_s'] <= i/hz < row['end_s']]
        if len(ticks) > MAX_POLICY_CLIP_STEPS:
            raise ValueError('Director comparison exceeds 128 decision steps')
        paths = [tuple(program_at(v['initial_program'], v['cuts'], i/hz) for i in ticks)
                 for v in (row['a'], row['b'])]
        if paths[0] == paths[1]:
            raise ValueError('Director A/B variants are identical at decision frequency')
        key = (ticks[0], *sorted(paths))
        if key in seen:
            raise ValueError('Duplicate or reversed director comparison')
        seen.add(key)
        differs = [a != b for a, b in zip(*paths)]
        positions = [i for i, changed in enumerate(differs) if changed or (i and differs[i-1])]
        pairs.append((row, positions, len(ticks)))
    if not any(row['label'] in ('a', 'b') for row, _, _ in pairs):
        raise ValueError('Each director event needs a decisive reviewed A/B preference: '+event.manifest['original_event_id'])
    return pairs


def director_epoch(root, model, reference, events, beta, optimizer=None, stop_file=None, progress=None):
    """Reference-relative ranking + winner imitation; one normalized update per event.

    Shared history still drives recurrent state but does not dilute the ranking
    signal. Invalid variants fail the run, rather than biasing the reviewed set.
    """
    model.eval()
    reference.eval()
    groups, reasons = [], {}
    correct = count = ties = steps = 0
    for event_no, event in enumerate(events):
        pairs = director_rows(event)
        losses = []
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        for row_no, (row, positions, length) in enumerate(pairs):
            def scores(policy):
                result = []
                for side in ('a', 'b'):
                    values = trajectory_log_likelihood(root, policy, event, row, row[side], stop_file, per_step=True)
                    if len(values) != length:
                        raise ValueError('Preference observation clock mismatch')
                    result.append(values[positions].mean())
                return result

            with torch.no_grad():
                ra, rb = scores(reference)
            a, b = scores(model)
            relative = beta*((a-b)-(ra-rb))
            steps += len(positions)
            if row['label'] == 'tie':
                loss = relative.square()
                ties += 1
            else:
                if row['label'] == 'a':
                    winner, old_margin, new_margin = a, ra-rb, a-b
                else:
                    winner, old_margin, new_margin = b, rb-ra, b-a
                margin = beta*(new_margin-old_margin)
                loss = F.softplus(-margin) - .2*winner
                improved = int(margin.detach().item() > 0)
                correct += improved
                count += 1
                for tag in row['reason_tags']:
                    bucket = reasons.setdefault(tag, dict(ranked=0, relative_improvements=0, preferred_logp_sum=0.,
                                                         reference_preferred=0, policy_preferred=0, margin_change=0.))
                    bucket['ranked'] += 1
                    bucket['relative_improvements'] += improved
                    bucket['preferred_logp_sum'] += winner.detach().item()
                    bucket['reference_preferred'] += int(old_margin.item() > 0)
                    bucket['policy_preferred'] += int(new_margin.detach().item() > 0)
                    bucket['margin_change'] += (new_margin.detach()-old_margin).item()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite director preference objective')
            if optimizer is not None:
                (loss/len(pairs)).backward()
            losses.append(loss.detach().item())
            if progress:
                progress(phase='director', event=event_no+1, events=len(events), batch=row_no+1, batches=len(pairs))
        if optimizer is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        groups.append(float(np.mean(losses)))
    for bucket in reasons.values():
        bucket['preferred_action_logp'] = bucket.pop('preferred_logp_sum') / bucket['ranked']
        bucket['mean_margin_change'] = bucket.pop('margin_change') / bucket['ranked']
    return dict(macro_event_loss=float(np.mean(groups)), action_accuracy=None,
                preference_relative_sign_accuracy=correct/count, comparisons=count, ties=ties,
                disagreement_steps=steps, by_reason=reasons, independent_events=len(groups),
                objective='director_disagreement_relative_rank_plus_0.2_winner_nll_v1')
