"""Set-valued and masked supervision. Uncertain/unannotated never becomes KEEP."""
import torch
from torch.nn import functional as F
from .model_v2 import action_log_probs
from .decision_v2 import choose_action

DEFAULT_WEIGHTS = dict(action=1., switch=.2, intent=.1, visibility=.1)


def policy_losses(outputs, observations, targets, weights=None, cut_weight=1.):
    weights = DEFAULT_WEIGHTS if weights is None else weights
    switch, camera, intent, visibility = outputs[:4]
    logp, legal = action_log_probs(switch, camera, observations['video_mask'], observations['current_program'])
    accepted = targets.get('policy_acceptable_cameras', targets['acceptable_cameras']) > .5
    current = observations['current_program'] > .5
    good = torch.cat(((accepted & current).any(1, keepdim=True), accepted & ~current), 1) & legal
    rows = targets.get('action_annotated', targets['annotated']).bool() & good.any(1)
    masked = torch.where(good, logp, torch.full_like(logp, -10000))
    action_values = -torch.logsumexp(masked, 1)
    loss = switch.sum()*0
    metrics = {}
    def add(name, values, mask):
        nonlocal loss
        count = float(mask.sum().detach())
        if count:
            total = (values*mask).sum()
            loss = loss + weights[name]*total/count
            metrics[name] = dict(sum=float(total.detach()), count=count)
    positive = targets['switch_mask'].bool() & (targets['switch_target'] > .5)
    multiplier = torch.where(positive, cut_weight, 1.)
    add('action', action_values * multiplier, rows)
    binary = F.binary_cross_entropy_with_logits(switch[:, 0], targets['switch_target'], reduction='none')
    add('switch', binary * multiplier, targets['switch_mask'].bool())
    intent_loss = -(targets['intent_distribution']*F.log_softmax(intent, -1)).sum(1)
    add('intent', intent_loss, targets['intent_mask'].bool())
    visibility_loss = F.binary_cross_entropy_with_logits(visibility, targets['visibility_target'], reduction='none')
    add('visibility', visibility_loss, targets['visibility_mask'])
    choice = choose_action(switch, camera, observations['video_mask'], observations['current_program'])
    scored = rows & targets['switch_mask'].bool() & (current & (observations['video_mask'] > .5)).any(1)
    for name, mask in [('tp',positive & (choice>0)), ('fn',positive & (choice==0)),
                       ('fp',~positive & (choice>0)), ('tn',~positive & (choice==0))]:
        metrics['cut_'+name] = int((scored & mask).sum().detach())
    choice = choice.clamp_min(0)
    metrics['correct'] = int((good.gather(1, choice[:, None])[:, 0] & rows).sum().detach())
    metrics['action_count'] = int(rows.sum().detach())
    return loss if any(k in metrics for k in DEFAULT_WEIGHTS) else None, metrics


def distillation_loss(student, teacher, observations, temperature=2.):
    sp, mask = action_log_probs(student[0]/temperature, student[1]/temperature,
                                observations['video_mask'], observations['current_program'])
    tp, _ = action_log_probs(teacher[0]/temperature, teacher[1]/temperature,
                            observations['video_mask'], observations['current_program'])
    valid = mask.any(1)
    if not valid.any():
        return student[0].sum()*0
    terms = torch.exp(tp)*(tp-sp)
    return (terms*mask).sum(1)[valid].mean()*temperature**2
