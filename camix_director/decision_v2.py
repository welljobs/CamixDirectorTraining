"""Versioned research decision and source-health rules shared by V2 replay and shadow."""
import math
import torch

DECISION_VERSION = 'factorized_v1'
MAX_VIDEO_AGE = 1.0
MAX_AUDIO_AGE = 1.0
MAX_AV_SKEW = .5
FREEZE_SECONDS = 5.


def choose_action(switch, scores, video, current):
    """0=hold, 1..N=cut, -1=abstain. Candidate count never divides the switch score."""
    valid = video > .5
    now = current > .5
    can_hold = (now & valid).any(1)
    other = valid & ~now
    best = scores.masked_fill(~other, -torch.inf).argmax(1) + 1
    take = (~can_hold | (switch[:, 0] > 0)) & other.any(1)
    return torch.where(take, best, torch.where(can_hold, 0, -1))


def switch_summary(metrics):
    tp, fp, fn, tn = (int(metrics.get('cut_' + k, 0)) for k in ('tp','fp','fn','tn'))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                miss_rate=fn/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


class MediaHealth:
    """Use capture timestamps, not just arrival. Identical features can also be a static shot."""
    def __init__(self):
        self.previous = {}
        self.previous_audio = {}

    def filter(self, arrays, ids, cutoff, base_dim=None):
        faults = {}
        video, audio = arrays['video_mask'][0], arrays['audio_mask'][0]
        for i, cid in enumerate(ids):
            reasons = []
            ve = float(arrays['video_end_s'][0, i])
            ae = float(arrays['audio_end_s'][0, i])
            if video[i]:
                signature = arrays['visual'][0, i, :base_dim].tobytes()
                old = self.previous.get(cid)
                if ve < 0 or cutoff-ve > MAX_VIDEO_AGE+1e-6:
                    reasons.append('stale_video')
                elif old and ve < old[0]-1e-6:
                    reasons.append('backward_video')
                else:
                    since = old[2] if old and old[1] == signature else cutoff
                    self.previous[cid] = (ve, signature, since)
                    if cutoff-since >= FREEZE_SECONDS:
                        reasons.append('frozen_or_static_video')
                if reasons:
                    video[i] = 0
                    arrays['visual'][0, i] = 0
            if audio[i]:
                if ae < 0 or cutoff-ae > MAX_AUDIO_AGE+1e-6:
                    audio[i] = 0
                    reasons.append('stale_audio')
                elif ae < self.previous_audio.get(cid,ae)-1e-6:
                    audio[i] = 0
                    reasons.append('backward_audio')
                elif video[i] and abs(ae-ve) > MAX_AV_SKEW+1e-6:
                    audio[i] = 0
                    reasons.append('av_skew')
                if not audio[i]:
                    arrays['audio_rms'][0, i] = 0
                else:
                    self.previous_audio[cid]=ae
            if reasons:
                faults[cid] = reasons
        return faults


class SmoothedAudio:
    """Causal RMS EMA, one-second time constant, switching ratio 1.5."""
    def __init__(self):
        self.energy = {}
        self.last = None

    def select(self, now, audible, current):
        decay = math.exp(-(now-self.last)) if self.last is not None else 0.
        self.last = now
        self.energy = {k: self.energy.get(k, x)*decay + x*(1-decay) for k, x in audible.items()}
        if not self.energy:
            return current
        best = max(self.energy, key=lambda k: (self.energy[k], k == current))
        return best if self.energy[best] > 1.5*self.energy.get(current, 0.) else current


def speaker_evidence(features, video, audio, prior=None):
    """A fixed AV/visual prior, before the trainable policy. Never rank a missing track at zero."""
    present = features[...,5]*video*audio
    w = prior if prior is not None else (.30,.40,.10,.20,0.)
    score = w[0]*features[...,0]+w[1]*features[...,1]+w[2]*features[...,2]+w[3]*features[...,3]+w[4]
    return score*present-1.6*(1.-present), present


def speaker_supported(features, video, audio, rms, choice, prior=None):
    """For speaker-follow suggestions only. Caller handles PGM recovery separately."""
    scores, present = speaker_evidence(features,video,audio,prior)
    idx = (choice-1).clamp(min=0)[:,None]
    best = scores.gather(1,idx)
    alternatives = scores.masked_fill(present<.5,-13.).scatter(1,idx,-13.)
    return ((choice>0) & (present.gather(1,idx)[:,0]>.5) & (rms.gather(1,idx)[:,0]>1e-5)
            & (best[:,0]>-1.) & (best[:,0]-alternatives.max(1).values>.15))
