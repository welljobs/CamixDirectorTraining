"""Opt-in, causal interview timing. May postpone ordinary cuts, never originate one."""
from collections import Counter,deque
from pathlib import Path

import numpy as np

from .decision_v2 import MAX_VIDEO_AGE,speaker_evidence
from .shared_asd_v2 import WIDTH
from .storage import digest_file

VERSION='interview_rhythm_v3'
EPS=1e-6


def optional_rhythm(enabled,actor,plan):
    if type(enabled) is not bool or enabled and (plan is None or not actor.model.config.shared_mix):
        raise ValueError('Rhythm requires explicit shared-mix scene protection')
    if enabled:
        return InterviewRhythm(actor.model.config.speaker_prior,actor.min_hold,plan.safe_wide)


class InterviewRhythm:
    """One instance per sequential replay. Only actual program changes enter the cut history."""
    def __init__(self,prior=None,min_hold=2.,safe_wide=None):
        self.prior=prior
        self.min_hold=min_hold
        self.wide=safe_wide
        self.counts=Counter()
        self._reset()

    def _reset(self):
        self.generation=self.last_t=self.program=self.previous=None
        self.cuts=deque(maxlen=16)
        self.last_voice={}
        self.leader=self.start=self.end=self.positive=None
        self.stamps={}
        self.unsupported_since=None
        self.flagged_hold=False
        self.last_cue=-float('inf')
        self.last_block=None

    def report(self,*,motion):
        return dict(version=VERSION,code=digest_file(Path(__file__)),minimum_hold_s=self.min_hold,
                    motion_code=digest_file(Path(__file__).with_name('reaction_v2.py')) if motion else None,
                    review_only=True,counts=dict(self.counts))

    def _voices(self,p,r):
        # Same uncalibrated AV prior as the speaker gate. No per-person microphone data.
        ids=p['camera_ids']
        v=np.asarray(p['visual'],dtype=np.float32)[:,-WIDTH:]
        valid=np.array([c in r['eligible_audio'] and c in r['eligible_video']
                        and r['scene_states'][c] in ('occupied','uncertain') and c!=self.wide
                        and p['audio_rms'][i]>1e-5 for i,c in enumerate(ids)])
        score,present=speaker_evidence(v,valid,valid,self.prior)
        scores={c:float(score[i]) for i,c in enumerate(ids) if present[i]>.5}
        stamps={c:(p['video_end_s'][i],p['audio_end_s'][i]) for i,c in enumerate(ids) if c in scores}
        fresh={c for c,(ve,ae) in stamps.items() if c not in self.stamps or
               (ve>self.stamps[c][0]+EPS and ae>self.stamps[c][1]+EPS)}
        self.stamps.update(stamps)
        for c in fresh:
            if scores[c]>=0:
                self.last_voice[c]=min(stamps[c])
        ranked=sorted(scores,key=scores.get,reverse=True)
        best=ranked[0] if ranked else None
        rival=scores[ranked[1]] if len(ranked)>1 else None
        margin=scores[best]-rival if rival is not None else None
        overlap=rival is not None and rival>=0.
        leader=best if best and scores[best]>-1 and (margin is None or margin>.15) else None
        if leader!=self.leader:
            self.leader=leader
            self.start=self.end=self.positive=None
        if leader is not None and scores[leader]<0:
            self.positive=None
        if leader in fresh:
            stamp=min(stamps[leader])
            if self.end is None or stamp-self.end>1.01:
                self.start=stamp
                self.start_event=p['event_time_s']
                self.positive=None
            if scores[leader]>=0 and self.positive is None:
                self.positive=(stamp,p['event_time_s'])
            self.end=stamp
        # Allow at most one 20 fps frame of PTS rounding, never more support than
        # elapsed event time. A repeated audio or video sample cannot earn a vote.
        support=0.
        if self.end is not None and leader in fresh:
            support=min(self.end-self.start+.05,p['event_time_s']-self.start_event)
        positive_s=0.
        if leader in fresh and self.positive is not None:
            positive_s=min(self.end-self.positive[0]+.05,p['event_time_s']-self.positive[1])
        return scores,fresh,margin,overlap,support,positive_s

    def _cue(self,p,r,motion,scores,fresh,support,overlap):
        now=p['event_time_s']
        bias=p['style_features'][1]
        if (not motion or self.program not in fresh or scores[self.program]<0
                or r['selected_camera']!=self.program or r['reason']!='learned_suggestion'
                or r['scene_states'][self.program]!='occupied' or p['held_seconds']<3.-bias
                or now-self.last_cue<6.-2.*bias):
            return None
        candidates=[]
        for c in fresh:
            obs=r['scene_observations'][c]
            if (c!=self.program and scores[c]<-.5 and r['decision_time_s']-self.last_voice.get(c,-10.)>1.
                    and r['scene_states'][c]=='occupied' and obs['face']>=.8 and obs['person']>=.6
                    and motion.get(c,0.)>=.075-.015*bias):
                candidates.append((motion[c],c))
        if candidates:
            amplitude,c=max(candidates)
            self.last_cue=now
            stable=self.program==self.leader and not overlap and support>=.5-EPS
            return dict(camera=c,video_frame_s=r['scene_observations'][c]['frame_s'],lookback_s=.75,
                        motion=amplitude,kind='possible_head_response' if stable else 'head_motion_only',
                        review_only=True)

    def apply(self,p,r,motion=None):
        current=p['current_program']
        t=p['event_time_s']
        held=p['held_seconds']
        target=r['selected_camera']
        reason=r['reason']
        override=reason=='operator_override'
        if (override or target is None or r['reset_reason'] or self.generation!=p['generation']
                or (self.last_t is not None and not 0<t-self.last_t<=1.01)):
            self._reset()
        self.counts['ticks']+=1
        r.update(pre_rhythm_camera=target,pre_rhythm_reason=reason,rhythm_version=VERSION,
                 rhythm_intervention=False,rhythm_review=False,reaction_cue=None,unsupported_hold=False,
                 execute_allowed=False,production_approved=False)
        if override or target is None:
            return r
        self.generation=p['generation']
        self.last_t=t
        if current!=self.program:
            self.unsupported_since=None
            self.flagged_hold=False
        if current!=self.program and self.program is not None:
            self.previous=self.program
            self.cuts.append(t-held)
        self.program=current
        while self.cuts and self.cuts[0]<t-10.:
            self.cuts.popleft()
        scores,fresh,margin,overlap,support,positive_s=self._voices(p,r)
        leader=self.leader
        score=scores.get(leader)
        clear=score is not None and score>=1.25 and (margin is None or margin>=.75) and not overlap
        pace=p['style_features'][0]
        floor=max(self.min_hold,2.5-.5*pace+.5*(len(self.cuts)>=3)-.5*clear)
        voice_age=r['decision_time_s']-self.last_voice.get(current,-10.)
        tail=voice_age<.75-.25*pace
        # Exception for a clean hand-off: an observed incumbent has just stopped,
        # the new speaker is positive and *every* observed rival fails the voice gate.
        handoff=(leader==target and target!=current and score is not None and score>=0
                 and current in fresh and target in fresh and not tail and voice_age<=2.
                 and all(v<=-1. for c,v in scores.items() if c!=target))
        r.update(rhythm_leader=leader,rhythm_score=score,rhythm_margin=margin,possible_overlap=overlap,
                 leader_support_s=support,positive_support_s=positive_s,voice_tail=tail,dynamic_hold_s=floor,clean_handoff=handoff)
        self.counts['possible_overlap_ticks']+=int(overlap)
        # An emergency cut can also be marked learned_suggestion. Do not veto recovery,
        # keep a marginal/uncertain PGM, or use the approved wide as a speaker track.
        ordinary=(reason=='learned_suggestion' and target!=current and target!=self.wide
                  and current in r['eligible_video'] and r['scene_states'][current]=='occupied'
                  and r['scene_states'][target]=='occupied')
        block=None
        if ordinary:
            if target==self.previous and held<=3.:
                block='rhythm_return'
            elif held+EPS<floor:
                block='rhythm_pace'
            elif leader!=target or target not in fresh:
                block='rhythm_unconfirmed'
            elif overlap and (positive_s+EPS<1.5-.5*pace or margin<.75):
                block='rhythm_overlap'
            elif tail and not clear and not overlap:
                block='rhythm_tail'
            elif not clear and not handoff:
                # Mere leadership while everyone scores poorly is not sustained speech.
                required=1. if score>=-.45 else 1.5
                if positive_s+EPS<.5-.25*pace and support+EPS<required-.25*pace:
                    block='rhythm_brief'
        if block:
            obs=r['scene_observations'][current]
            expires=min(r['decision_time_s']+.5,obs['frame_s']+MAX_VIDEO_AGE)
            r.update(reason=block,selected_camera=current,valid_until_s=expires,
                     selected_track_missing=not bool(p['visual'][p['camera_ids'].index(current)][-1]),
                     rhythm_intervention=True,rhythm_review=self.last_block!=(current,target))
            self.counts['held_ticks']+=1
            self.counts[block]+=1
            self.counts['held_episodes']+=int(r['rhythm_review'])
        self.last_block=(current,target) if block else None
        # Surface long unsupported shots; no speculative cut to another face.
        if (current==self.wide or current is None or current not in r['eligible_video']
                or r['scene_states'][current]!='occupied' or (current in fresh and scores[current]>=0)):
            self.unsupported_since=None
            self.flagged_hold=False
        elif self.unsupported_since is None:
            self.unsupported_since=t
        elif t-self.unsupported_since>=4. and not self.flagged_hold and current==r['selected_camera']:
            self.flagged_hold=True
            r['unsupported_hold']=True
            self.counts['unsupported_holds']+=1
        r['reaction_cue']=self._cue(p,r,motion,scores,fresh,positive_s,overlap)
        if r['reaction_cue']:
            self.counts[r['reaction_cue']['kind']]+=1
        self.counts['review_cues']+=int(r['reaction_cue'] is not None)
        return r
