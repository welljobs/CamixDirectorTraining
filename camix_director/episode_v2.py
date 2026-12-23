"""Causal P4.3 episode summaries. No text, identity, cut trajectory or labels."""
from collections import deque
import math

import numpy as np

from .action_tracks_v2 import FIELDS
from .narrative_model_v2 import SIZE
from .narrative_speech_v2 import HOP, LATENCY, PROMPTS, SPEECH, WINDOW
from .shared_asd_v2 import FIELDS as ASD

AGES = (6.,18.,45.,90.)
EVENTS = ('question','reply_candidate','show','detail_candidate','topic')
VISUAL = ('primary','extra','continuity','motion','prop')
LOCAL = tuple(FIELDS.index(k) for k in VISUAL) + tuple(
    len(FIELDS)+ASD.index(k) for k in ('av_recent','av_window','present'))
# One occupancy bit, camera-local evidence, then global semantic event pulses.
BIN = 1+len(LOCAL)+len(EVENTS)
WIDTH = SIZE+len(AGES)*BIN


class EpisodeMemory:
    """Use at most one sample per two seconds and one vote per published speech window.

    Camera-local context must not follow a person between slots or through a lost
    feed. Global cues can survive camera cuts. An event association is a review
    hint, not a claim about a person's identity or a transcript.
    """
    def __init__(self):
        self.last = self.since = None
        self.window = self.topic = -math.inf
        self.question = self.show = None
        self.samples = deque(maxlen=int(AGES[-1]/HOP)+1)
        self.events = deque(maxlen=int(AGES[-1]/HOP)+1)

    def _visual(self,t,state,valid):
        # A stationary laptop or cup is not an observed demonstration. For an
        # object-only onset require a full earlier window of absence, followed
        # by presence in two separate samples. Slot changes break the chain.
        extra = (state[:,FIELDS.index('extra')]>=.45)&(state[:,FIELDS.index('continuity')]>=.5)
        prop = state[:,FIELDS.index('prop')]>=.5
        onset = np.zeros_like(valid)
        earlier = [(s,v[:,VISUAL.index('prop')]) for s,v in self.samples if t-s>=HOP]
        count = int(WINDOW/HOP)
        if len(earlier)>=count+1:
            start = earlier[-count-1][0]
            absent = np.stack([v for _,v in earlier[-count-1:-1]]).max(0)<.5
            onset = (self.since<start)&absent&(earlier[-1][1]>=.5)&prop
        return np.stack((valid&extra,valid&onset)),np.stack((valid&extra,valid&prop))

    def _observe(self,t,state,valid,cue,end):
        if self.question and t-self.question[0]>30.:
            self.question = None
        if self.show and t-self.show[0]>45.:
            self.show = None
        if not cue[0] or end==self.window:
            return None,None
        if not math.isfinite(end) or end<4. or end<self.window or end+LATENCY>t+1e-6:
            raise ValueError('Reversed or invalid episode speech window')
        self.window = end
        scores = dict(zip(SPEECH,cue))
        kind = max(PROMPTS,key=scores.get)
        if scores[kind]<.30:
            return None,None
        if kind=='transition':
            self.question = self.show = None
            if scores['context_known'] and scores['topic_distance']>=.70 and t-self.topic>=12.:
                self.topic = t
                self.samples.clear()
                self.events.clear()
                return 'topic',None
        elif kind=='question':
            self.show = None
            # Collapse consecutive overlapping question windows into one episode.
            new = not self.question or end-self.question[1]>=WINDOW
            self.question = t,end
            if new:
                return 'question',None
        elif kind=='response':
            self.show = None
            if self.question and end-self.question[1]>=WINDOW:
                anchor = self.question[1]
                self.question = None
                return 'reply_candidate',anchor
        elif kind in ('show','detail'):
            # Require fresh visual support as well as language. This does not
            # identify an object, and no camera is inferred from the prompt.
            onset,present = self._visual(t,state,valid)
            if kind=='show' and onset.any():
                self.question = None
                new = not self.show or not (self.show[2]&onset).any()
                self.show = t,end,onset
                if new:
                    return 'show',None
            elif kind=='detail' and self.show and end-self.show[1]>=WINDOW:
                if (self.show[2]&present).any():
                    anchor = self.show[1]
                    self.show = None
                    return 'detail_candidate',anchor
        return None,None

    def step(self,t,state,valid,cue,end):
        if (not math.isfinite(t) or state.shape!=(len(valid),SIZE) or valid.dtype!=np.bool_
                or cue.shape!=(len(SPEECH),) or not np.isfinite(cue).all()
                or not np.isfinite(state).all()):
            raise ValueError('Invalid episode evidence')
        if self.last is not None:
            if t<=self.last or self.since.shape!=valid.shape:
                raise ValueError('Reversed episode clock or changed camera slots')
            if t-self.last>1.01:
                self.__init__()
        if self.since is None:
            self.since = np.full(len(valid),-np.inf)
        self.last = t
        self.since[~valid] = t
        if self.show:
            stamp,window,slots = self.show
            available = slots&valid
            self.show = (stamp,window,available) if available.any() else None
        event,anchor = self._observe(t,state,valid,cue,end)
        if event:
            self.events.append((t,EVENTS.index(event)))
        for history in (self.samples,self.events):
            while history and t-history[0][0]>AGES[-1]:
                history.popleft()
        # Only past samples enter the additional bank. The current tick
        # already has its own unpooled short-context features.
        bank = np.zeros((len(valid),len(AGES),BIN),np.float32)
        if self.samples:
            times = np.array([s for s,_ in self.samples])
            values = np.stack([v for _,v in self.samples])
            bins = np.searchsorted(AGES,t-times)
            active = times[:,None]>self.since[None,:]
            for k in range(len(AGES)):
                used = (bins==k)[:,None]&active
                counts = used.sum(0)
                bank[:,k,0] = counts>0
                bank[:,k,1:1+len(LOCAL)] = (values*used[:,:,None]).sum(0)/counts.clip(min=1)[:,None]
        for stamp,i in self.events:
            bank[:,np.searchsorted(AGES,t-stamp),1+len(LOCAL)+i] = 1.
        bank[~valid] = 0.
        if self.samples and int(t/HOP)==int(self.samples[-1][0]/HOP):
            self.samples.pop()
        self.samples.append((t,state[:,LOCAL].copy()))
        info = dict(episode_event=event,episode_anchor_s=anchor,
                    episode_span_s=round(t-self.samples[0][0],3),
                    question_pending=self.question is not None,show_pending=self.show is not None)
        return np.concatenate((state,bank.reshape(len(valid),-1)),1),info
