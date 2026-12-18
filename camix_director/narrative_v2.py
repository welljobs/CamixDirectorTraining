"""Optional offline continuity edit. Delay a weak interruption; never choose a new destination."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .decision_v2 import MAX_VIDEO_AGE
from .narrative_model_v2 import StoryMemory, ROLES, ablate, load_head
from .narrative_speech_v2 import HOP, LATENCY, SPEECH, PROMPTS, SpeechClock, SpeechProbe
from .shared_asd_v2 import WIDTH
from .storage import digest_file


class NarrativeReview:
    def __init__(self,model,roles,ids,approved,mode='full'):
        self.model = model
        self.roles = torch.tensor(roles,dtype=torch.bool)
        self.ids = list(ids)
        self.approved = set(approved)
        self.mode = mode
        self.counts = Counter()
        self.reset()

    def reset(self):
        self.last = self.generation = self.program = self.first_block = None
        self.memory = StoryMemory()
        self.last_frame = {}
        self.last_window = self.last_topic = self.question = self.demonstration = -float('inf')

    def language(self,t,cue,end,record):
        if not cue[0]:
            return False
        self.counts['speech_ticks'] += 1
        signals = dict(zip(SPEECH,cue.tolist()))
        kind = max(PROMPTS,key=signals.get)
        record.update(speech_end_s=end,content=kind if signals[kind]>=.30 else 'uncertain',
                      topic_distance=round(signals['topic_distance'],4) if signals['context_known'] else None)
        if end>self.last_window:
            self.last_window = end
            self.counts['speech_windows'] += 1
            if record['content']=='question':
                self.question = end
            if (signals['context_known'] and signals['topic_distance']>=.70 and
                    record['content']=='transition' and t-self.last_topic>=12.):
                self.last_topic = t
                record['topic_review'] = True
                self.counts['topic_reviews'] += 1
            if record['content'] in ('show','detail'):
                self.demonstration = end
            if record['content'] in ('transition','question','response'):
                self.demonstration = -float('inf')
        return t-self.demonstration<=6.

    @torch.inference_mode()
    def predict(self,x,valid):
        mode = self.mode if self.mode not in ('visual_only','rule') else 'no_language'
        data = ablate(torch.from_numpy(x),mode)
        logits = self.model(data,torch.from_numpy(valid),self.roles).flatten()
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite narrative score')
        prob = logits.softmax(0)
        k = int(prob.argmax())
        return self.ids[k//len(ROLES)],ROLES[k%len(ROLES)],float(prob[k])

    def apply(self,p,r,sample,cue,end,lag=0.):
        if self.ids!=list(p['camera_ids']):
            raise ValueError('Narrative camera order changed')
        t,now = p['event_time_s'],r['decision_time_s']
        pgm,target = p['current_program'],r['selected_camera']
        if (p['generation']!=self.generation or r['reset_reason'] or
                (self.last is not None and not 0<t-self.last<=1.01)):
            self.reset()
        record = dict(before=target,held=False,role=None,view=None,score=None,content=None,
                      topic_review=False,reaction_review=None,speech_end_s=None)
        r.update(narrative=record,execute_allowed=False,production_approved=False)
        self.counts['ticks'] += 1
        if target is None or r['reason']=='operator_override':
            self.reset()
            return
        if pgm!=self.program:
            self.first_block = None
        self.last,self.generation,self.program = t,p['generation'],pgm
        if (not np.isfinite(end) or not np.isfinite(cue).all() or cue.shape!=(len(SPEECH),)
                or (cue[0] and (end<4. or not -1e-6<=now-end-lag-LATENCY<HOP))):
            raise ValueError('Stale or unpublished narrative speech')
        if self.mode in ('no_language','visual_only','rule') or not r['eligible_audio']:
            cue = np.zeros_like(cue)
        relevant = self.language(now,cue,end,record)
        body,mask,_ = sample
        frames = {c:r['scene_observations'][c]['frame_s'] for c in self.ids
                  if c in r['eligible_video'] and r['scene_states'][c]=='occupied'}
        valid = mask & np.array([c in frames and 0<=now-frames[c]<=MAX_VIDEO_AGE
                                 and frames[c]>self.last_frame.get(c,-1.) for c in self.ids])
        self.last_frame.update(frames)
        asd = np.asarray(p['visual'],np.float32)[:,-WIDTH:].copy()
        for i,c in enumerate(self.ids):
            if c not in r['eligible_audio']:
                asd[i] = 0
        state = self.memory.step(t,body,asd,cue,valid)
        if not valid.any():
            return
        best,role,score = self.predict(state,valid)
        record.update(role=role,view=best,score=round(score,5))
        self.counts['intent_'+role] += 1
        # A listener turning their head after a question is a review hint, not a TAKE.
        reaction = r['reaction_cue']
        if (reaction and reaction['kind']=='possible_head_response' and now-self.question<=6.
                and reaction['camera'] in self.approved and reaction['camera'] in frames):
            record['reaction_review'] = reaction['camera']
            self.counts['reaction_reviews'] += 1
        if (pgm not in self.approved or target==pgm or r['reason']!='learned_suggestion'
                or r['scene_intervention'] or r['rhythm_intervention'] or r['clean_handoff']
                or r['possible_overlap'] or r['rhythm_leader']!=target or r['rhythm_score'] is None
                or r['rhythm_score']>=1.25 or r['positive_support_s']>=1.5
                or pgm not in r['eligible_audio'] or target not in r['eligible_audio']
                or p['held_seconds']<r['dynamic_hold_s'] or p['held_seconds']>=30.
                or (self.first_block is not None and t-self.first_block>=2.)):
            return
        i,j = self.ids.index(pgm),self.ids.index(target)
        if (not valid[i] or not valid[j] or body[i,3]<.45 or body[i,6]<.5
                or now>=frames[pgm]+MAX_VIDEO_AGE):
            return
        if self.mode not in ('visual_only','rule') and not relevant:
            return
        if self.mode!='rule' and (best!=pgm or role not in ('action','detail') or score<.60):
            return
        if self.first_block is None:
            self.first_block = t
            self.counts['held_episodes'] += 1
        self.counts['held_ticks'] += 1
        record['held'] = True
        r.update(selected_camera=pgm,reason='narrative_hold',selected_track_missing=not bool(p['visual'][i][-1]),
                 valid_until_s=min(now+.5,frames[pgm]+MAX_VIDEO_AGE))


class NarrativeReplay:
    """Offline P4 review state, deliberately downstream from scene/rhythm/P2.

    Its detector frames are shared with P2 by the caller, but it owns a separate
    short-lived tracker because its story state must not change P2's choice.
    """
    def __init__(self,root,m,path,approved,detector=None):
        from .action_probe_v2 import ActionProbe
        from .action_tracks_v2 import ActionTracks
        self.path = Path(path)
        self.sha = digest_file(self.path)
        model,p = load_head(path)
        if p['qualification']=='synthetic_smoke_only' and m['source']!='synthetic':
            raise ValueError('Synthetic narrative head cannot drive real replay')
        media = {c[k] for c in m['cameras'] for k in ('video_sha256','audio_sha256') if c[k]}
        if m['split']!='train' and media.intersection(p['training_media']):
            raise ValueError('Narrative training source in validation or test')
        self.ids = [c['id'] for c in m['cameras']]
        self.review = NarrativeReview(model,p['roles'],self.ids,approved)
        self.clock = SpeechClock(SpeechProbe(root,p['spec']['language']),m['cameras'])
        self.probe = ActionProbe(root,detector)
        self.tracks = ActionTracks(self.ids)
        self.duration = m['duration_s']
        self.info = dict(qualification=p['qualification'],language=p['spec']['language'],
                         learned_roles=[k for k,v in zip(ROLES,p['roles']) if v],checkpoint_sha256=self.sha,
                         code=digest_file(Path(__file__)),professional_evidence=False,offline_only=True,
                         execute_allowed=False,production_approved=False)

    def apply(self,p,r,sample,stop_file):
        cue,end = self.clock.step(r['decision_time_s'],self.duration,p['audio_end_s'][0],
                                  bool(p['audio_mask'][0]) and bool(r['eligible_audio']),stop_file)
        self.review.apply(p,r,sample,cue,end,self.clock.lag)

    def sample(self,t,block):
        return self.tracks.step(t,block)

    def report(self):
        if digest_file(self.path)!=self.sha:
            raise ValueError('Narrative checkpoint changed')
        return dict(self.info,counts=dict(self.review.counts))
