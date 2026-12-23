"""Opt-in offline V2 activity alternative, never a mixer action or a speaker claim."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .action_tracks_v2 import ActionTracks
from .activity_model_v2 import ActivityHistory,load_head
from .contracts_v2 import strings
from .decision_v2 import MAX_VIDEO_AGE
from .storage import digest_file


def check_cameras(cameras,ids=None):
    if not isinstance(cameras,list) or not 1<=len(cameras)<=16:
        raise ValueError('Explicit activity camera approval list required')
    strings(cameras,'activity camera',set(ids) if ids else None,nonempty=True)
    return list(cameras)


class ActivityReview:
    """Only amend an ordinary hold in the explicitly requested alternative rough cut."""
    def __init__(self,model,ids,approved,control='learned'):
        self.model=model
        self.ids=list(ids)
        self.approved=check_cameras(approved,self.ids)
        self.control=control
        self.counts=Counter()
        self.reset()

    def reset(self):
        self.last=self.candidate=self.generation=self.since=None
        self.last_frame=self.first_frame=None
        self.insert=self.source=self.gone=None
        self.history=ActivityHistory()

    @torch.inference_mode()
    def score(self,t,features,valid):
        x=self.history.step(t,features,valid)
        if self.control=='second_person':
            return features[:,3]*valid
        if self.control=='local_only':
            # Counterfactual removal of other views, not independent retraining.
            local=x.copy().reshape(len(x),2,-1)
            local[:,:,11:]=0
            z=torch.from_numpy(local.reshape(len(x),1,-1))
            m=torch.from_numpy(valid[:,None])
            return self.model(z,m).sigmoid().numpy()[:,0]
        return self.model(torch.from_numpy(x),torch.from_numpy(valid)).sigmoid().numpy()

    def apply(self,p,r,observation):
        t=p['event_time_s']
        if self.ids!=list(p['camera_ids']):
            raise ValueError('Activity cameras changed')
        if (p['generation']!=self.generation or r['reset_reason'] or
                (self.last is not None and not 0<t-self.last<=1.01)):
            self.reset()
        pgm=p['current_program']
        r.update(pre_activity_camera=r['selected_camera'],pre_activity_reason=r['reason'],
                 activity_scores={},activity_candidate=None,activity_link=None,
                 activity_source=None,activity_return_ready=False,
                 activity_intervention=False,activity_return_review=None,execute_allowed=False,production_approved=False)
        self.counts['ticks']+=1
        if r['selected_camera'] is None or r['reason']=='operator_override':
            self.reset()
            return r
        self.generation=p['generation']
        self.last=t
        x,valid,links=observation
        ok=np.array([c in r['eligible_video'] and r['scene_states'][c]!='unusable' for c in self.ids])
        scores=self.score(t,x,valid & ok)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite activity scores')
        r['activity_scores']={c:round(float(scores[i]),5) for i,c in enumerate(self.ids) if valid[i] and ok[i]}
        ranked=sorted(r['activity_scores'],key=r['activity_scores'].get,reverse=True)
        top=ranked[0] if ranked else None
        # The observed PGM, not the suggestion, must confirm a cutaway. Never chain
        # inserts across subjects or override a speaker/scene decision to return.
        permitted=(r['selected_camera']==pgm and r['scene_states'].get(pgm)=='occupied'
                   and pgm in r['eligible_video'] and not r['scene_intervention'] and not r['rhythm_intervention']
                   and r['reason'] in ('learned_suggestion','shared_speaker_unconfirmed')
                   and not r['possible_overlap'] and not r['voice_tail']
                   and (r['rhythm_score'] is None or r['rhythm_score']<0)
                   and p['held_seconds']>3. and p['held_seconds']>=r['dynamic_hold_s'])
        if self.insert is not None:
            if pgm!=self.insert:
                self.insert=self.source=self.gone=None
            else:
                # Commit departures on PGM feedback, not on a proposal that
                # may still be deferred downstream. Don't queue absence votes.
                j=self.ids.index(self.source)
                r['activity_source']=self.source
                r['activity_return_ready']=bool(self.source in self.approved and valid[j] and ok[j]
                        and r['scene_states'][self.source]=='occupied' and p['visual'][j][-1])
                if r['selected_camera']!=pgm:
                    self.gone=self.candidate=None
                    return r
                # An EMA can remain high after the visitor has left. Confirm departure
                # on fresh frames and only return to an approved, still visible subject.
                k=self.ids.index(pgm)
                if not valid[k] or not ok[k] or x[k,3]>0:
                    self.gone=None
                else:
                    frame=r['scene_observations'][pgm]['frame_s']
                    if self.gone is None or frame<=self.gone[2] or frame-self.gone[2]>1.01:
                        self.gone=(t,frame,frame)
                    else:
                        self.gone=(*self.gone[:2],frame)
                    if t-self.gone[0]>=1.5 and frame-self.gone[1]>=1.45:
                        if self.source not in self.approved or t-self.gone[0]>4.:
                            # Do not queue a stale return if the shot becomes available much later.
                            r['activity_return_review']=self.source
                            self.counts['manual_returns']+=1
                            self.insert=self.source=self.gone=self.candidate=None
                        elif permitted and r['activity_return_ready']:
                            self._cut(p,r,self.source,'activity_review_return')
                            self.gone=self.candidate=None
                return r
        # Never redirect a rejected top view to an unrelated second-best camera.
        if (top not in self.approved or r['scene_states'].get(top)!='occupied'
                or r['activity_scores'][top]<.65
                or (len(ranked)>1 and r['activity_scores'][top]-r['activity_scores'][ranked[1]]<.15)):
            self.candidate=None
            return r
        frame=r['scene_observations'][top]['frame_s']
        if self.candidate!=top or not 0<frame-self.last_frame<=1.01:
            self.candidate,self.since,self.first_frame=top,t,frame
        self.last_frame=frame
        if t-self.since<1.-1e-6 or frame-self.first_frame<.95:
            return r
        r.update(activity_candidate=top,activity_link=links.get(top))
        self.counts['stable_ticks']+=1
        # P0 safety, P1 confirmations, on-air speech and an actual proposed change all win.
        if top==pgm or not permitted:
            return r
        if x[self.ids.index(top),3]<=0:
            self.counts['blocked_no_current_visitor']+=1
            return r
        self.insert,self.source,self.gone=top,pgm,None
        self.candidate=None
        self._cut(p,r,top,'activity_review_cut')
        return r

    def _cut(self,p,r,camera,reason):
        frame=r['scene_observations'][camera]['frame_s']
        r.update(reason=reason,selected_camera=camera,activity_intervention=True,
                 selected_track_missing=not bool(p['visual'][self.ids.index(camera)][-1]),
                 valid_until_s=min(r['decision_time_s']+.5,frame+MAX_VIDEO_AGE))
        self.counts['alternative_cuts']+=1
        self.counts[reason]+=1


class ActivityReplay:
    def __init__(self,root,manifest,checkpoint,approved,detector):
        from .action_probe_v2 import ActionProbe
        self.probe=ActionProbe(root,detector)
        ids=[c['id'] for c in manifest['cameras']]
        sha=digest_file(Path(checkpoint))
        model,meta=load_head(checkpoint)
        if digest_file(Path(checkpoint))!=sha:
            raise ValueError('Activity checkpoint changed')
        if meta['qualification']=='synthetic_smoke_only' and manifest['source']!='synthetic':
            raise ValueError('Synthetic activity smoke model cannot drive real replay')
        seen=any(c['video_sha256'] in meta['training_media'] for c in manifest['cameras'])
        if seen and manifest['split']!='train':
            raise ValueError('Activity training video in validation or test')
        self.tracks=ActionTracks(ids)
        self.review=ActivityReview(model,ids,approved)
        self.spec=dict(checkpoint_sha256=sha,code=digest_file(Path(__file__)),approved=approved,
                       qualification=meta['qualification'],training_media_overlap=seen,
                       offline_only=True,execute_allowed=False)

    def report(self):
        return dict(self.spec,counts=dict(self.review.counts))


class EventCoverage:
    """Score time, not just whether an event was touched once. Not used by the model."""
    def __init__(self,events):
        from .prepare_v2 import IntervalCursor
        self.events=events
        self.cursor=IntervalCursor(events)
        self.rows={e['id']:dict(ticks=0,available=0,hits=0,first_hit_s=None) for e in events}

    def add(self,t,selected,available):
        for event in self.cursor.at(t):
            row=self.rows[event['id']]
            row['ticks']+=1
            visible=set(event['visible_cameras']).intersection(available)
            row['available']+=int(bool(visible))
            if selected in visible:
                row['hits']+=1
                if row['first_hit_s'] is None:
                    row['first_hit_s']=t-event['start_s']

    def report(self):
        num=den=0.
        for e in self.events:
            if e['visible_cameras']:
                r=self.rows[e['id']]
                num+=r['hits']*e['importance']
                den+=r['ticks']*e['importance']
        return dict(weighted_tick_rate=num/den if den else None,by_event=self.rows)
