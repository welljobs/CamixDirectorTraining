"""Optional offline interview safety layer. Never relabel an unapproved camera as a wide."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import threading

from .contracts_v2 import fingerprint,number,object_fields,text
from .decision_v2 import MAX_VIDEO_AGE
from .scene_probe_v2 import FORMAT,QUALITY,identity
from .storage import digest_file

VERSION='interview_scene_guard_v1'
ABSENCE_S=1.5
RECOVERY_S=.5
FALLBACK=('scene_safe_wide','scene_approved_cover')
MANUAL='manual_intervention_scene'


@dataclass(frozen=True)
class ScenePlan:
    safe_wide: str | None = None
    covers: tuple[str,...] = ()

    def __post_init__(self):
        if not isinstance(self.covers,(list,tuple)) or len(self.covers)>16:
            raise ValueError('Expected ordered approved cover IDs')
        object.__setattr__(self,'covers',tuple(self.covers))
        ids=list(self.covers)
        if self.safe_wide is not None:
            ids.append(self.safe_wide)
        for cid in ids:
            text(cid,'approved scene camera',100)
        if len(set(ids))!=len(ids):
            raise ValueError('Duplicate approved scene camera')

    def check(self,ids):
        if not set(self.covers).issubset(ids) or (self.safe_wide is not None and self.safe_wide not in ids):
            raise ValueError('Unknown approved scene camera')

    def specification(self):
        return dict(version=VERSION,safe_wide=self.safe_wide,covers=list(self.covers),
                    code=digest_file(Path(__file__)),probe_id=fingerprint(identity()),
                    absence_s=ABSENCE_S,recovery_s=RECOVERY_S,offline_only=True)


def validate_scene(packet,scene):
    """Bind each independent observation to the policy video frame, not arrival time alone."""
    object_fields(scene,('format','cameras'),('format','cameras'))
    ids=packet['camera_ids']
    if (scene['format']!=FORMAT or not isinstance(scene['cameras'],dict)
            or set(scene['cameras'])!=set(ids) or len(set(ids))!=len(ids)):
        raise ValueError('Scene camera identity mismatch')
    cutoff=number(packet['event_time_s'],'event')+number(packet['clock']['delay_s'],'delay',0,30)
    for key in ('video_mask','video_end_s','video_available_s'):
        if len(packet[key])!=len(ids):
            raise ValueError('Scene packet length mismatch')
    for i,cid in enumerate(ids):
        item=scene['cameras'][cid]
        fields=('quality','frame_s','available_s','face','person')
        object_fields(item,fields,fields)
        q=item['quality']
        for k in ('face','person'):
            number(item[k],k,0,1)
        if q not in QUALITY or (q!='ok' and (item['face'] or item['person'])):
            raise ValueError('Invalid scene quality or confidence')
        end=number(item['frame_s'],'scene frame',-1,86430)
        ready=number(item['available_s'],'scene availability',-1,86430)
        if not packet['video_mask'][i]:
            if q!='missing' or end!=-1 or ready!=-1:
                raise ValueError('Scene observation without video')
        elif (q=='missing' or end<0 or end>ready+1e-6 or ready>cutoff+1e-6
              or abs(end-packet['video_end_s'][i])>1e-6
              or abs(ready-packet['video_available_s'][i])>1e-6):
            raise ValueError('Future or mismatched scene frame')


@dataclass
class _History:
    last: float | None = None
    since: float = 0.
    signal: str = ''
    count: int = 0
    blocked: bool = False
    occupied: bool = False

    def update(self,item,eligible,track,now):
        q=item['quality']
        end=item['frame_s']
        if not eligible or q in ('missing','black','white','low_detail') or now-end>=MAX_VIDEO_AGE:
            self.last=None
            self.blocked=True
            return 'unusable'
        # A missed face alone can be a turned head or silent soundtrack.
        if item['person']>=.6 or item['face']>=.8:
            signal='positive'
        elif item['person']<.2 and item['face']<.5 and not track:
            signal='negative'
        else:
            signal='uncertain'
        if self.last is not None and (end-self.last>1.01 or end<self.last):
            self.last=None
            self.blocked=True
            self.occupied=False
        if self.last is None or self.signal!=signal:
            self.since=end
            self.count=0
        if self.last!=end or not self.count:
            self.count+=1
        self.last,self.signal=end,signal
        if signal=='positive' and self.count>=2 and end-self.since>=RECOVERY_S-1e-6:
            self.blocked=False
            self.occupied=True
            return 'occupied'
        if signal=='negative' and self.count>=3 and end-self.since>=ABSENCE_S-1e-6:
            self.blocked=True
            return 'likely_departed' if self.occupied else 'likely_empty'
        return 'recovering' if self.blocked else 'uncertain'


class SceneGuard:
    """Apply only after source-health and speaker guards. Actual PGM is caller-owned."""
    def __init__(self,plan):
        self.plan=plan
        self.generation=None
        self.history={}
        self.ids=None

    def apply(self,packet,scene,result):
        ids=packet['camera_ids']
        current=packet['current_program']
        chosen=result['selected_camera']
        now=result['decision_time_s']
        if result['reset_reason'] or self.generation!=packet['generation']:
            self.history={}
            self.ids=tuple(ids)
            self.recovery_camera=None
            self.generation=packet['generation']
        if tuple(ids)!=self.ids:
            raise ValueError('Scene slots changed without new generation')
        available=result['eligible_video']
        states={}
        for i,cid in enumerate(ids):
            h=self.history.setdefault(cid,_History())
            states[cid]=h.update(scene['cameras'][cid],cid in available,
                                 bool(packet['visual'][i][-1]),now)
        result.update(scene_version=VERSION,scene_states=states,scene_observations=scene['cameras'],
                      pre_guard_camera=chosen,
                      pre_guard_reason=result['reason'],scene_intervention=False)
        if result['reason']=='operator_override':
            self.history.clear()
            self.recovery_camera=None
            return result
        if current!=self.recovery_camera:
            self.recovery_camera=None
        unsafe=current not in available or self.history[current].blocked
        reason=result['reason']
        approved=self.plan.safe_wide
        if unsafe:
            # Never keep an arbitrary model signal fallback or invent an approval.
            if approved is not None and states[approved]=='occupied':
                chosen,reason=approved,'scene_safe_wide'
            elif (reason=='learned_suggestion' and chosen!=current and states.get(chosen)=='occupied'):
                pass
            else:
                # For an explicitly allowed emergency close-up require BOTH a visible
                # face and a body now. This is coverage, not a speaking claim.
                chosen=next((cid for cid in self.plan.covers if states[cid]=='occupied'
                             and scene['cameras'][cid]['face']>=.8
                             and scene['cameras'][cid]['person']>=.6),None)
                reason='scene_approved_cover' if chosen else MANUAL if available else 'manual_intervention_no_video'
        elif chosen!=current and states.get(chosen)!='occupied':
            chosen,reason=current,'scene_target_blocked'
        elif chosen!=current and current==self.recovery_camera and packet['held_seconds']<2.:
            chosen,reason=current,'scene_recovery_hold'
        if reason in FALLBACK:
            self.recovery_camera=chosen
        expires=None
        if chosen is not None:
            expires=min(now+.5,scene['cameras'][chosen]['frame_s']+MAX_VIDEO_AGE)
        result.update(selected_camera=chosen,reason=reason,valid_until_s=expires,
                      selected_track_missing=bool(chosen and not packet['visual'][ids.index(chosen)][-1]),
                      scene_intervention=reason!=result['pre_guard_reason'],execute_allowed=False,production_approved=False)
        return result


class GuardedDirector:
    """Paired interface: validate both inputs before advancing the underlying actor."""
    def __init__(self,actor,plan):
        if not actor.model.config.shared_mix or not isinstance(plan,ScenePlan):
            raise ValueError('Scene protection requires a shared-mix interview policy and plan')
        self.actor=actor
        self.guard=SceneGuard(plan)
        self.lock=threading.Lock()

    def step(self,packet,scene,*,operator_override=False):
        with self.lock:
            if self.guard.generation is not None and self.guard.generation!=packet['generation']:
                raise ValueError('Re-confirm scene roles in a new director for a new generation')
            self.guard.plan.check(packet['camera_ids'])
            validate_scene(packet,scene)
            result=self.actor.step(packet,operator_override=operator_override)
            return self.guard.apply(packet,scene,result)


class SceneStats:
    def __init__(self):
        self.counts=Counter()

    def add(self,result):
        states=result['scene_states']
        c=self.counts
        c['ticks']+=1
        c['interventions']+=result['scene_intervention']
        c['manual_ticks']+=result['reason']==MANUAL
        c['wide_fallbacks']+=result['reason']=='scene_safe_wide'
        c['cover_fallbacks']+=result['reason']=='scene_approved_cover'
        c['blocked_targets']+=result['reason']=='scene_target_blocked'
        c['likely_vacant_camera_ticks']+=sum(v in ('likely_empty','likely_departed') for v in states.values())
        c['person_without_track_ticks']+=bool(result['selected_track_missing']
                                                and states.get(result['selected_camera'])=='occupied'
                                                and result['scene_observations'][result['selected_camera']]['person']>=.6)
        c['unresolved_ticks']+=result['selected_camera'] is None
