"""Independent offline candidate, never a production suggestion, correction source or edit export."""
from collections import Counter

from .decision_v2 import MAX_VIDEO_AGE
from .fusion_v2 import protection


class SimulatedEdit:
    """Review-only decisions. A rejected proposal is never replaced by a different destination."""
    def __init__(self,approved=(),wide=None,period=.5):
        self.approved = set(approved)
        self.wide = wide
        self.period = period
        self.shot = None
        self.used = False

    def apply(self,p,r,score):
        pgm,selected = p['current_program'],r['selected_camera']
        shot = p['generation'],pgm,round(p['event_time_s']-p['held_seconds'],5)
        if self.shot!=shot:
            self.shot,self.used = shot,False
        view = score.get('view')
        if (self.used or score['status']!='review' or not score.get('confident')
                or score.get('stability')!='stable' or score.get('role')!='subject'
                or selected is None or view is None or pgm is None or view==selected
                or r['reason']!='learned_suggestion' or protection(p,r,view)):
            return
        if self.approved and (not {view,pgm,selected}<=self.approved or self.wide in (view,pgm,selected)
                or any(c not in r['eligible_video'] or r['scene_states'].get(c)!='occupied'
                       for c in (view,pgm,selected)) or r.get('activity_candidate') is not None):
            return
        if view==pgm:
            if (self.period>.5 or p['held_seconds']>=30. or r['positive_support_s']>=1.5
                    or r['rhythm_score'] is None or r['rhythm_score']>=1.25):
                return
            reason = 'simulation_confidence_hold'
        else:
            # Only a stable, confirmed speaker can end an ordinary hold. Never redirect a cut.
            if (not self.approved or selected!=pgm or r['rhythm_score'] is None or r['rhythm_score']<0
                    or r['rhythm_margin'] is None or r['rhythm_margin']<.75):
                return
            reason = 'simulation_subject_handoff'
        frame = r['scene_observations'][view]['frame_s']
        if not 0<=r['decision_time_s']-frame<MAX_VIDEO_AGE:
            return
        self.used = True
        r.update(selected_camera=view,reason=reason,execute_allowed=False,production_approved=False,
                 selected_track_missing=False,valid_until_s=min(r['decision_time_s']+.5,frame+MAX_VIDEO_AGE))


class DirectorTrial:
    """Replay the same observations with independent actor, protections, memories and PGM."""
    def __init__(self,checkpoint,min_hold,plan,manifest,activity,narrative,hz):
        from .activity_v2 import ActivityReview
        from .fusion_v2 import FusionAudit
        from .narrative_v2 import NarrativeReview
        from .policy_runtime_v2 import StreamingDirector
        from .rhythm_v2 import optional_rhythm
        from .scene_guard_v2 import GuardedDirector
        joint = narrative.fusion
        self.fusion = FusionAudit(joint.path,narrative.info['language'],joint.approved,manifest)
        if self.fusion.sha!=joint.sha or not self.fusion.info['director']:
            raise ValueError('Unmatched director for isolated replay')
        actor = StreamingDirector(checkpoint,min_hold)
        self.guard = GuardedDirector(actor,plan)
        self.timing = optional_rhythm(True,actor,plan)
        self.activity = ActivityReview(activity.review.model,narrative.ids,activity.review.approved)
        self.story = NarrativeReview(narrative.review.model,narrative.review.roles.tolist(),
                                     narrative.ids,narrative.review.approved)
        self.edit = SimulatedEdit(joint.approved,plan.safe_wide,1./hz)
        self.duration = manifest['duration_s']
        self.program = manifest['initial_program']
        self.previous,self.last_cut = None,0.
        self.stats = Counter()

    def step(self,packet,scene,motion,sample,speech,pictures):
        t = packet['event_time_s']
        p = dict(packet,current_program=self.program,held_seconds=t-self.last_cut)
        r = self.guard.step(p,scene)
        self.timing.apply(p,r,motion)
        self.activity.apply(p,r,sample)
        self.story.apply(p,r,sample,*speech,duration=self.duration)
        score = self.fusion.score(p,r,self.story.evidence,pictures,self.duration)
        self.edit.apply(p,r,score)
        choice = r['selected_camera']
        cut = choice is not None and choice!=self.program
        intervention = r['reason'] in ('simulation_confidence_hold','simulation_subject_handoff')
        if cut and choice not in r['eligible_video']:
            raise ValueError('Invalid simulated destination')
        self.stats.update(ticks=1,manual=int(choice is None),interventions=int(intervention),
                          cuts=int(cut),unsafe=int(cut and r['scene_states'][choice]!='occupied'),
                          rapid_returns=int(cut and choice==self.previous and t-self.last_cut<=3.))
        if cut:
            self.previous,self.program,self.last_cut = self.program,choice,t
        return dict(pgm=p['current_program'],choice=choice,reason=r['reason'],intervention=intervention,
                    execute_allowed=False,production_approved=False)

    def compare(self,reference,trial,accepted=None):
        # Labels are attached only after both independent actors have finished the tick.
        if accepted is None:
            self.stats['changed'] += int(reference!=trial)
        elif accepted:
            self.stats.update(labelled=1,reference_hits=int(reference in accepted),trial_hits=int(trial in accepted))

    def report(self,rapid,manual):
        c = self.stats
        if not c['interventions'] and c['changed']:
            raise ValueError('Unmatched director replay before intervention')
        blockers = [name for name,failed in (
            ('no_eligible_intervention',not c['interventions']),('no_reviewed_labels',not c['labelled']),
            ('no_paired_gain',c['trial_hits']<=c['reference_hits']),('unsafe_cut',c['unsafe']),
            ('rapid_returns',c['rapid_returns']>rapid),('manual',c['manual']>manual)) if failed]
        return dict(stats=dict(c),blockers=blockers,audit=self.fusion.report(),
                    offline_only=True,production_approved=False,execute_allowed=False)
