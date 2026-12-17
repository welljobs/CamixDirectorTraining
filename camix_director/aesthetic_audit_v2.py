"""Read-only post-decision shot review. No suggestions, interventions or gap filling."""
from collections import Counter
from pathlib import Path

import numpy as np

from .aesthetic_model_v2 import load_head, vector
from .aesthetic_probe_v2 import AestheticProbe, FRAME, transition
from .cutlist_v2 import save_shots
from .storage import digest_file


def rounded(value):
    return None if value is None else round(float(value),5)


def review_flags(s, edge):
    """Cues to inspect, not labels or a policy. No-face is unknown, not 'bad'."""
    if not s['camera']:
        return ['manual_gap']
    flags = []
    if s['measured'] < s['ticks']:
        flags.append('missing_sample')
    if edge is not None:
        if not edge['geometry_known']:
            flags.append('unverified_geometry')
        elif edge['similar_framing']:
            flags.append('similar_framing')
        if edge['eye_delta']>.22:
            flags.append('eye_line_change')
        if edge['size_delta']>.25:
            flags.append('scale_change')
        if edge['light_delta']>.18:
            flags.append('brightness_change')
    if s['entry_reason']=='activity_review_cut':
        flags.append('check_activity_visibility')
    if s['measured']:
        if s['face_ticks'] < s['measured']/2:
            flags.append('limited_face_evidence')
        if s['highlight']>.40 or s['shadow']>.40:
            flags.append('check_exposure')
        if s['detail']<.22:
            flags.append('check_detail')
        if s['crop_ticks'] or s['overlap_ticks']:
            flags.append('check_face_boundary')
        if s['shift_ticks']:
            flags.append('background_motion')
        if s['face_ticks'] and s['look_room']<.3:
            flags.append('look_room')
    return flags


class ShotAudit:
    """Constant measurement state per shot. Source evidence resets at manual gaps."""
    def __init__(self,coef):
        self.coef = coef
        self.rows = []
        self.current = self.previous = self.last = None
        self.counts = Counter()
        self.total = 0.

    def add(self, t, camera, reason, sample):
        if self.last is not None and t<=self.last:
            raise ValueError('Non-increasing shot clock')
        self.last = t
        if camera is None:
            sample = None
        start = self.current is None or camera!=self.current['camera']
        if start:
            self.close(t)
            self.current = dict(event_in_s=t,camera=camera,entry_reason=reason,ticks=0,measured=0,
                                face_ticks=0,crop_ticks=0,overlap_ticks=0,shift_ticks=0)
            self.edge = transition(self.previous,sample) if self.previous is not None and camera else None
            self.values = Counter()
            self.score = 0.
            if self.edge and self.edge['cut']:
                self.counts['observed_cuts'] += 1
                self.counts['geometry_cuts'] += int(self.edge['geometry_known'])
        s = self.current
        s['ticks'] += 1
        self.counts['ticks'] += 1
        self.previous = sample
        if sample is None:
            self.counts['manual_ticks' if camera is None else 'missing_ticks'] += 1
            return
        x = vector(sample,self.edge if start and self.edge else transition(None,None))
        if not np.isfinite(x).all() or x.min()<0 or x.max()>1:
            raise ValueError('Invalid shot evidence')
        s['measured'] += 1
        self.counts['measured'] += 1
        s['face_ticks'] += int(sample['face_known'])
        s['crop_ticks'] += int(sample['edge_crop'])
        s['overlap_ticks'] += int(sample['face_overlap']>.08)
        s['shift_ticks'] += int(sample['background_shift']>.55)
        self.values.update(sample)
        utility = float(x@self.coef)
        self.score += utility
        self.total += utility

    def close(self, end):
        s = self.current
        if s is None:
            return
        if end<=s['event_in_s'] or len(self.rows)>=50001:
            raise ValueError('Invalid or excessive shot review')
        s['event_out_s'] = end
        n = s['measured']
        s['mean_score'] = rounded(self.score/n) if n else None
        for k in FRAME:
            denom = n
            if k in ('face_size','center_x','eye_line','face_top','edge_crop','face_overlap',
                     'secondary_face','turn','look_room','face_detail'):
                denom = s['face_ticks']
            if k in ('background_shift','mouth_change'):
                denom = self.values['motion_known' if k=='background_shift' else 'expression_known']
            s[k] = rounded(self.values[k]/denom) if denom else None
        for k in ('light_delta','size_delta','eye_delta','similar_framing'):
            known = self.edge and self.edge['cut' if k=='light_delta' else 'geometry_known']
            s[k] = rounded(self.edge[k]) if known else None
        s['review'] = '|'.join(review_flags(s,self.edge))
        self.rows.append(s)
        self.current = None

    def finish(self,duration):
        if self.last is None or duration<=self.last:
            raise ValueError('Incomplete shot review')
        self.close(duration)
        complete = self.counts['ticks']==self.counts['measured']
        return dict(ticks=self.counts['ticks'],measured=self.counts['measured'],
                    manual_ticks=self.counts['manual_ticks'],missing_ticks=self.counts['missing_ticks'],
                    observed_cuts=self.counts['observed_cuts'],geometry_cuts=self.counts['geometry_cuts'],
                    shots=sum(bool(s['camera']) for s in self.rows),
                    flagged_shots=sum(bool(s['review'] and s['camera']) for s in self.rows),
                    complete_score=rounded(self.total/self.counts['ticks']) if complete else None)


class ReplayAudit:
    def __init__(self,root,path,manifest):
        self.path = Path(path)
        self.sha = digest_file(self.path)
        coef,self.info = load_head(path)
        if self.info['qualification']=='synthetic_smoke_only' and manifest['source']!='synthetic':
            raise ValueError('Synthetic aesthetic model cannot score real footage')
        seen = set(self.info['training_media'])
        self.overlap = any(c['video_sha256'] in seen for c in manifest['cameras'])
        if self.overlap and manifest['split']!='train':
            raise ValueError('Aesthetic training video in validation or test')
        self.audit = ShotAudit(coef)
        self.probe = AestheticProbe(root)

    def save(self,m,output):
        if digest_file(self.path)!=self.sha:
            raise ValueError('Visual ranker changed during replay')
        summary = self.audit.finish(m['duration_s'])
        artifact = save_shots(output/'shot-audit.csv',self.audit.rows)
        return dict(**summary,qualification=self.info['qualification'],checkpoint_sha256=self.sha,
                    audit_sha256=digest_file(Path(__file__)),
                    file=artifact['file'],sha256=artifact['sha256'],
                    training_media_overlap=self.overlap,
                    review_examples=[{k:r[k] for k in ('event_in_s','camera','review')}
                                     for r in self.audit.rows if r['review']][:10],
                    policy_input=False,professional_evidence=False,production_approved=False,execute_allowed=False)
