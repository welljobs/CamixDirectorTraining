"""Read-only joint director audit after all P4 edits. Never feed results back to policy."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .contracts_v2 import fingerprint, load_json, sha256
from .fusion_model_v2 import (AGES, FORMAT, HORIZON, LIMITS, QUALIFICATIONS, ROLES,
                              FusionHead, inputs, join, spec, winners)
from .storage import digest_file

# The reviewed P4.4 training module before adding loss-only clip metadata.
# Exact legacy hash only, never a bypass of feature/provenance checks.
P44_CODE = '5ee69fe139de93bfd8170c6b994e35fd49950199e1aeb6d28bc283581e7c8306'
P45_CODE = '99e781b67a273761eb6aa6ee83454a980d462e92b2131367c3cd006d1e55e479'
P46_CODE = '96465dd1e4b5f5ebe581584a1616165892da4180f4cb6e69b771d00245e7ebf5'


class Comparison:
    """Labels enter after predictions. A blocked suggestion leaves the P4 path intact."""
    def __init__(self,calibrated=False):
        self.counts = Counter()
        self.by_target = defaultdict(Counter)
        self.reliability = None
        if calibrated:
            from .fusion_confidence_v2 import Reliability
            self.reliability = Reliability()

    def add(self,baseline,record,accepted):
        if not accepted:
            return
        view = record.get('view')
        hit = baseline is not None and baseline in accepted
        scored = view is not None
        correct = scored and view in accepted
        review = record['status']=='review'
        self.counts.update(ticks=1,baseline_hits=int(hit),scored=int(scored),
                           paired_baseline_hits=int(scored and hit),raw_hits=int(correct),
                           gains=int(correct and not hit),losses=int(scored and hit and not correct),
                           review_ticks=int(review),review_gains=int(review and correct and not hit),
                           review_losses=int(review and hit and not correct))
        # A multi-camera acceptance set does not define a unique target seat.
        if len(accepted)==1:
            target = self.by_target[next(iter(accepted))]
            target.update(ticks=1,scored=int(scored),paired_baseline_hits=int(hit and scored),raw_hits=int(correct))
            if self.reliability:
                kept = scored and record['confident']
                target.update(confidence_kept=int(kept),confidence_hits=int(kept and correct))
                if scored:
                    self.reliability.add(record,correct)

    def report(self):
        c = self.counts
        paired = [k for k,v in self.by_target.items() if v['scored']]
        def macro(key):
            return (sum(self.by_target[k][key]/self.by_target[k]['scored'] for k in paired)/len(paired)
                    if paired else None)
        extra = {}
        if self.reliability:
            from .fusion_confidence_v2 import MIN_COVERAGE
            extra.update(reliability=self.reliability.report(),
                         undercovered_targets=sorted(k for k,v in self.by_target.items()
                                                     if v['confidence_kept']<MIN_COVERAGE*v['ticks']))
        return dict(c,abstained=c['ticks']-c['scored'],singleton_targets=dict(self.by_target),**extra,
                    macro_baseline=macro('paired_baseline_hits'),macro_raw=macro('raw_hits'),
                    regressed_targets=sorted(k for k in paired
                        if self.by_target[k]['raw_hits']<self.by_target[k]['paired_baseline_hits']),
                    review_hits=c['baseline_hits']+c['review_gains']-c['review_losses'])


def protection(p,r,view):
    """Veto even a hypothetical disagreement when the existing path is protected."""
    pgm = p['current_program']
    if r['reset_reason'] or r['scene_intervention'] or r.get('media_faults'):
        return 'scene_or_signal'
    if r['rhythm_intervention'] or r['possible_overlap'] or r['voice_tail'] or r['clean_handoff']:
        return 'rhythm'
    if r['activity_intervention'] or r.get('activity_source') or r['narrative']['held']:
        return 'protected_edit'
    if r['reason']!='learned_suggestion':
        return 'protected_reason'
    if p['held_seconds']<r['dynamic_hold_s'] or p['held_seconds']<=3.:
        return 'minimum_hold'
    if any(c not in r['eligible_audio'] or not p['visual'][p['camera_ids'].index(c)][-1]
           for c in (pgm,view,r['selected_camera'])):
        return 'missing_track'
    if view!=pgm and (view!=r['rhythm_leader'] or r['positive_support_s']<1.5):
        return 'unconfirmed_destination'
    return None


class FusionAudit:
    def __init__(self,path,language,approved,manifest=None,*,weak_sources=None):
        self.path = Path(path)
        if not self.path.is_file() or self.path.stat().st_size>4*1024**2:
            raise ValueError('Missing or excessive fusion weights')
        self.sha = digest_file(self.path)
        p = torch.load(self.path,map_location='cpu',weights_only=True)
        expected = spec(language)
        if isinstance(p,dict) and 'director' not in p and p.get('spec')==dict(expected,code=P46_CODE):
            expected['code'] = P46_CODE
        elif isinstance(p,dict) and 'confidence' not in p and 'director' not in p:
            if 'subject_balance' not in p and p.get('spec')==dict(expected,code=P44_CODE):
                expected['code'] = P44_CODE
            elif p.get('spec')==dict(expected,code=P45_CODE):
                expected['code'] = P45_CODE
        if (not isinstance(p,dict) or p.get('format')!=FORMAT or p.get('qualification') not in QUALIFICATIONS
                or any(p.get(k) is not v for k,v in LIMITS.items()) or p.get('spec')!=expected
                or not isinstance(p.get('training_media'),list) or not p['training_media']
                or any(type(p.get(k))!=bool for k in ('forecast','timing'))):
            raise ValueError('Incompatible offline fusion checkpoint or language')
        for key,n in (('roles',len(ROLES)),('bands',len(AGES))):
            if not isinstance(p.get(key),list) or len(p[key])!=n or any(type(v)!=bool for v in p[key]):
                raise ValueError('Invalid fusion mask')
        if not all(p['roles'][:2]):
            raise ValueError('Missing fusion role support')
        for h in p['training_media']:
            sha256(h)
        training = load_json(self.path.with_name('fusion-training.json'))
        if (training.get('format')!='camix_fusion_training_v2' or training.get('checkpoint_sha256')!=self.sha
                or fingerprint(training['provenance'])!=p['provenance_id']
                or sorted(set(training['provenance']['training_media']))!=p['training_media']
                or any(training.get(k)!=v for k,v in p.items() if k not in ('format','state'))):
            raise ValueError('Unmatched fusion training report')
        if manifest is not None:
            if p['qualification']=='ami_weak_fusion_only':
                raise ValueError('Weak fusion head is restricted to matched development review')
            if p['qualification']=='synthetic_smoke_only' and manifest['source']!='synthetic':
                raise ValueError('Synthetic fusion head cannot score real replay')
            media = {c[k] for c in manifest['cameras'] for k in ('video_sha256','audio_sha256') if c[k]}
            if manifest['split']!='train' and media.intersection(p['training_media']):
                raise ValueError('Fusion training source in validation or test')
            if ('confidence' in p and manifest['split']!='train' and manifest.get('original_event_id')
                    and fingerprint(manifest['original_event_id']) in training['provenance']['calibration_events']):
                raise ValueError('Fusion calibration event in validation or test')
        elif (weak_sources is None or p['qualification']!='ami_weak_fusion_only' or p['timing']
              or training['provenance']['sources']!=weak_sources[0]
              or set(p['training_media']).intersection(weak_sources[1])):
            raise ValueError('Unmatched fusion diagnostic sources')
        self.approved = set(approved)
        if len(self.approved)<2:
            raise ValueError('Fusion needs at least two cameras approved for both P2 and P4')
        self.model = FusionHead()
        if 'subject_balance' in p:
            from .subject_balance_v2 import BalancedFusion,spec as balance_spec
            if p['subject_balance']!=balance_spec():
                raise ValueError('Incompatible subject balance checkpoint')
            self.model = BalancedFusion(self.model)
        self.model.load_state_dict(p['state'],strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.parameters()):
            raise ValueError('Non-finite fusion weights')
        self.model.eval()
        self.roles,self.bands = torch.tensor(p['roles']),torch.tensor(p['bands'])
        self.stability = None
        if 'confidence' in p:
            from .fusion_confidence_v2 import Stability
            self.stability = Stability(p['confidence'])
        if 'director' in p:
            from .director_training_v2 import spec as director_spec
            if (not self.stability or 'window_s' not in p['confidence'] or 'subject_balance' not in p or p['director']!=director_spec()
                    or training['provenance'].get('availability_spec')!=p['director']):
                raise ValueError('Incompatible integrated director or scene evidence')
            if manifest is not None and (not isinstance(p.get('heads'),dict) or set(p['heads'])!={'activity','narrative'}):
                raise ValueError('Missing integrated director heads')
        self.heads = p.get('heads')
        self.info = dict(checkpoint_sha256=self.sha,qualification=p['qualification'],timing=p['timing'],
                         subject_balance=p.get('subject_balance'),director=p.get('director'),
                         forecast=p['forecast'],approved=sorted(self.approved),provenance_id=p['provenance_id'],
                         runtime_sha256=digest_file(Path(__file__)),**LIMITS)
        self.counts,self.reasons,self.views = Counter(),Counter(),Counter()
        self.comparison = Comparison(self.stability is not None)

    @torch.inference_mode()
    def _score(self,p,r,evidence,pictures):
        pgm,selected = p['current_program'],r['selected_camera']
        if selected is None or r['reason']=='operator_override' or evidence is None:
            return dict(status='abstain',reason='manual_or_reset')
        ids = list(p['camera_ids'])
        vector,valid = join(*evidence,ids,pictures)
        valid = valid & np.array([c in r['eligible_video'] and r['scene_states'].get(c)=='occupied' for c in ids])
        covered = {c for c,ok in zip(ids,valid,strict=True) if ok and c in self.approved}
        if len(covered)<2 or not {pgm,selected}<=covered:
            return dict(status='abstain',reason='insufficient_coverage')
        if not np.isfinite(p['held_seconds']) or p['held_seconds']<0 or not np.isfinite(vector).all():
            raise ValueError('Invalid fusion replay evidence')
        x = inputs(torch.from_numpy(vector)[None],self.bands,'full')
        now,future,cut = self.model(x,torch.from_numpy(valid)[None],self.roles,
                                    torch.tensor([p['held_seconds']],dtype=torch.float32))
        if not all(torch.isfinite(a).all() for a in (now,future,cut)):
            raise ValueError('Non-finite fusion prediction')
        logits = now[0].logsumexp(1)
        top,unique = winners(logits)
        if not unique:
            return dict(status='abstain',reason='tie')
        view = ids[int(top)]
        if view not in self.approved:
            return dict(status='abstain',reason='unapproved_top')
        role,certain = winners(now[0,top])
        reason = protection(p,r,view) if view!=selected else None
        status = 'blocked' if reason else 'agree' if view==selected else 'review'
        i = ids.index(pgm)
        prob = logits.softmax(0)
        record = dict(status=status,reason=reason,view=view,role=ROLES[int(role)] if certain else None,
                      score=round(float(prob[top]),5),program_score=round(float(prob[i]),5))
        if self.stability:
            calibrated = (logits.double()/self.stability.config['temperature']).softmax(0)
            record.update(raw_confidence=float(logits.double().softmax(0)[top]),confidence=float(calibrated[top]),
                          valid_views=int(valid.sum()),valid_slots=np.flatnonzero(valid).tolist())
        if self.info['forecast']:
            record['view_score_in_2s'] = round(float(future[0].softmax(0)[top]),5)
        if self.info['timing']:
            record['program_cut_risk_1s'] = round(float(cut[0,i].sigmoid()),5)
        return record

    def score(self,p,r,evidence,pictures,duration):
        record = self._score(p,r,evidence,pictures)
        if self.stability:
            self.stability.annotate(p,r,record)
        if r['decision_time_s']+HORIZON>=duration:
            record.pop('view_score_in_2s',None)
        if p['event_time_s']+1.>=duration:
            record.pop('program_cut_risk_1s',None)
        self.counts[record['status']] += 1
        if record['reason']:
            self.reasons[record['reason']] += 1
        if 'view' in record:
            self.views[record['view']] += 1
        return record

    def report(self):
        if digest_file(self.path)!=self.sha:
            raise ValueError('Fusion checkpoint changed')
        return dict(self.info,counts=dict(self.counts),reasons=dict(self.reasons),picks=dict(self.views),
                    confidence=self.stability.config if self.stability else None,
                    stability=dict(self.stability.counts) if self.stability else None,
                    comparison=self.comparison.report() if self.comparison.counts else None)
