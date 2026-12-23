"""P5. One causal feature stream, actual PGM feedback, never a mixer command."""
from dataclasses import dataclass
import threading
import time

import numpy as np

from .contracts_v2 import boolean, number, text
from .decision_v2 import MAX_VIDEO_AGE
from .policy_runtime_v2 import StreamingDirector, suggestion_current
from .rhythm_v2 import optional_rhythm
from .scene_guard_v2 import GuardedDirector
from .scene_probe_v2 import FORMAT


class LiveDirector:
    """One session per source generation. Reconnect/reorder by creating a new session.

    Frames and PGM are caller observations. A suggestion has a deadline; a caller
    must still check suggestion_current against actual PGM at presentation time.
    """
    def __init__(self, checkpoint, ids, generation, *, min_hold_s=2., min_probability=0.,
                 scene_plan=None, rhythm=False, backup=None, confirmed_mic_order=None):
        self.actor = StreamingDirector(checkpoint, min_hold_s, min_probability)
        self.ids = list(ids)
        self.generation = text(generation, 'stream generation', 160)
        if (not self.ids or len(self.ids) > self.actor.model.config.max_cameras
                or len(set(self.ids)) != len(self.ids) or any(not isinstance(i, str) or not i for i in self.ids)):
            raise ValueError('Invalid stream slots')
        if self.actor.model.config.aligned_mics and confirmed_mic_order != self.ids:
            raise ValueError('Confirm microphone order for this generation')
        self.order = self.ids if self.actor.model.config.aligned_mics else None
        if backup is not None and (backup not in self.ids or scene_plan is not None):
            raise ValueError('Use one approved backup or a scene plan, not both')
        self.backup = backup
        self.guard = GuardedDirector(self.actor, scene_plan) if scene_plan is not None else None
        self.timing = optional_rhythm(rhythm, self.actor, scene_plan)
        self.failed = False
        self.lock = threading.Lock()

    def step(self, packet, *, scene=None, operator_override=False, now_s=None):
        """now_s is in the event clock, not a UNIX time. Include inference time in expiry."""
        started = time.perf_counter()
        with self.lock:
            boolean(operator_override, 'operator_override')
            if self.failed:
                raise ValueError('Stream halted; re-open and confirm sources')
            if packet['generation'] != self.generation or packet['camera_ids'] != self.ids:
                raise ValueError('Changed source generation or order; re-open and confirm sources')
            if (scene is not None) != (self.guard is not None):
                raise ValueError('Scene stream does not match session plan')
            decision = number(packet['event_time_s'], 'event time') + number(packet['clock']['delay_s'], 'delay', 0, 30)
            now = decision if now_s is None else number(now_s, 'presentation time', decision, 86460)
            current = packet['current_program']
            # A partially advanced recurrent state may never be reused after an error.
            try:
                if self.guard:
                    result = self.guard.step(packet, scene, operator_override=operator_override)
                    if self.timing:
                        self.timing.apply(packet, result)
                else:
                    result = self.actor.step(packet, operator_override=operator_override,
                                             backup_camera=self.backup, confirmed_mic_order=self.order)
                selected = result['selected_camera']
                reason = result['reason']
                if operator_override:
                    selected, reason = None, 'operator_override'
                elif not self.guard and reason == 'signal_fallback' and selected != self.backup:
                    selected, reason = None, 'manual_no_approved_backup'
                elif (selected is not None and selected != current and current in result['eligible_video']
                      and reason == 'learned_suggestion'
                      and not any(packet['audio_rms'][self.ids.index(c)] > 1e-5 for c in result['eligible_audio'])):
                    # No new elective cuts in silence. Never turn a scene recovery into a hold.
                    if not self.guard or result['scene_states'][current] == 'occupied':
                        selected, reason = current, 'quiet_hold'
                    else:
                        selected, reason = None, 'manual_quiet_scene'
                if selected is not None and selected not in result['eligible_video']:
                    raise RuntimeError('Invalid suggestion after guard')
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                self.failed = True
                if isinstance(exc, ValueError) and str(exc) != 'Non-finite policy result':
                    raise
                return dict(event_time_s=packet['event_time_s'], decision_time_s=decision, generation=self.generation,
                            selected_camera=None, source_current_program=current, valid_until_s=None, eligible_video=[],
                            reason='manual_model_fault', media_faults={}, halted=True, execute_allowed=False,
                            production_approved=False, step_ms=(time.perf_counter()-started)*1000)
            elapsed = time.perf_counter() - started
            expiry = None
            if selected is not None:
                slot = self.ids.index(selected)
                expiry = min(decision+.5, packet['video_end_s'][slot]+MAX_VIDEO_AGE)
            result.update(selected_camera=selected, reason=reason, valid_until_s=expiry, halted=False, step_ms=elapsed*1000)
            if selected is not None and not suggestion_current(result, self.generation, current, now+elapsed):
                result.update(selected_camera=None, reason='manual_expired', valid_until_s=None)
            if result['shared_mix']:
                cid = result['selected_camera']
                result['selected_track_missing'] = bool(cid and not packet['visual'][self.ids.index(cid)][-1])
            return result


def unavailable(packet, scene, ids):
    """Mask withheld sources *before* the policy and its health/memory updates.

    Only for fresh, private per-tick copies of already validated cached inputs.
    """
    for cid in ids:
        i = packet['camera_ids'].index(cid)
        packet['video_mask'][i] = 0
        packet['visual'][i] = [0.]*len(packet['visual'][i])
        for key in ('video_end_s','video_available_s','perception_end_s','perception_available_s'):
            if key in packet:
                packet[key][i] = -1.
        if scene:
            scene['cameras'][cid] = dict(quality='missing', frame_s=-1., available_s=-1., face=0., person=0.)


@dataclass(frozen=True)
class Capture:
    data: np.ndarray
    end_s: float
    available_s: float


class BaseCapture:
    """Raw RGB24 / 16 kHz mono PCM adapter for the base layout only.

    Input samples must already be aligned to the event clock. An absent source
    is omitted, never filled with a stale frame. No ASR/ASD features are invented.
    """
    def __init__(self, root, weights, live):
        from .features_v2 import FrozenEncoder, encoder_identity
        self.live = live
        spec = live.actor.checkpoint['feature_space']
        kind, sha = spec['encoder_kind'], spec['weights_sha256']
        expected = encoder_identity(kind, sha)
        if any(spec.get(k) != v for k,v in expected.items()) or 'shared_mix' in spec or 'perception' in spec:
            raise ValueError('Raw capture requires the matching base feature layout and encoder environment')
        self.encoder = FrozenEncoder(root, kind, weights, sha)
        if (self.encoder.feature_dim, self.encoder.image_size) != (spec['feature_dim'], spec['image_size']):
            raise ValueError('Encoder shape mismatch')

    def step(self, event_time_s, clock, current_program, held_seconds, video, audio, *, operator_override=False,
             now_s=None, style=(0.,0.,0.)):
        import av
        start = time.perf_counter()
        t = number(event_time_s, 'event time')
        cutoff = t + number(clock['delay_s'], 'delay', 0, 30)
        ids = self.live.ids
        if not set(video).union(audio).issubset(ids):
            raise ValueError('Unknown source in capture')
        n, size = len(ids), self.encoder.image_size
        packet = dict(format='camix_feature_packet_v2', event_time_s=t, clock=clock, generation=self.live.generation,
                      feature_space_id=self.live.actor.checkpoint['feature_space_id'], camera_ids=list(ids),
                      current_program=current_program, held_seconds=held_seconds, style_features=list(style),
                      audio_rms=[0.]*n)
        frames = np.zeros((n,size,size,3),np.uint8)
        black = []
        for kind, samples in (('video',video), ('audio',audio)):
            packet[kind+'_mask'] = [0]*n
            packet[kind+'_end_s'] = [-1.]*n
            packet[kind+'_available_s'] = [-1.]*n
            for cid, sample in samples.items():
                i = ids.index(cid)
                end = number(sample.end_s, 'capture end', .25 if kind=='audio' else 0, cutoff)
                ready = number(sample.available_s, 'capture availability', end, cutoff)
                x = sample.data
                if kind == 'video':
                    if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2]!=3 or not 1<=min(x.shape[:2])<=max(x.shape[:2])<=8192:
                        raise ValueError('Expected uint8 RGB24')
                    h,w = x.shape[:2]
                    scale = size/max(h,w)
                    h,w = max(1,round(h*scale)),max(1,round(w*scale))
                    im = av.VideoFrame.from_ndarray(x,format='rgb24').reformat(width=w,height=h,format='rgb24').to_ndarray()
                    if (im.mean(-1)<12).mean()>.985:
                        black.append(cid)
                        continue
                    y,left = (size-h)//2,(size-w)//2
                    frames[i,y:y+h,left:left+w] = im
                else:
                    if x.shape!=(4000,) or x.dtype!=np.float32 or not np.isfinite(x).all() or np.max(np.abs(x))>1:
                        raise ValueError('Expected 250 ms float32 mono PCM at 16 kHz in [-1,1]')
                    packet['audio_rms'][i] = float(np.sqrt(np.mean(x*x)))
                packet[kind+'_mask'][i] = 1
                packet[kind+'_end_s'][i] = end
                packet[kind+'_available_s'][i] = ready
        packet['visual'] = (self.encoder.encode(frames)*np.array(packet['video_mask'])[:,None]).tolist()
        now = cutoff if now_s is None else number(now_s,'capture clock',cutoff,86460)
        result = self.live.step(packet, operator_override=operator_override, now_s=now+time.perf_counter()-start)
        result.update(black_cameras=black, capture_to_suggestion_ms=(time.perf_counter()-start)*1000)
        return result
