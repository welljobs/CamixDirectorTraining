"""One bounded, authenticated local preview stream per Studio. No background thread."""
import secrets
import threading
import time

from .contracts_v2 import boolean, integer, number, object_fields, sequence
from .feedback_v2 import ManualTakes


class Monitor:
    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.session = None
        self.takes = None
        self.last_request = 0.

    def close(self, keep_takes=False):
        if not keep_takes:
            self.takes = None
        if self.session is not None:
            self.reader.close()
            self.reader = self.live = self.session = None

    def post(self, action, payload):
        with self.lock:
            if time.monotonic()-self.last_request>300:
                self.close()
            if action=='open':
                return self._open(payload)
            if not self.takes or self.takes.session!=payload.get('session'):
                raise ValueError('预览已结束或被替换，请重新载入')
            if action=='draft':
                return self.takes.save(self.root, payload)
            if action=='close':
                self.close()
                return dict(closed=True)
            if not self.session:
                raise ValueError('预览已结束，请重新载入')
            if action!='step':
                raise ValueError('Unknown monitor operation')
            return self._step(payload)

    def _open(self, p):
        from .rehearsal_v2 import open_rehearsal, stream, director
        fields = ('path','confirm_aligned_mics','confirm_scene','backup')
        object_fields(p,fields,('path',))
        mics = boolean(p.get('confirm_aligned_mics',False),'confirm_aligned_mics')
        confirm = boolean(p.get('confirm_scene',False),'confirm_scene')
        folder,index,header,review,trace,doc = open_rehearsal(self.root,p['path'])
        if review['scene_guard'] and not confirm:
            raise ValueError('请重新确认原演练的场景观测和应急机位权限')
        live = director(folder,index,review,confirm_mics=mics,backup=p.get('backup'))
        if live.actor.checkpoint['feature_space_id']!=review['feature_space_id']:
            raise ValueError('Mismatched monitor feature space')
        manifest = index['document']['manifest']
        self.close()
        self.live = live
        self.reader = stream(self.root,index,header,trace)
        self.session = secrets.token_hex(16)
        self.takes = ManualTakes(self.session, p['path'], doc)
        self.last_request = time.monotonic()
        self.tick,self.total = 0,index['ticks']
        self.hz = header['decision_hz']
        keys = ('id','video','video_offset_s')
        return dict(session=self.session,ticks=self.total,decision_hz=header['decision_hz'],record_allowed=self.takes.allowed,
                    duration_s=manifest['duration_s'],initial_program=manifest['initial_program'],
                    cameras=[{k:c[k] for k in keys} for c in manifest['cameras']],
                    report=doc,execute_allowed=False,production_approved=False)

    def _step(self, p):
        from .live_v2 import unavailable
        fields = ('session','tick','program','program_since','operator_override','unavailable')
        object_fields(p,fields+('record',),fields)
        record = boolean(p.get('record',False),'record')
        if integer(p['tick'],'tick',0,self.total-1)!=self.tick:
            raise ValueError('Out-of-order preview tick')
        pgm = p['program']
        since = number(p['program_since'],'preview last change',0,self.tick/self.hz)
        manual = boolean(p['operator_override'],'operator_override')
        lost = sequence(p['unavailable'],'unavailable',len(self.live.ids))
        if (pgm is not None and pgm not in self.live.ids) or any(cid not in self.live.ids for cid in lost):
            raise ValueError('Unknown preview source')
        try:
            packet,scene,offline,reason = next(self.reader)
            t = packet['event_time_s']
            packet.update(current_program=pgm,held_seconds=t-since)
            unavailable(packet,scene,lost)
            result = self.live.step(packet,scene=scene,operator_override=manual)
            # Never expose face confidence, raw feature arrays, audio or label data.
            keys = ('event_time_s','decision_time_s','valid_until_s','source_current_program','selected_camera',
                    'reason','media_faults','eligible_video','step_ms','halted','production_approved','execute_allowed')
            value = {k:result[k] for k in keys}
            value.update(self.takes.observe(self.tick, record, manual, pgm, offline, lost, result))
            self.tick += 1
            self.last_request = time.monotonic()
            done = self.tick==self.total or result['halted']
            if done:
                self.close(keep_takes=not result['halted'])
            return dict(value,offline_camera=offline,offline_reason=reason,done=done,tick=self.tick-1)
        except Exception:
            self.close()
            raise
