"""Session-local P6 manual takes. Store neither video nor a preferred label."""
import secrets

from .contracts_v2 import REASONS, object_fields, text

MAX_CLIPS = 32
MAX_STEPS = 128


class ManualTakes:
    def __init__(self, session, path, report):
        self.session = session
        self.path = path
        self.identity = report['rehearsal_id']
        self.allowed = report['split'] != 'test' or report['source'] == 'synthetic'
        self.clips = []
        self.active = False
        self.saved = False

    def observe(self, tick, record, manual, program, offline, lost, result):
        valid = (self.allowed and not self.saved and record and manual and not lost
                 and not result['halted'] and not result['media_faults']
                 and program in result['eligible_video'] and offline in result['eligible_video'])
        if valid and not self.active and len(self.clips) < MAX_CLIPS:
            self.clips.append([])
            self.active = True
        if not valid:
            self.active = False
        # Never silently split a long take into separate preference judgements.
        accepted = self.active and len(self.clips[-1]) < MAX_STEPS
        if accepted:
            self.clips[-1].append((tick, program, offline))
        return dict(recorded_ticks=sum(map(len, self.clips)), recording=accepted,
                    differing_clips=sum(any(a != b for _, a, b in clip) for clip in self.clips))

    def save(self, root, payload):
        from .annotations_v2 import EventStore
        from .corrections_v2 import verified_draft
        from .rehearsal_v2 import open_rehearsal

        fields = ('session', 'reviewer', 'reason')
        object_fields(payload, fields + ('notes',), fields)
        reviewer = text(payload['reviewer'], 'reviewer', 160)
        if payload['reason'] not in REASONS:
            raise ValueError('请选择纠正原因')
        notes = payload.get('notes', '')
        if not isinstance(notes, str) or len(notes) > 4000:
            raise ValueError('Invalid notes')
        clips = [c for c in self.clips if any(a != b for _, a, b in c)]
        if self.saved or not self.allowed or not clips:
            raise ValueError('没有可保存的人工差异片段，或本次记录已保存')
        _, index, header, _, trace, report = open_rehearsal(root, self.path)
        if report['rehearsal_id'] != self.identity:
            raise ValueError('演练记录已改变，请重新审片')
        draft = verified_draft(root, index, trace.with_name('replay-report.json'))
        hz = header['decision_hz']
        for i, clip in enumerate(clips):
            variants = []
            for key in (1, 2):
                cuts = [dict(time_s=row[0]/hz, camera_id=row[key])
                        for prev, row in zip(clip, clip[1:]) if prev[key] != row[key]]
                variants.append(dict(initial_program=clip[0][key], cuts=cuts))
            if secrets.randbits(1):
                variants.reverse()
            draft['comparisons'].append(dict(
                id=f'take_{i+1}', start_s=clip[0][0]/hz, end_s=min(draft['duration_s'], (clip[-1][0]+1)/hz),
                source_identity=index['media_identity'], a=variants[0], b=variants[1], label='uncertain',
                reviewer=reviewer, reason_tags=[payload['reason']], notes=notes))
        project = EventStore(root).create(draft)
        self.saved = True
        return dict(project_id=project['id'], comparisons=len(clips), reviewed=False,
                    production_approved=False, execute_allowed=False)
