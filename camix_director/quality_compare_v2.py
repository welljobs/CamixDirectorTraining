"""Paired P6 baseline/candidate replays. Diagnostic only; no model promotion."""
import json
from pathlib import Path
from statistics import mean

import torch

from .corpus_v2 import corpus_identity, feature_space_id, load_corpus, provenance
from .policy_io_v2 import checkpoint_hash, load_policy
from .policy_replay_v2 import replay_policy
from .preference_v2 import director_epoch
from .prepare_v2 import IntervalCursor
from .runtime import atomic_json
from .storage import digest_file

METRICS = ('absolute_camera_rate', 'handoff_recall', 'event_coverage_rate',
           'rapid_returns_3s', 'cut_count', 'missed_handoffs')


def handoffs(shots, rows):
    """A reward requires an actual cut from the old to the new reviewed subject.

    No inference from recorded PGM. Ignore ambiguous, relative or gapped labels;
    allow up to one second of lag only while the same new target remains valid.
    """
    cursor = IntervalCursor(shots)
    previous = pending = None
    expected = matched = 0
    delay = 0.
    misses = []

    def miss():
        if pending and len(misses) < 20:
            misses.append(dict(time_s=pending[0], before=pending[1], target=pending[2]))

    for row in rows:
        t = row['event_time_s']
        active = cursor.at(t)
        shot = active[0] if len(active) == 1 else None
        if (not shot or shot['context_program'] is not None or shot['cut_window_s'] is not None
                or len(shot['acceptable_cameras']) != 1):
            miss()
            previous = pending = None
            continue
        target = shot['acceptable_cameras'][0]
        if pending and (t-pending[0] > 1. or pending[2] != target):
            miss()
            pending = None
        if previous and previous['id'] != shot['id']:
            old = previous['acceptable_cameras'][0]
            if old != target and previous['end_s'] == shot['start_s']:
                expected += 1
                pending = (shot['start_s'], old, target)
            elif previous['end_s'] != shot['start_s']:
                miss()
                pending = None
        if (pending and t-pending[0] <= 1. and row['source_current_program'] == pending[1]
                and row['selected_camera'] == target):
            matched += 1
            delay += t-pending[0]
            pending = None
        previous = shot
    miss()
    return dict(handoffs=expected, matched_handoffs=matched, missed_handoffs=expected-matched,
                handoff_recall=matched/expected if expected else None,
                mean_handoff_lag_s=delay/matched if matched else None, first_misses=misses)


def check_holdout(payload, events):
    history = payload.get('seen_data')
    if not history or not all(p.get('media_hashes') and p.get('original_event_id') for p in history):
        raise ValueError('Cannot establish policy training provenance')
    ids = {p['original_event_id'] for p in history}
    media = {h for p in history for h in p['media_hashes']}
    for e, p in zip(events, provenance(events)):
        if p['original_event_id'] in ids or media.intersection(p['media_hashes']):
            raise ValueError('Comparison holdout overlaps policy training or model selection')
        if e.manifest.get('trajectory_origin'):
            raise ValueError('Policy correction drafts cannot serve as an independent test')
        if e.manifest['clock'] not in payload['clock_profiles'] or feature_space_id(e.header) != payload['feature_space_id']:
            raise ValueError('Comparison clock/feature-space mismatch')


def run_policy(root, cp, sha, event, output, hold, stop, confirm):
    r = replay_policy(root, cp, event.index, event.cache_id, output, hold, stop_file=stop,
                      confirm_aligned_mics=confirm)
    trace = output/'value-trace.jsonl'
    if r['checkpoint_sha256'] != sha or digest_file(trace) != r['trace_sha256']:
        raise ValueError('Replay policy or trace changed during comparison')
    with trace.open(encoding='utf-8') as f:
        timing = handoffs(event.manifest['shot_preferences'], (json.loads(line) for line in f))
    keys = ('absolute_camera_rate', 'absolute_ticks', 'rapid_returns_3s', 'cut_count', 'event_coverage_rate',
            'no_valid_video_ticks', 'unverified_program_ticks', 'trace_sha256', 'decision_version')
    return dict({key: r[key] for key in keys}, **timing, report_sha256=digest_file(output/'replay-report.json'))


def assess(old, new):
    blocks = []
    if not new['absolute_ticks'] or not new['handoffs'] or new['event_coverage_rate'] is None:
        blocks.append('missing_reviewed_targets')
    if not new['cut_count']:
        blocks.append('no_cuts')
    if new['handoffs'] and not new['matched_handoffs']:
        blocks.append('no_correct_handoffs')
    if any(r['no_valid_video_ticks'] or r['unverified_program_ticks'] for r in (old, new)):
        blocks.append('unverified_video')
    if (old['absolute_ticks'] != new['absolute_ticks'] or old['handoffs'] != new['handoffs']
            or old['decision_version'] != new['decision_version']):
        raise ValueError('Incomparable replay targets or decision versions')
    for k in ('absolute_camera_rate', 'handoff_recall', 'event_coverage_rate'):
        if old[k] is not None and (new[k] is None or new[k] < old[k]):
            blocks.append('worse_'+k)
    if new['rapid_returns_3s'] > old['rapid_returns_3s']:
        blocks.append('more_rapid_returns')
    return blocks


def macro(rows):
    summary = {}
    for k in METRICS:
        pairs = [(r['baseline'][k], r['candidate'][k]) for r in rows
                 if r['baseline'][k] is not None and r['candidate'][k] is not None]
        summary[k] = dict(events=len(pairs),
                          baseline=mean(a for a, _ in pairs) if pairs else None,
                          candidate=mean(b for _, b in pairs) if pairs else None,
                          delta=mean(b-a for a, b in pairs) if pairs else None)
    return summary


@torch.no_grad()
def heldout_preferences(root, policies, events, stop_file):
    """Score fixed, pre-reviewed A/B clips, not the current replays or a blind vote."""
    reviewed = [e for e in events if any(r['label'] in ('a', 'b') for r in e.manifest['comparisons'])]
    if not reviewed:
        return dict(events=0, comparisons=0, by_reason={})
    base = load_policy(policies['baseline'])[0]
    candidate = load_policy(policies['candidate'])[0]
    result = director_epoch(root, candidate, base, reviewed, beta=1., stop_file=stop_file)
    return dict(events=len(reviewed), comparisons=result['comparisons'], ties=result['ties'],
                by_reason=result['by_reason'], disagreement_steps=result['disagreement_steps'])


def compare(root, baseline, candidate, corpus, output, min_hold_s=2., allow_synthetic=False,
            stop_file=None, confirm_aligned_mics=False):
    events = [e for e in load_corpus(root, corpus, allow_synthetic) if e.manifest['split']=='test']
    if not events:
        raise ValueError('Director comparison requires an independent test split')
    policies = dict(baseline=baseline, candidate=candidate)
    hashes = {k: checkpoint_hash(p) for k, p in policies.items()}
    if hashes['baseline'] == hashes['candidate']:
        raise ValueError('Choose distinct baseline and candidate policies')
    synthetic = any(e.manifest['source']=='synthetic' for e in events)
    for name, path in policies.items():
        payload = load_policy(path)[1]
        check_holdout(payload, events)
        synthetic |= payload['qualification'] != 'trained_research_unqualified'
        if name == 'baseline':
            config = payload['config']
        else:
            settings = payload['settings']
            if config != payload['config']:
                raise ValueError('Paired comparison requires the same architecture')
            if settings['mode'] == 'director' and settings['teacher_sha256'] != hashes['baseline']:
                raise ValueError('Select the exact director reference checkpoint')
    if synthetic and not allow_synthetic:
        raise ValueError('Explicit synthetic acknowledgment required')
    del payload
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose an empty comparison output')
    rows = []
    scenarios = {}
    for i, event in enumerate(events):
        folder = f'event-{i:04d}'
        pair = {k: run_policy(root, path, hashes[k], event, output/folder/k, min_hold_s, stop_file,
                              confirm_aligned_mics) for k, path in policies.items()}
        row = dict(original_event_id=event.manifest['original_event_id'], scenario_tags=event.manifest['scenario_tags'],
                   index_sha256=event.index['index_sha256'], cache_id=event.cache_id, directory=folder,
                   **pair, blockers=assess(pair['baseline'], pair['candidate']))
        rows.append(row)
        for tag in row['scenario_tags']:
            scenarios.setdefault(tag, []).append(row)
    preferences = heldout_preferences(root, policies, events, stop_file)
    if any(checkpoint_hash(p) != hashes[k] for k, p in policies.items()):
        raise ValueError('Policy changed during comparison')
    summary = macro(rows)
    blockers = sorted({b for r in rows for b in r['blockers']})
    if synthetic:
        blockers.append('synthetic_only_diagnostic')
    if not preferences['comparisons']:
        blockers.append('no_heldout_preferences')
    if any(v['policy_preferred'] < v['reference_preferred'] for v in preferences['by_reason'].values()):
        blockers.append('worse_preference_ranking')
    if len(rows) < 3 or len(scenarios) < 2 or any(not r['scenario_tags'] for r in rows):
        blockers.append('insufficient_events_or_scenarios')
    if not any((summary[k]['delta'] or 0) > 0 for k in ('absolute_camera_rate', 'handoff_recall', 'event_coverage_rate')):
        blockers.append('no_observed_quality_gain')
    report = dict(format='camix_director_comparison_v2', checkpoints=hashes, split='test',
                  corpus_sha256=corpus_identity(events), minimum_hold_s=min_hold_s, original_events=len(rows),
                  events=rows, macro=summary, by_scenario={tag: macro(group) for tag, group in scenarios.items()},
                  heldout_preferences=preferences,
                  blockers=blockers, ready_for_human_review=not blockers, professional_evidence=False,
                  production_approved=False, execute_allowed=False,
                  warning='Base policy only. Independent of recorded train/validation history, not a blind panel or production approval.')
    atomic_json(output/'director-comparison.json', report)
    return report
