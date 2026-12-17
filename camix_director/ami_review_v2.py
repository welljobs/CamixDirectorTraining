"""Local validation replay for the four-camera AMI weak task. Never reads a test pack."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .ami_pretrain_v2 import CLOCK, read_weak
from .contracts_v2 import load_json
from .cutlist_v2 import shots,save_shots
from .decision_v2 import DECISION_VERSION, SmoothedAudio
from .features_v2 import ARRAY_FIELDS
from .perception_schema_v2 import TIME_FIELDS, GROUPS
from .policy_runtime_v2 import StreamingDirector
from .runtime import atomic_json
from .storage import digest_file

IDS = list('ABCD')
MODES = ('learned','hold_valid','audio_rms','audio_ema','mixed_audio','rotated_audio','audio_muted','video_content_muted',
         'perception_muted','memory_reset_each_step') + tuple(k+'_muted' for k in GROUPS)


def packet_at(sample, i, generation, current, held, space_id, mode):
    packet = dict(format='camix_feature_packet_v2', event_time_s=float(sample['times'][i]),
                  generation=generation, feature_space_id=space_id, camera_ids=IDS,
                  clock=CLOCK, current_program=current, held_seconds=held, style_features=[0.]*3)
    for key in ARRAY_FIELDS[1:]+TIME_FIELDS:
        packet[key] = sample[key][i].tolist()
    if mode=='mixed_audio':
        # Simulated equal channel levels, not an actual re-recorded room microphone.
        packet['audio_rms'] = (sample['audio_rms'][i].mean()*sample['audio_mask'][i]).tolist()
    if mode=='rotated_audio':
        for key in ('audio_rms','audio_mask','audio_available_s','audio_end_s'):
            packet[key]=np.roll(sample[key][i],1).tolist()
    return packet


def summarize(rows):
    known = [r for r in rows if r['weak_speaker']]
    def rate(scored):
        return sum(r['weak_speaker']==r['selected'] for r in scored)/len(scored) if scored else None
    return dict(labelled_ticks=len(known)//4, speaker_match=rate(known),
                per_camera={c:rate([r for r in known if r['weak_speaker']==c]) for c in IDS},
                mean_cuts=sum(r['cut'] for r in rows)/4, mean_rapid_returns=sum(r['rapid'] for r in rows)/4,
                no_video=sum(not r['selected'] for r in rows), fault_ticks=sum(r['fault'] for r in rows))


@torch.no_grad()
def review(inputs, checkpoint, output):
    inputs,output=Path(inputs),Path(output)
    manifest=load_json(inputs/'weak-packs.json')
    samples=read_weak(inputs,manifest,validation_only=True)['validation']
    torch.set_num_threads(1)
    actor=StreamingDirector(checkpoint,min_hold_s=2.)
    if (actor.checkpoint['qualification']!='weak_ami_only'
            or actor.checkpoint['feature_space_id']!=manifest['feature_space_id']):
        raise ValueError('Expected a matching weak-only V2 checkpoint')
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('Choose empty validation output')
    metrics={}
    durations=[]
    for pack in manifest['packs']:
        records=load_json(inputs/(pack['stem']+'.json'))['window_records']
        durations.extend(row['compute_seconds'] for row in records)
    for mode in MODES:
        diagnostic=mode if mode.endswith('_muted') or mode=='memory_reset_each_step' else 'full'
        actor=StreamingDirector(checkpoint,min_hold_s=2.,diagnostic=diagnostic)
        rows=[]
        for sample,pack in zip(samples,manifest['packs']):
            for initial in IDS:
                current,previous,last=initial,None,float(sample['times'][0])
                ema=SmoothedAudio()
                generation=mode+'-'+pack['stem']+'-'+initial
                for i,stamp in enumerate(sample['times']):
                    t=float(stamp)
                    held=t-last
                    packet=packet_at(sample,i,generation,current,held,manifest['feature_space_id'],mode)
                    # AMI ABCD ordering was checked against source media and pack hashes.
                    # Rotated and equalized audio are deliberate diagnostic perturbations.
                    result=actor.step(packet,confirmed_mic_order=IDS)
                    chosen=result['selected_camera']
                    if mode in ('hold_valid','audio_ema','audio_rms'):
                        usable=result['eligible_video']
                        levels={cid:packet['audio_rms'][IDS.index(cid)] for cid in result['eligible_audio']}
                        candidate=current
                        if mode=='audio_ema':
                            candidate=ema.select(t,levels,current)
                        if mode=='audio_rms' and levels:
                            candidate=max(levels,key=lambda c:(levels[c],c==current))
                        chosen=(candidate if held>=2 else current) if current in usable else (usable[0] if usable else None)
                    y=sample['weak_speaker'][i]
                    cut=bool(chosen and chosen!=current)
                    rows.append(dict(clip=pack['stem'],initial=initial,time_s=t,before=current,selected=chosen,cut=cut,
                                     rapid=cut and chosen==previous and held<=3.,fault=bool(result['media_faults']),
                                     weak_speaker=IDS[y.argmax()] if np.isfinite(y).all() else None))
                    if cut:
                        previous,current,last=current,chosen,t
        if mode=='learned':
            edits=[]
            for sample,pack in zip(samples,manifest['packs']):
                cameras=load_json(inputs/(pack['stem']+'.json'))['cameras']
                for start in IDS:
                    sequence=[r for r in rows if r['clip']==pack['stem'] and r['initial']==start]
                    if not all(r['selected'] for r in sequence):
                        continue
                    cuts=[dict(time_s=r['time_s'],camera_id=r['selected']) for r in sequence if r['cut']]
                    for row in shots(cameras,start,cuts,sequence[-1]['time_s']+.5):
                        edits.append(dict(clip=pack['stem'],initial=start,**row))
            edit_info=save_shots(output/'rough-cut.csv',edits) if edits else None
            with (output/'review-timeline.csv').open('x',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        metrics[mode]=dict(all=summarize(rows),prefix=summarize([r for r in rows if r['time_s']<16]),
                           continuation=summarize([r for r in rows if r['time_s']>=16]))
        print(mode,metrics[mode]['all'],flush=True)
    report=dict(format='camix_ami_validation_diagnostic_v2',decision_version=DECISION_VERSION,
                checkpoint_sha256=digest_file(Path(checkpoint)),qualification='weak_ami_only',
                timeline_sha256=digest_file(output/'review-timeline.csv'),input_manifest_sha256=digest_file(inputs/'weak-packs.json'),
                validation_meetings=1,initial_cameras=IDS,minimum_hold_s=2.,results=metrics,rough_cut=edit_info,
                perception_windows=len(durations),window_compute_p50_s=float(np.percentile(durations,50)),
                window_compute_p95_s=float(np.percentile(durations,95)),production_approved=False,execute_allowed=False,
                warning='One validation meeting, repeated starts. Continuation includes prefix state. No independent test, director labels or live timing.')
    atomic_json(output/'validation-report.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    for path in vars(args).values():
        if not Path(path).resolve().is_relative_to(Path.cwd()/'runs/v2'):
            parser.error('Use workspace runs/v2 paths')
    review(args.inputs,args.checkpoint,args.output)
