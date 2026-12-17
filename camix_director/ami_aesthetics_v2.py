"""Isolated, reproducible technical stress test. No AMI transcript or director labels as targets."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .aesthetic_probe_v2 import AestheticProbe, FRAME, TECH, picture, space, technical
from .ami_pretrain_v2 import SESSIONS
from .ami_shared_v2 import empty_output, read_shared
from .contracts_v2 import fingerprint, load_json
from .runtime import atomic_json
from .storage import digest_file, metadata_only

IDS = 'ABCD'
EFFECTS = ('blur', 'darken', 'brighten')
# Validation includes less severe, unseen perturbations.
STRENGTH = {'train': (2., .32, 130.), 'validation': (.85, .60, 55.)}


def distortions(rgb, split):
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur, gain, bias = STRENGTH[split]
    yield cv2.GaussianBlur(gray, (0,0), blur)
    yield cv2.convertScaleAbs(gray, alpha=gain)
    yield cv2.convertScaleAbs(gray, beta=bias)


def prepare(root, inputs, output):
    import cv2
    cv2.setNumThreads(1)
    shared,_ = read_shared(inputs)
    base = root/'data/ami_originals_576/prepared_224_4x60'
    empty_output(output)
    engine = AestheticProbe(root)
    spec = space()
    rows = []
    for pack in shared['packs']:
        uid, stem, split = (pack[k] for k in ('session','stem','split'))
        original = base/(stem+'.npz')
        meta = metadata_only(original)
        if (uid not in SESSIONS or split!=meta['split'] or meta['session_id']!=uid
                or meta['camera_ids']!=list(IDS) or digest_file(original)!=pack['source_sha256']
                or any(v['video'] not in pack['media_hashes'] for v in meta['source_media_sha256'].values())):
            raise ValueError('Expected matching development video pack')
        with np.load(original,allow_pickle=False) as z:
            times, age, frames = z['times'], z['media_age'][:,:,0], z['frames']
            if (not np.array_equal(times,np.arange(1.,60.,.5)) or not z['modality_mask'][:,:,0].all()
                    or frames.shape!=(118,4,224,224,3) or np.any(frames[:,:,:22]) or np.any(frames[:,:,201:])):
                raise ValueError('Expected complete 720:576 letterboxed two Hz AMI video')
        engine.previous.clear()
        x = np.empty((len(times),4,len(FRAME)),np.float32)
        altered = np.empty((len(times),4,len(EFFECTS),len(TECH)),np.float32)
        for i,t in enumerate(times):
            for j,key in enumerate(IDS):
                frame = frames[i,j]
                row = engine.sample(key,frame,float(t-age[i,j]),float(age[i,j]),(720,576))
                if row is None:
                    raise ValueError('Stale or missing AMI frame')
                x[i,j] = [row[k] for k in FRAME]
                for e,gray in enumerate(distortions(picture(frame,720,576),split)):
                    tech = technical(gray)
                    altered[i,j,e] = [tech[k] for k in TECH]
        path = output/(stem+'.npz')
        np.savez_compressed(path,original=x,altered=altered)
        rows.append(dict(stem=stem,sha256=digest_file(path)))
        print(stem,'valid faces',int(x[:,:,FRAME.index('face_known')].sum()),flush=True)
    if spec != space():
        raise ValueError('Aesthetic probe changed during extraction')
    atomic_json(output/'measurements.json',dict(shared=fingerprint(shared),spec=spec,rows=rows,
                effects=EFFECTS,strength=STRENGTH,production_approved=False,execute_allowed=False))


def read_features(inputs,features):
    shared,_ = read_shared(inputs)
    doc = load_json(features/'measurements.json')
    if (doc['shared']!=fingerprint(shared) or doc['spec']!=space() or doc['effects']!=list(EFFECTS)
            or fingerprint(doc['strength'])!=fingerprint(STRENGTH)):
        raise ValueError('Mismatched aesthetic measurements')
    for pack,row in zip(shared['packs'],doc['rows'],strict=True):
        path = features/(pack['stem']+'.npz')
        if (row['stem']!=pack['stem'] or path.is_symlink() or path.stat().st_size>1024**2
                or digest_file(path)!=row['sha256']):
            raise ValueError('Changed development observations')
        with np.load(path,allow_pickle=False) as z:
            x,a = z['original'],z['altered']
            if (x.shape!=(118,4,len(FRAME)) or a.shape!=(118,4,len(EFFECTS),len(TECH))
                    or not all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in (x,a))):
                raise ValueError('Invalid development measurements')
        yield pack,x,a


def train(inputs,features,output):
    from .aesthetic_model_v2 import fit, WEAK, FIELDS
    groups = {'train':[],'validation':[]}
    media = set()
    for pack,x,altered in read_features(inputs,features):
        split = pack['split']
        if split=='train':
            media.update(pack['media_hashes'])
        # Only technical differences: no face, motion or edit targets, no render artifacts on disk.
        diff = np.zeros((*altered.shape[:3],len(FIELDS)),np.float32)
        diff[...,:len(TECH)] = x[:,:,None,:len(TECH)]-altered
        for i,d in enumerate(diff.reshape(-1,len(FIELDS))):
            groups[split].append((pack['session'],d,'a',EFFECTS[i%len(EFFECTS)]))
    report = fit(groups,output,WEAK,dict(training_media=sorted(media),human_reviewed=False,
                 strength=STRENGTH,measurements=digest_file(features/'measurements.json')))
    print('technical-only validation',report['validation'],flush=True)


def review(inputs,features,checkpoint,reference,output):
    from collections import Counter
    from .aesthetic_audit_v2 import ShotAudit
    from .aesthetic_model_v2 import load_head, WEAK
    from .cutlist_v2 import save_shots
    coef,p = load_head(checkpoint)
    training = load_json(checkpoint.with_name('aesthetic-training.json'))
    prior = load_json(reference/'validation-report.json')
    timeline = reference/'timeline.csv'
    preview = reference/'A-start-preview.csv'
    if (p['qualification']!=WEAK or training['checkpoint_sha256']!=digest_file(checkpoint)
            or fingerprint(training['provenance'])!=p['provenance_id']
            or training['provenance']['measurements']!=digest_file(features/'measurements.json')
            or prior['format']!='camix_ami_activity_diagnostic_v2'
            or prior['timeline_sha256']!=digest_file(timeline) or prior['preview']['sha256']!=digest_file(preview)):
        raise ValueError('Mismatched activity reference or technical evidence')
    with timeline.open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if r['mode']=='learned']
    lookup = {(r['clip'],r['initial'],float(r['time_s'])):r for r in rows}
    if len(rows)!=len(lookup) or len(lookup)!=1888:
        raise ValueError('Expected full P2 development timeline')
    empty_output(output)
    totals = Counter()
    controls = Counter()
    audits, examples = [], []
    detail_hits = Counter()
    for pack,x,altered in read_features(inputs,features):
        if pack['split']!='validation':
            continue
        if set(pack['media_hashes']) & set(p['training_media']):
            raise ValueError('Validation video seen in training')
        stem = pack['stem']
        # Same pairs, strict wins only. A simple cue can exploit synthetic distortions.
        for j,kind in enumerate(EFFECTS):
            detail_hits[kind] += int((x[:,:,FRAME.index('detail')]>altered[:,:,j,TECH.index('detail')]).sum())
        scores = x@coef[:len(FRAME)]
        for start in IDS:
            audit = ShotAudit(coef)
            pgm = start
            for i,t in enumerate(np.arange(1.,60.,.5)):
                t = float(t)
                row = lookup.pop((stem,start,t))
                selected = row['selected']
                if (selected!=row['actual'] or pgm!=row['pgm'] or int(row['cut'])!=int(pgm!=selected)
                        or selected not in list(IDS)):
                    raise ValueError('Unexpected PGM, edit or manual gap')
                pgm = selected
                sample = dict(zip(FRAME,x[i,IDS.index(selected)].tolist()))
                audit.add(t,selected,row['reason'],sample)
                # Diagnostic only. No unprotected argmax is ever sent back to P2.
                tech = IDS[int(scores[i].argmax())]
                target = row['activity_target']
                if target not in ('','unknown'):
                    controls['activity_ticks'] += 1
                    controls['technical_hits'] += int(tech in target)
                    controls['protected_hits'] += int(selected in target)
                    if start=='A':
                        examples.append(dict(clip=stem,time_s=t,protected=selected,technical_only=tech,
                                             weak_target=target,**{k:round(float(v),4) for k,v in zip(IDS,scores[i])}))
                if row['weak_speaker']:
                    controls['single_speaker_ticks'] += 1
                    controls['technical_speaker_hits'] += int(tech==row['weak_speaker'])
                    controls['protected_speaker_hits'] += int(selected==row['weak_speaker'])
            summary = audit.finish(60.)
            totals.update({k:v for k,v in summary.items() if k!='complete_score'})
            audits.extend(dict(clip=stem,initial=start,**r) for r in audit.rows)
    a = [r for r in audits if r['initial']=='A']
    with preview.open(encoding='utf-8-sig') as f:
        for old,new in zip(csv.DictReader(f),a,strict=True):
            if (old['clip']!=new['clip'] or old['camera']!=new['camera']
                    or float(old['event_out_s'])!=new['event_out_s']
                    or max(1.,float(old['event_in_s']))!=new['event_in_s']):
                raise ValueError('Shot review diverged from protected A-start preview')
    if lookup or controls['protected_hits']!=prior['results']['learned']['action_hits']:
        raise ValueError('P2 coverage failed to reproduce')
    def save(name,items):
        report = save_shots(output/name,items)
        return dict(file=name,sha256=report['sha256'],rows=len(items))
    report = dict(format='camix_ami_aesthetic_diagnostic_v2',qualification=WEAK,
                  timeline_sha256=prior['timeline_sha256'],checkpoint_sha256=digest_file(checkpoint),
                  technical_validation=training['validation'],measurement_start_s=1.,totals=dict(totals),
                  detail_only=dict(correct=sum(detail_hits.values()),ranked=training['validation']['ranked'],
                                   correct_by_reason=dict(detail_hits)),
                  diagnostic_sha256=digest_file(Path(__file__)),
                  audit_sha256=digest_file(Path(__file__).with_name('aesthetic_audit_v2.py')),
                  control=dict(controls),shots=save('shot-audit.csv',audits),
                  a_start=save('A-start-audit.csv',a),control_examples=save('control.csv',examples),
                  production_approved=False,execute_allowed=False,policy_input=False,professional_evidence=False,
                  warning='One development event. Four repeated starts. Unprotected technical argmax is a negative control only.')
    atomic_json(output/'validation-report.json',report)
    print(totals,controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-weak',required=True,action='store_true')
    parser.add_argument('--confirm-aesthetic',required=True,action='store_true')
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    sub = parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('prepare')
    for name in ('train','review'):
        cmd = sub.add_parser(name)
        cmd.add_argument('--features',type=Path,required=True)
        if name=='review':
            cmd.add_argument('--checkpoint',type=Path,required=True)
            cmd.add_argument('--reference',type=Path,required=True)
    a = parser.parse_args()
    if a.mode=='prepare':
        prepare(Path.cwd(),a.inputs,a.output)
    elif a.mode=='train':
        train(a.inputs,a.features,a.output)
    else:
        review(a.inputs,a.features,a.checkpoint,a.reference,a.output)


if __name__=='__main__':
    main()
