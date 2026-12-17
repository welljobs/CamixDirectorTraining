"""Turn a verified AMI validation timeline into non-destructive shot and audit tables."""
import argparse
import csv
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from camix_director.ami_originals import CONFIG,validate_entry
from camix_director.ami_shared_v2 import empty_output,read_shared
from camix_director.config import ModelConfig
from camix_director.contracts_v2 import load_json
from camix_director.cutlist_v2 import save_shots,shots
from camix_director.data import read_pack
from camix_director.runtime import atomic_json
from camix_director.storage import digest_file

IDS='ABCD'


def segments(rows,key):
    for value,group in groupby(rows,key):
        section=list(group)
        if value:
            yield value,float(section[0]['time_s']),float(section[-1]['time_s'])+.5,section


def audit(inputs,review,output):
    m,batches=read_shared(inputs)
    packs=[p for p in m['packs'] if p['split']=='validation']
    report=load_json(review/'validation-report.json')
    timeline=review/'timeline.csv'
    if (report['format']!='camix_ami_shared_diagnostic_v2' or report['production_approved'] is not False
            or report['execute_allowed'] is not False or report['feature_space_id']!=m['feature_space_id']
            or digest_file(inputs/'shared-packs.json')!=report['input_manifest_sha256']
            or digest_file(timeline)!=report['timeline_sha256']):
        raise ValueError('Validation artifact mismatch')
    with timeline.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=sum(p['ticks'] for p in packs)*4:
        raise ValueError('Unexpected timeline length')
    base=ROOT/'data/ami_originals_576'
    sources=load_json(base/'source-manifest.json')['entries']
    edits,issues,turns=[],[],[]
    verified=set()
    for p,s in zip(packs,batches['validation']):
        stem=p['stem']
        data,meta=read_pack(base/'prepared_224_4x60'/(stem+'.npz'),ModelConfig(**CONFIG),allow_weak=True)
        if (meta['pack_sha256']!=p['source_sha256'] or meta['session_id']!=p['session']
                or meta['split']!='validation' or meta['camera_ids']!=list(IDS)
                or not np.array_equal(data['preferences'][:,1:],s['weak_speaker'],equal_nan=True)):
            raise ValueError('Label source mismatch')
        del data
        cameras=[]
        for who in IDS:
            source=next(e for e in sources if e['meeting']==p['session'] and e['kind']=='video' and e['agent']==who)
            path=base/validate_entry(source)
            h=source['sha256']
            if (h not in p['media_hashes'] or h!=meta['source_media_sha256'][who]['video']
                    or (path not in verified and digest_file(path)!=h)):
                raise ValueError('Changed source')
            verified.add(path)
            cameras.append(dict(id=who,video=path.relative_to(ROOT).as_posix(),video_sha256=h,
                                video_offset_s=meta['source_start_seconds']))
        for initial in IDS:
            seq=[r for r in rows if r['clip']==stem and r['initial']==initial]
            if len(seq)!=len(s['times']):
                raise ValueError('Incomplete replay')
            current=initial
            for j,r in enumerate(seq):
                y=s['weak_speaker'][j]
                target=IDS[y.argmax()] if np.isfinite(y).all() else ''
                if (float(r['time_s'])!=s['times'][j] or r['weak_speaker']!=target or r['before']!=current
                        or r['selected'] not in list(IDS) or r['cut']!=str(current!=r['selected'])):
                    raise ValueError('Invalid decision history')
                current=r['selected']
                r['target_untracked']=bool(target and not s['visual'][j,IDS.index(target),-1])
                r['pgm_untracked']=not s['visual'][j,IDS.index(current),-1]
            cuts=[dict(time_s=float(r['time_s']),camera_id=r['selected']) for r in seq if r['cut']=='True']
            for shot in shots(cameras,initial,cuts,60.):
                edits.append(dict(clip=stem,initial=initial,**shot))
            for label,start,end,group in segments(seq,lambda r:r['weak_speaker']):
                hits=[float(r['time_s']) for r in group if r['selected']==label]
                turns.append(dict(clip=stem,initial=initial,target=label,start_s=start,end_s=end,
                                  tracked_ticks=sum(not r['target_untracked'] for r in group),
                                  matched_ticks=len(hits),already_on=group[0]['before']==label,
                                  first_match_s=hits[0] if hits else None))
            kinds=[
                ('主画面连续缺少人脸轨迹，检查空镜或遮挡',lambda r:r['selected'] if r['pgm_untracked'] else '',2.),
                ('发言标签所指机位缺人脸轨迹，勿强制切换',lambda r:r['weak_speaker'] if r['target_untracked'] else '',.5),
                ('发言机位有轨迹但未跟随，复核是否合理',lambda r:r['weak_speaker'] if not r['target_untracked']
                 and r['selected']!=r['weak_speaker'] else '',.5),
                ('三秒内回切，复核节奏',lambda r:r['selected'] if r['rapid']=='True' else '',.5)]
            for reason,key,minimum in kinds:
                for camera,start,end,group in segments(seq,key):
                    if end-start>=minimum:
                        issues.append(dict(clip=stem,initial=initial,event_in_s=start,event_out_s=end,
                                           relevant_camera=camera,program_at_start=group[0]['selected'],reason=reason))
    empty_output(output)
    files={}
    def write(name,items):
        if not items:
            return
        path=output/name
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        files[name]=dict(rows=len(items),sha256=digest_file(path))
    write('四种开场-优先复核.csv',issues)
    write('发言区间覆盖.csv',turns)
    write('A起播-优先复核.csv',[r for r in issues if r['initial']=='A'])
    rough=save_shots(output/'A起播-粗剪镜头表.csv',[r for r in edits if r['initial']=='A'])
    summary=dict(checkpoint_sha256=report['checkpoint_sha256'],timeline_sha256=report['timeline_sha256'],
                 files=files,rough_cut=rough,weak_turns_per_start=len(turns)//4,
                 covered_turns_mean=sum(t['matched_ticks']>0 for t in turns)/4,
                 already_on_mean=sum(t['already_on'] for t in turns)/4,
                 production_approved=False,execute_allowed=False,
                 note='Contiguous weak single-speaker runs, not expert cuts. Separate replays, no automatic TAKE.')
    atomic_json(output/'audit.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','review','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    for name,path in vars(args).items():
        allowed=['runs/v2','reports'] if name=='output' else ['runs/v2']
        if not any(path.resolve().is_relative_to(ROOT/base) for base in allowed):
            parser.error('Use project runs/v2; output may also use reports/')
    print(audit(args.inputs,args.review,args.output))
