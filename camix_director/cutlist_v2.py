"""Non-destructive, video-only edit suggestions. Time in seconds, exclusive out points."""
from pathlib import Path
import csv
from .contracts_v2 import validate_timeline
from .storage import digest_file


def shots(cameras,initial,cuts,duration):
    mapping={c['id']:c for c in cameras}
    validate_timeline(cuts,mapping,duration)
    current=initial
    start=0.
    for row in [*cuts,dict(time_s=duration,camera_id=None)]:
        stop=row['time_s']
        if row['camera_id']==current:
            continue
        if stop>start:
            camera=mapping[current]
            offset=camera['video_offset_s']
            if start+offset<0:
                raise ValueError('Shot begins before the video source')
            yield dict(event_in_s=start,event_out_s=stop,camera=current,source_in_s=start+offset,
                       source_out_s=stop+offset,source_video=camera['video'],video_sha256=camera['video_sha256'])
        start,current=stop,row['camera_id']


def save_shots(path,rows):
    """Keep user-provided paths and camera names inert in spreadsheet viewers."""
    path=Path(path)
    def cell(value):
        if isinstance(value,str) and value.lstrip().startswith(('=', '+', '-', '@')):
            return "'"+value
        return value
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:cell(v) for k,v in row.items()})
    return dict(file=path.name,sha256=digest_file(path),shots=len(rows),review_required=True,
                scope='video only; times in seconds; exclusive OUT; retain original continuous audio')
