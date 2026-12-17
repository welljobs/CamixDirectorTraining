"""Ephemeral body tracks for fixed multicamera interviews. No face/identity database."""
from pathlib import Path
import importlib.metadata

import numpy as np
import torch

from .media import video_samples
from .storage import digest_file
from .weights_v2 import ASSETS

# COCO portable objects; a whiteboard itself is NOT one of these classes.
PROPS={27,28,31,32,33,37,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,
       57,58,59,60,61,64,65,67,72,73,74,75,76,77,78,84,87}


def identity():
    return dict(code=digest_file(Path(__file__)),detector=ASSETS['ssdlite.pth'],
                decoder=digest_file(Path(__file__).with_name('media.py')),
                dependencies={k:importlib.metadata.version(k) for k in ('torch','torchvision','numpy','av')})


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def overlap(a,b):
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))


def appearance(frame,box):
    # Coarse clothing colour only, computed below the upper half of the detection.
    x,y,r,b=box
    w,h=r-x,b-y
    pixels=frame[int((y+.52*h)*320):int((y+.88*h)*320),int((x+.25*w)*320):int((r-.25*w)*320)]
    if pixels.size==0:
        return None
    rgb=pixels.reshape(-1,3).astype('int32')//64
    hist=np.bincount(rgb@np.array([16,4,1]),minlength=64)
    return np.sqrt(hist/hist.sum())


def detections(frame,prediction):
    people=[]
    prop=0.
    for score,label,xy in zip(prediction['scores'].tolist(),prediction['labels'].tolist(),
                              prediction['boxes'].tolist()):
        box=tuple(max(0.,min(1.,x/320)) for x in xy)
        if label in PROPS and area(box)>=.006:
            prop=max(prop,score)
        if label!=1 or score<.12 or area(box)<.012:
            continue
        if any(overlap(box,p[0])>.55*min(area(box),area(p[0])) for p in people):
            continue
        if len(people)<4:
            people.append((box,score,appearance(frame,box)))
    people.sort(key=lambda p:area(p[0])*p[1],reverse=True)
    # Small grayscale samples for local motion, held only until the next capture.
    gray=frame[::4,::4].mean(-1).astype('float32')
    return people,prop,gray


class ActionProbe:
    def __init__(self,root,detector=None):
        self.root=Path(root).resolve()
        if detector is None:
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
            path=self.root/'data/perception_v2/assets/ssdlite.pth'
            if not path.resolve().is_relative_to(self.root/'data/perception_v2') or digest_file(path)!=ASSETS['ssdlite.pth']:
                raise ValueError('Missing or altered SSDLite')
            detector=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
            detector.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.detector=detector.eval()

    @torch.inference_mode()
    def observe(self,cameras,arrays,delay,stop_file=None):
        """Stream bounded batches; yield only observations for the matching decision tick."""
        times=np.asarray(arrays['times'])
        for start in range(0,len(times),16):
            indices=np.arange(start,min(len(times),start+16))
            block=[{} for _ in indices]
            for k,cam in enumerate(cameras):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Activity observation stopped')
                slots=np.flatnonzero(arrays['video_mask'][indices,k]>.5)
                if not len(slots):
                    continue
                used=indices[slots]
                target=times[used]+delay-cam['video_delay_s']
                offset=cam['video_offset_s']+target[0]
                frames,mask,age=video_samples(self.root/cam['video'],offset,target-target[0],320)
                ends=arrays['video_end_s'][used,k]
                if (not mask.all() or not np.allclose(target-age,ends,rtol=0,atol=1e-5)
                        or np.any(ends>arrays['video_available_s'][used,k]+1e-6)
                        or np.any(arrays['video_available_s'][used,k]>times[used]+delay+1e-6)):
                    raise ValueError('Activity frame clock mismatch or future input')
                preds=self.detector([torch.from_numpy(f).permute(2,0,1).float()/255 for f in frames])
                for j,end,frame,pred in zip(slots,ends,frames,preds):
                    block[j][cam['id']]=(float(end),*detections(frame,pred))
            yield from block
