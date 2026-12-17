"""Bounded frame-only scene observations; no audio, face recognition or saved images."""
from pathlib import Path
import importlib.metadata
import numpy as np
import torch

from .media import video_samples
from .shared_asd_v2 import ASSETS as SPEAKER
from .storage import digest_file
from .weights_v2 import ASSETS as PERCEPTION

ASSETS={'assets/ssdlite.pth':PERCEPTION['ssdlite.pth'],'active-speaker/yunet.onnx':SPEAKER['yunet.onnx']}
FORMAT='camix_scene_observation_v1'
QUALITY=('ok','black','white','low_detail','missing')


def identity():
    return dict(format=FORMAT,assets=ASSETS,code=digest_file(Path(__file__)),
                decoder=digest_file(Path(__file__).with_name('media.py')),
                dependencies={k:importlib.metadata.version(k) for k in
                              ('torch','torchvision','opencv-python-headless','numpy','av')})


def inspect_frame(image):
    # Exclude letterbox padding when judging blackouts / implausible detail.
    core=image[64:256,64:256].astype(np.float32).mean(-1)
    if (core<12).mean()>.985:
        return 'black'
    if (core>244).mean()>.985:
        return 'white'
    if core.std()<4:
        return 'low_detail'
    return 'ok'


class SceneProbe:
    def __init__(self,root):
        import cv2
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large
        self.root=Path(root).resolve()
        folder=self.root/'data/perception_v2'
        for name,digest in ASSETS.items():
            p=folder/name
            if not p.resolve().is_relative_to(folder) or not p.is_file() or digest_file(p)!=digest:
                raise ValueError('Missing/altered offline scene weights: '+name)
        self.people=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
        self.people.load_state_dict(torch.load(folder/'assets/ssdlite.pth',map_location='cpu',weights_only=True))
        self.people.eval()
        self.faces=cv2.FaceDetectorYN.create(str(folder/'active-speaker/yunet.onnx'),'',(320,320),.5,.3,100)
        self.spec=identity()

    @torch.inference_mode()
    def score(self,frames):
        import cv2
        if not len(frames):
            return []
        batch=[torch.from_numpy(x).permute(2,0,1).float()/255 for x in frames]
        predictions=self.people(batch)
        scores=[]
        for image,p in zip(frames,predictions):
            # COCO class 1: person. Ignore tiny background detections.
            boxes=p['boxes']
            area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
            people=p['scores'][(p['labels']==1)&(area>=.025*320**2)]
            person=float(people.max()) if len(people) else 0.
            _,rows=self.faces.detect(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
            face=max((float(x[-1]) for x in rows if min(x[2:4])>=20),default=0.) if rows is not None else 0.
            if not (0<=person<=1 and 0<=face<=1):
                raise ValueError('Invalid scene confidence')
            scores.append((round(person,6),round(face,6)))
        return scores

    def observe(self,cameras,arrays,delay,stop_file=None):
        """Use exactly the frames bound to the policy's visual cache, including camera delays."""
        t=np.asarray(arrays['times'])
        result=[dict(format=FORMAT,cameras={}) for _ in t]
        for k,camera in enumerate(cameras):
            for first in range(0,len(t),16):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Scene analysis stopped')
                indices=np.arange(first,min(first+16,len(t)))
                use=arrays['video_mask'][indices,k]>0
                for j in indices[~use]:
                    result[j]['cameras'][camera['id']]=dict(frame_s=-1.,available_s=-1.,quality='missing',person=0.,face=0.)
                indices=indices[use]
                if not len(indices):
                    continue
                effective=t[indices]+delay-camera['video_delay_s']
                start=max(0.,float(effective[0]))
                frames,valid,ages=video_samples(self.root/camera['video'],camera['video_offset_s']+start,effective-start,320)
                ends=arrays['video_end_s'][indices,k]
                if not valid.all() or not np.allclose(effective-ages,ends,rtol=0,atol=1e-5):
                    raise ValueError('Scene frame does not match visual cache')
                quality=[inspect_frame(f) for f in frames]
                it=iter(self.score([f for f,q in zip(frames,quality) if q=='ok']))
                for j,end,q in zip(indices,ends,quality):
                    person,face=next(it) if q=='ok' else (0.,0.)
                    result[j]['cameras'][camera['id']]=dict(frame_s=float(end),
                        available_s=float(arrays['video_available_s'][j,k]),quality=q,person=person,face=face)
        return result
