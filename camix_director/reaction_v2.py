"""Offline reviewer hints only. No face embeddings, emotion labels or steering of cuts."""
from pathlib import Path

import numpy as np

from .media import video_samples
from .shared_asd_v2 import ASSETS
from .storage import digest_file


def motion_amplitude(window):
    """Single-face down/up relative to eye line, in eye-distance units, or no evidence."""
    if len(window)!=7 or any(point is None for point in window):
        return None
    # Reject scale jumps, pans, changes in yaw, and missing or duplicated samples.
    t,x,y,span,yaw,pitch=np.asarray(window,dtype=float).T
    if (not np.isfinite(window).all() or np.any(np.diff(t)<.04) or np.any(np.diff(t)>.21)
            or span.min()<14 or span.max()>span.min()*1.18
            or np.ptp(x)>.35*span.mean() or np.ptp(yaw)>.22 or np.abs(yaw).max()>.55):
        return None
    # Require a reversal in both face position and relative geometry. Translation alone
    # (e.g. a camera bump) does not change relative nose position.
    pitch_excursion=pitch[2:5]-max(pitch[0],pitch[-1])
    vertical=(y[2:5]-max(y[0],y[-1]))/span.mean()
    return round(max(0.,float(np.minimum(pitch_excursion,vertical).max())),4)


class ReactionProbe:
    """Look back 750 ms from each available video sample. Never write landmarks or RGB."""
    def __init__(self,root):
        import cv2
        self.root=Path(root).resolve()
        path=self.root/'data/perception_v2/active-speaker/yunet.onnx'
        if not path.resolve().is_relative_to(self.root/'data/perception_v2') or digest_file(path)!=ASSETS['yunet.onnx']:
            raise ValueError('Reaction detector changed')
        self.detector=cv2.FaceDetectorYN.create(str(path),'',(320,320),.72,.3,100)

    def point(self,image,end):
        import cv2
        _,rows=self.detector.detect(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if rows is None or len(rows)!=1 or rows[0,-1]<.8:
            return None
        left,right,nose=rows[0,4:10].reshape(3,2).astype(float)
        center=(left+right)*.5
        vector=right-left
        span=float(np.linalg.norm(vector))
        if span<14 or vector[0]<.88*span:
            return None
        offset=(nose-center)/span**2
        return (end,*center,span,offset@vector,offset@np.array([-vector[1],vector[0]]))

    def observe(self,cameras,arrays,delay,stop_file=None):
        times=np.asarray(arrays['times'])
        result=[{} for _ in times]
        for slot,camera in enumerate(cameras):
            cid=camera['id']
            for first in range(0,len(times),16):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Reaction review stopped')
                indices=np.arange(first,min(first+16,len(times)))
                effective=times[indices]+delay-camera['video_delay_s']
                valid=(arrays['video_mask'][indices,slot]>0)&(effective>=.75)
                indices=indices[valid]
                if not len(indices):
                    continue
                # Sample relative to the nominal decision frame; verify decoded PTS against
                # the existing cache, including when the file frame rate is irregular.
                grid=effective[valid,None]-np.arange(6,-1,-1)/8.
                wanted,lookup=np.unique(grid.ravel(),return_inverse=True)
                frames,mask,ages=video_samples(self.root/camera['video'],camera['video_offset_s']+wanted[0],
                                              wanted-wanted[0],320)
                ends=wanted-ages
                lookup=lookup.reshape(grid.shape)
                if not np.allclose(ends[lookup[:,-1]],arrays['video_end_s'][indices,slot],rtol=0,atol=1e-5):
                    raise ValueError('Reaction frames differ from the cached video')
                points=[self.point(img,end) if ok else None for img,end,ok in zip(frames,ends,mask)]
                for i,row in zip(indices,lookup):
                    value=motion_amplitude([points[j] for j in row])
                    if value is not None:
                        result[i][cid]=value
        return result
