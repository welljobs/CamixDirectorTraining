"""One shared waveform, anonymous window-local face tracks, no speaker IDs or individual RMS."""
from pathlib import Path
from types import SimpleNamespace
import importlib.metadata
import time

import numpy as np
import torch

from .media import audio_samples, video_samples
from .storage import digest_file

ASSETS = {
    'yunet.onnx':'8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
    'light-asd.model':'d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317',
}
FIELDS = ('av_recent','av_window','visual_recent','visual_window','detector','present')
SIZE = 320
WIDTH = len(FIELDS)
FPS = 25
SAMPLES = 16000


def identity():
    return dict(version=1, assets=ASSETS, fields=list(FIELDS), fps=FPS, window_s=1.,
                timing='trailing_window_at_audio_end_declared_offline',
                mix='equal_pcm_of_unique_tracks_before_inference',
                code={f:digest_file(Path(__file__).with_name(f)) for f in ('shared_asd_v2.py','light_asd_v2.py')},
                dependencies={k:importlib.metadata.version(k) for k in
                              ('torch','numpy','av','opencv-python-headless','python_speech_features','scipy')})


def asset_folder(root):
    root=Path(root).resolve()
    folder=root/'data/perception_v2/active-speaker'
    for name,sha in ASSETS.items():
        f=folder/name
        if not f.resolve().is_relative_to(root/'data') or not f.is_file() or digest_file(f)!=sha:
            raise ValueError('Missing or altered active speaker asset: '+name)
    return folder


def mix_pcm(waves,valid):
    """A missing known input invalidates the mix. No per-camera levels escape this boundary."""
    x=np.asarray(waves,np.float32)
    mask=np.asarray(valid)
    if (x.ndim!=3 or not len(x) or x.shape[:2]!=mask.shape or x.shape[-1]!=SAMPLES
            or not np.isfinite(x).all() or (np.abs(x)>1).any() or not np.isin(mask,[0,1]).all()):
        raise ValueError('Invalid PCM mix')
    good=mask.astype(bool).all(0)
    return x.mean(0)*good[:,None],good


def mixed_audio(root,cameras,ends):
    config=SimpleNamespace(sample_rate=SAMPLES,audio_samples=SAMPLES)
    waves=[]
    offsets={}
    for c in cameras:
        if not c['audio']:
            continue
        key=c['audio_sha256']
        if key in offsets:
            if offsets[key] != c['audio_offset_s']:
                raise ValueError('Conflicting offsets for a shared microphone')
            continue
        offsets[key]=c['audio_offset_s']
        waves.append(audio_samples(root/c['audio'],c['audio_offset_s'],ends,config))
    if not waves:
        raise ValueError('A shared soundtrack or mixable sources are required')
    return mix_pcm(*zip(*waves))


def _iou(a,b):
    lt=np.maximum(a[:2],b[:2])
    rb=np.minimum(a[:2]+a[2:4],b[:2]+b[2:4])
    area=float(np.prod(np.maximum(0.,rb-lt)))
    return area/max(1.,float(a[2]*a[3]+b[2]*b[3])-area)


def tracks(detections):
    """Track back from a recent face; reject ambiguity. No cross-window ID association."""
    ticks=sorted(detections)
    if not ticks or ticks[-1]!=24:
        return
    last=24 if len(detections[24]) else 20
    for face in detections.get(last,[]):
        track={last:face}
        at=last
        for i in reversed(ticks):
            if i>=last:
                continue
            if at-i>8:
                break
            options=[b for b in detections[i] if _iou(track[at],b)>.28]
            if len(options)>1:
                break
            if options:
                if sum(_iou(b,options[0])>.28 for b in detections[at])!=1:
                    break
                track[i]=options[0]
                at=i
        if at>4 or len(track)<5:
            continue
        stamps=sorted(track)
        boxes=np.stack([track[i] for i in stamps])
        centers=boxes[:,:2]+boxes[:,2:4]*.5
        side=np.median(boxes[:,2:4].max(1))
        if not 28<=side<=SIZE:
            continue
        xy=np.array([np.interp(np.arange(FPS),stamps,col) for col in centers.T]).T
        yield xy,side,float(boxes[:,-1].mean())


def crops(gray,track):
    import cv2
    centers,side,_=track
    # Equivalent geometry to the central half of the padded 1.4x reference face crop.
    width=max(1,round(side*.70))
    faces=np.empty((FPS,112,112),np.uint8)
    for j,(x,y) in enumerate(centers):
        tile=cv2.getRectSubPix(gray[j],(width,width),(float(x),float(y+side*.20)))
        faces[j]=cv2.resize(tile,(112,112))
    return faces


class SharedSpeaker:
    def __init__(self,root):
        import cv2
        from .light_asd_v2 import LightASD
        self.root=Path(root).resolve()
        folder=asset_folder(root)
        cv2.setNumThreads(1)
        self.detector=cv2.FaceDetectorYN.create(str(folder/'yunet.onnx'),'',(SIZE,SIZE),.72,.3,100)
        self.network=LightASD()
        self.network.load_state_dict(torch.load(folder/'light-asd.model',map_location='cpu',weights_only=True),strict=True)
        self.network.fuse()

    def detect(self,image):
        import cv2
        _,rows=self.detector.detect(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if rows is None:
            return []
        return [np.r_[row[:4],row[-1]] for row in rows if min(row[2:4])>=22][:4]

    @torch.inference_mode()
    def score(self,pcm,faces,owners,n):
        from python_speech_features import mfcc
        scores=np.zeros((len(pcm),n,WIDTH),np.float32)
        if not faces:
            return scores
        waves=[]
        for wave in pcm:
            # MFCC 25 ms frames every 10 ms; the last frame uses zero padding only.
            coefs=mfcc(np.pad((wave*32767).astype(np.int16),(0,240)),samplerate=SAMPLES)
            waves.append(coefs[:100])
        audio=self.network.model.audioEncoder(torch.from_numpy(np.stack(waves)).float())
        visual=self.network.model.visualEncoder(torch.from_numpy(np.stack(faces)).float())
        if not torch.isfinite(visual).all() or not torch.isfinite(audio).all():
            raise ValueError('Nonfinite ASD embeddings')
        for j,a in enumerate(audio):
            av,v=self.network.classify(a[None],visual)
            values=(torch.stack([z for signal in (av,v) for z in
                                (signal[:,-8:].mean(1),signal.mean(1))],1)*.5).clamp(-12,12).numpy()
            for row,(cam,confidence) in zip(values,owners):
                if not scores[j,cam,-1] or row[0]>scores[j,cam,0]:
                    scores[j,cam]=[*row,confidence,1.]
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite ASD scores')
        return scores

    def extract(self,cameras,cutoffs,duration,delayed=False,stop_file=None):
        """Decode in bounded blocks. Inference never reads frames or audio after each end."""
        cutoffs=np.asarray(cutoffs,np.float64)
        n=len(cameras)
        if (not 1<=n<=16 or cutoffs.ndim!=1 or not len(cutoffs) or not np.isfinite(cutoffs).all()
                or np.any(np.diff(cutoffs)<=0)):
            raise ValueError('Invalid ASD camera count or clock')
        lag=max([c['video_delay_s'] for c in cameras]+[c['audio_delay_s'] for c in cameras if c['audio']])
        ends=np.floor((cutoffs-lag+1e-8)*FPS)/FPS
        shape=(len(ends),n)
        result=dict(asd=np.zeros((*shape,WIDTH),np.float32),rms=np.zeros(len(ends),np.float32),
                    valid=np.zeros(len(ends),bool),end_s=ends,available_s=ends+lag)
        if delayed:
            result['delayed']=np.zeros_like(result['asd'])
        usable=np.flatnonzero((ends>=1.)&(ends<duration))
        start=time.monotonic()
        while len(usable):
            steps=usable[:8]
            steps=steps[ends[steps]-ends[steps[0]]<=4.]
            usable=usable[len(steps):]
            self._batch(cameras,ends[steps],steps,result,delayed,stop_file)
        result['elapsed_s']=time.monotonic()-start
        return result

    def _batch(self,cameras,ends,steps,result,delayed,stop):
        import cv2
        pcm,valid=mixed_audio(self.root,cameras,ends)
        if delayed:
            late,late_valid=mixed_audio(self.root,cameras,ends-.5)
        result['rms'][steps]=np.sqrt(np.mean(pcm[:,-4000:]**2,1))
        result['valid'][steps]=valid
        frames=np.rint(ends[:,None]*FPS).astype(int)+np.arange(-FPS,0)
        indices,loc=np.unique(frames,return_inverse=True)
        loc=loc.reshape(frames.shape)
        faces=[[] for _ in steps]
        owners=[[] for _ in steps]
        for slot,c in enumerate(cameras):
            if stop and Path(stop).exists():
                raise InterruptedError('Active speaker extraction stopped')
            # Seek from the first requested frame, not the start of the recording.
            images,ok,age=video_samples(self.root/c['video'],c['video_offset_s']+indices[0]/FPS,
                                         (indices-indices[0])/FPS,SIZE)
            gray=np.stack([cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images])
            boxes={}
            for j,positions in enumerate(loc):
                if not valid[j] or not ok[positions].all() or age[positions].max()>.1:
                    continue
                det={}
                for t in range(0,25,4):
                    idx=positions[t]
                    if idx not in boxes:
                        boxes[idx]=self.detect(images[idx])
                    det[t]=boxes[idx]
                for track in tracks(det):
                    faces[j].append(crops(gray[positions],track))
                    owners[j].append((slot,track[2]))
        for j,step in enumerate(steps):
            if stop and Path(stop).exists():
                raise InterruptedError('Active speaker extraction stopped')
            if not valid[j] or np.mean(pcm[j]**2)<1e-10:
                continue
            waves=[pcm[j]]
            if delayed and late_valid[j] and ends[j]>=1.5:
                waves.append(late[j])
            scores=self.score(waves,faces[j],owners[j],len(cameras))
            result['asd'][step]=scores[0]
            if len(waves)>1:
                result['delayed'][step]=scores[1]
