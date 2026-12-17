"""Offline CPU perception using pinned local inference assets. No detector or ASR network calls."""
from pathlib import Path
from types import SimpleNamespace
import importlib.metadata
import time

import numpy as np
import torch

from .media import audio_samples, video_samples
from .perception_schema_v2 import GROUPS, EXTRA_DIM, HOP, PUBLICATION_DELAY, slices
from .storage import digest_file
from .weights_v2 import ASSETS


def verify_assets(root):
    directory = Path(root).resolve()/'data/perception_v2/assets'
    for name, digest in ASSETS.items():
        path = directory/name
        if (not path.resolve().is_relative_to(Path(root).resolve()/'data')
                or not path.is_file() or digest_file(path)!=digest):
            raise ValueError('Missing or altered local perception asset: '+name)
    # Do not allow loaders to implicitly read unpinned extra model files.
    for sub in ('text','whisper'):
        if any(str(p.relative_to(directory)) not in ASSETS for p in (directory/sub).iterdir()):
            raise ValueError('Unexpected file in pinned model directory '+sub)
    return directory


def specification(base_dim, language):
    import cv2
    if language not in ('auto','zh','en'):
        raise ValueError('Choose auto, zh or en')
    return dict(version=1, groups=GROUPS, order=list(GROUPS), base_dim=base_dim, assets=ASSETS,
                language=language, audio='equal_mix_of_available_declared_tracks',
                window_s=HOP, publication_delay_s=PUBLICATION_DELAY, timing='declared_offline_only',
                detector=digest_file(Path(cv2.data.haarcascades)/'haarcascade_frontalface_default.xml'),
                code={f:digest_file(Path(__file__).with_name(f)) for f in
                      ('perception_v2.py','perception_schema_v2.py','syncnet_v2.py','weights_v2.py')},
                versions={name:importlib.metadata.version(name) for name in
                          ('faster-whisper','ctranslate2','transformers','safetensors','torchvision',
                           'opencv-python-headless','python_speech_features','scipy','tokenizers')})


def intersection(a,b):
    x,y,w,h=a
    u,v,s,t=b
    overlap=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v))
    return overlap/max(w*h+s*t-overlap,1)


def face_tracks(detector, gray):
    # Anonymous tracks over this window only. Ignore ambiguous matches and partial tracks.
    samples = list(range(0,len(gray),5))
    detections=[]
    for i in samples:
        boxes = detector.detectMultiScale(gray[i],scaleFactor=1.1,minNeighbors=4,minSize=(30,30))
        detections.append(sorted([tuple(map(int,b)) for b in boxes],key=lambda b:-b[2]*b[3])[:4])
    tracks=[[b] for b in detections[0]]
    for boxes in detections[1:]:
        matched=[]
        for track in tracks:
            candidates=[b for b in boxes if intersection(track[-1],b)>.3]
            if len(candidates)==1 and sum(intersection(tr[-1],candidates[0])>.3 for tr in tracks)==1:
                matched.append(track+[candidates[0]])
        tracks=matched
    for track in tracks:
        yield np.stack([np.interp(np.arange(len(gray)),samples,a) for a in np.array(track).T],1)


def crop_face(image, box):
    import cv2
    x,y,w,h=box
    radius=max(w,h)*.5
    center=(x+w*.5,y+h*.5+radius*.3)
    patch=cv2.getRectSubPix(image,(int(2.6*radius),int(2.6*radius)),center)
    return cv2.resize(patch,(224,224))[:,:,::-1]  # SyncNet uses BGR at byte scale


class Perception:
    def __init__(self,root,language='auto'):
        from faster_whisper import WhisperModel
        from transformers import AutoTokenizer, AutoModel
        from torchvision.models.video import r3d_18, R3D_18_Weights
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        import cv2
        from .syncnet_v2 import SyncNet
        self.root=Path(root).resolve()
        path=verify_assets(root)
        self.language=language
        self.asr=WhisperModel(str(path/'whisper'),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
        self.tokenizer=AutoTokenizer.from_pretrained(path/'text',local_files_only=True,trust_remote_code=False)
        self.text=AutoModel.from_pretrained(path/'text',local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        self.face=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
        if self.face.empty():
            raise ValueError('Missing OpenCV face detector')
        self.sync=SyncNet()
        self.video=r3d_18(weights=None)
        self.objects=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
        for net,name in [(self.sync,'syncnet.model'),(self.video,'r3d.pth'),(self.objects,'ssdlite.pth')]:
            net.load_state_dict(torch.load(path/name,map_location='cpu',weights_only=True),strict=True)
            net.eval()
        self.action_labels=R3D_18_Weights.DEFAULT.meta['categories']
        self.object_labels=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT.meta['categories']
        self.preprocess=R3D_18_Weights.DEFAULT.transforms()
        self.backbone=torch.nn.Sequential(*list(self.video.children())[:-1]).eval()

    @torch.inference_mode()
    def speech(self,pcm):
        if pcm is None or np.sqrt(np.mean(pcm**2))<1e-4:
            return None,''
        segments,_=self.asr.transcribe(pcm,language=None if self.language=='auto' else self.language,
              beam_size=1,condition_on_previous_text=False,temperature=0.,without_timestamps=True)
        text=' '.join(s.text.strip() for s in segments if s.no_speech_prob<.6 and s.avg_logprob>=-1.).strip()
        if not text:
            return None,''
        tokens=self.tokenizer(text,return_tensors='pt',max_length=128,truncation=True)
        hidden=self.text(**tokens).last_hidden_state
        mask=tokens['attention_mask'].unsqueeze(-1)
        vector=(hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
        return torch.nn.functional.normalize(vector)[0].numpy(),text

    @torch.inference_mode()
    def audio_vectors(self,pcm):
        from python_speech_features import mfcc
        if pcm is None or np.sqrt(np.mean(pcm[-32000:]**2))<1e-4:
            return None
        coefficients=mfcc((pcm[-32000:]*32767).astype(np.int16),samplerate=16000).T
        windows=np.stack([coefficients[:,i*4:i*4+20] for i in range(45)])
        return self.sync.forward_aud(torch.from_numpy(windows[:,None]).float())

    @torch.inference_mode()
    def associate(self,images,gray,audio):
        if audio is None:
            return None,[]
        tracks=[]
        for track in face_tracks(self.face,gray):
            patches=np.stack([crop_face(im,b) for im,b in zip(images,track)])
            starts=range(5,40,3)
            lips=torch.from_numpy(np.stack([patches[i:i+5] for i in starts])).permute(0,4,1,2,3).float()
            v=self.sync.forward_lip(lips)
            distances=torch.stack([(v-audio[[i+lag for i in starts]]).norm(dim=1).mean() for lag in range(-5,6)])
            confidence=float(distances.median()-distances[5])
            tracks.append(dict(box=(track[-1]/images.shape[1]).tolist(),zero_lag_distance=float(distances[5]),
                               best_lag_frames=int(distances.argmin())-5,zero_lag_margin=confidence))
        if not tracks:
            return None,[]
        best=max(tracks,key=lambda row:row['zero_lag_margin'])
        return np.array([best['zero_lag_distance']/20,best['zero_lag_margin'],
                         best['best_lag_frames']/5,len(tracks)/4],np.float32),tracks

    @torch.inference_mode()
    def camera(self,images,audio):
        import cv2
        gray=np.stack([cv2.cvtColor(i,cv2.COLOR_RGB2GRAY) for i in images])
        speaker,tracks=self.associate(images,gray,audio)
        # 16 ordered frames at approximately 15 Hz ending at the final observed frame.
        clip=images[np.rint(np.linspace(len(images)-26,len(images)-1,16)).astype(int)]
        video=self.preprocess(torch.from_numpy(clip).permute(0,3,1,2))[None]
        pooled=self.backbone(video).flatten(1)
        action=self.video.fc(pooled)[0].softmax(0)
        temporal=torch.nn.functional.normalize(pooled)[0].numpy()
        image=torch.from_numpy(images[-1]).permute(2,0,1).float()/255
        detections=self.objects([image])[0]
        scores=np.zeros(91,np.float32)
        geometry=np.zeros((4,6),np.float32)
        objects=[]
        for idx,conf,rect in zip(detections['labels'].tolist(),detections['scores'].tolist(),detections['boxes'].tolist()):
            if conf<.25 or self.object_labels[idx]=='N/A':
                continue
            scores[idx]=max(scores[idx],conf)
            if len(objects)<4:
                box=[float(x/images.shape[1]) for x in rect]
                geometry[len(objects)]=[idx/90,conf,*box]
                objects.append(dict(label=self.object_labels[idx],confidence=conf,box=box))
        last=gray[-1]
        technical=np.array([last.mean()/255,last.std()/128,(last<12).mean(),(last>243).mean(),
                            np.log1p(cv2.Laplacian(last,cv2.CV_32F).var())/10,
                            cv2.absdiff(last,gray[-2]).mean()/255],np.float32)
        features=dict(speaker=speaker,action_objects=np.concatenate((action.numpy(),scores,geometry.flatten())),
                      temporal=temporal,quality=technical)
        return features,dict(tracks=tracks,objects=objects,
                actions=[dict(label=self.action_labels[i],score=float(action[i])) for i in action.topk(3).indices.tolist()])

    def window(self,cameras,end):
        start=time.monotonic()
        size=round(min(end,6)*16000)
        config=SimpleNamespace(audio_samples=size,sample_rate=16000)
        waves=[]
        for c in cameras:
            if c['audio']:
                x,valid=audio_samples(self.root/c['audio'],c['audio_offset_s']+end,np.array([0.]),config)
                if valid[0]:
                    waves.append(x[0])
        pcm=np.mean(waves,axis=0) if waves else None
        speech,transcript=self.speech(pcm)
        audio=self.audio_vectors(pcm)
        output=np.zeros((len(cameras),EXTRA_DIM),np.float32)
        records=[]
        for n,c in enumerate(cameras):
            frames,valid,ages=video_samples(self.root/c['video'],c['video_offset_s']+end-HOP,np.arange(50)/25,320)
            if not valid.all() or ages.max()>.1:
                records.append(dict(missing_video=True))
                continue
            features,record=self.camera(frames,audio)
            features['speech']=speech
            for name,sl,i in slices(0):
                if features[name] is not None:
                    output[n,sl]=features[name]
                    output[n,i]=1
            records.append(record)
        return output,dict(end_s=end,transcript=transcript,cameras=records,compute_seconds=time.monotonic()-start)


class WindowStream:
    """At a decision only release a whole historical window after all declared delays."""
    def __init__(self,backend,cameras):
        self.backend=backend
        self.cameras=cameras
        self.lag=max([c['video_delay_s'] for c in cameras]+[c['audio_delay_s'] for c in cameras if c['audio']])+PUBLICATION_DELAY
        self.last=None
        self.value=None

    def append(self,arrays,delay,record,stop_file=None):
        count,n=arrays['video_mask'].shape
        added=np.zeros((count,n,EXTRA_DIM),np.float32)
        end_times=np.full((count,n),-1.,np.float64)
        for j,t in enumerate(arrays['times']):
            if stop_file and Path(stop_file).exists():
                raise InterruptedError('Perception stopped at window boundary')
            end=float(np.floor((t+delay-self.lag+1e-8)/HOP)*HOP)
            if end<HOP:
                continue
            if self.last!=end:
                self.value,meta=self.backend.window(self.cameras,end)
                self.last=end
                record(dict(meta,available_s=end+self.lag))
            added[j]=self.value*arrays['video_mask'][j,:,None]
            end_times[j,added[j,:,-len(GROUPS):].any(-1)]=end
        arrays['visual']=np.concatenate([arrays['visual'],added],-1)
        arrays['perception_end_s']=end_times
        arrays['perception_available_s']=np.where(end_times<0,-1.,end_times+self.lag)
