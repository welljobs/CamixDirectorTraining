"""Ephemeral composition measurements on the unpadded part of a V2 video sample."""
from pathlib import Path
import importlib.metadata

import numpy as np

from .media import open_media, video_samples
from .shared_asd_v2 import ASSETS
from .storage import digest_file

SIZE = 224
TECH = ('detail', 'shadow', 'highlight', 'mid_error', 'contrast')
FRAME = TECH + ('luma', 'motion_known', 'background_shift', 'face_known', 'face_size',
                'center_x', 'eye_line', 'face_top', 'edge_crop', 'face_overlap', 'secondary_face',
                'turn', 'look_room', 'face_detail', 'background_edges', 'expression_known', 'mouth_change')
CUT = ('cut', 'light_delta', 'geometry_known', 'size_delta', 'eye_delta', 'similar_framing')
FIELDS = FRAME + CUT


def space():
    return dict(fields=list(FIELDS), size=SIZE, detector=ASSETS['yunet.onnx'],
                code={p: digest_file(Path(__file__).with_name(p)) for p in ('aesthetic_probe_v2.py', 'media.py')},
                versions={k: importlib.metadata.version(k) for k in ('av', 'numpy', 'opencv-python-headless')})


def picture(frame, width, height):
    """Inverse of media.video_samples letterboxing; never trim on pixel colour."""
    scale = SIZE / max(width, height)
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    x, y = (SIZE-w)//2, (SIZE-h)//2
    if min(w,h) < 16 or frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
        raise ValueError('Unexpected aesthetic frame geometry')
    return frame[y:y+h, x:x+w]


def technical(gray):
    import cv2
    mean = gray.mean()/255.
    # A saturating transform is less sensitive to one sharp edge than raw variance.
    detail = np.minimum(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), 48.).mean()
    return dict(detail=float(detail/(detail+5)), shadow=float((gray < 24).mean()),
                highlight=float((gray > 231).mean()), mid_error=float(abs(mean-.5)*2),
                contrast=min(float(gray.std()/80), 1.), luma=float(mean))


def background_shift(old, gray, mask):
    import cv2
    pts = cv2.goodFeaturesToTrack(old, 60, .02, 6, mask=mask)
    if pts is None:
        return None
    dst, ok, err = cv2.calcOpticalFlowPyrLK(old, gray, pts, None, winSize=(13,13), maxLevel=2)
    good = ((ok == 1) & (err < 18)).ravel()
    if good.sum() < 10:
        return None
    delta = (dst-pts)[good,0]
    center = np.median(delta, axis=0)
    if (np.linalg.norm(delta-center, axis=1) < 2.).mean() < .60:
        return None
    return min(1., float(np.linalg.norm(center)/(.06*max(gray.shape))))


def measure(rgb, faces, previous=None):
    """Faces are YuNet rows mapped into active pixels. No recognition, gaze or emotion labels."""
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    row = dict.fromkeys(FRAME, 0.)
    row.update(technical(gray))
    mask = np.full_like(gray, 255)
    primary = None
    boxes = []
    for face in (() if faces is None else faces):
        x, y, fw, fh = map(float, face[:4])
        left, top, right, bottom = max(0.,x), max(0.,y), min(x+fw,w), min(y+fh,h)
        if min(right-left, bottom-top) >= 10 and np.isfinite(face).all() and face[-1] >= .72:
            boxes.append(((right-left)*(bottom-top), (left,top,right,bottom), face))
            mask[int(top):int(bottom),int(left):int(right)] = 0
    boxes.sort(key=lambda b: -b[0])
    if boxes:
        area, (l,t,r,b), face = boxes[0]
        x, y = (l+r)/2/w, (b+t)/2/h
        size = (b-t)/h
        eyes = np.asarray(face[4:8]).reshape(2,2)
        eye_dist = max(1.,float(np.linalg.norm(eyes[1]-eyes[0])))
        turn = float(np.clip((face[8]-eyes[:,0].mean())/eye_dist, -.5, .5))
        mouth = float(np.linalg.norm(face[10:12]-face[12:14])/eye_dist)
        overlap = max((max(0.,min(r,x2)-max(l,x1))*max(0.,min(b,y2)-max(t,y1))/area
                       for _,(x1,y1,x2,y2),_ in boxes[1:]), default=0.)
        row.update(face_known=1., face_size=size, center_x=x, eye_line=float(np.clip(eyes[:,1].mean()/h,0,1)),
                   face_top=t/h, edge_crop=float(min(l,t,w-r,h-b) < .02*min(w,h)),
                   face_overlap=overlap, secondary_face=boxes[1][0]/area if len(boxes)>1 else 0.,
                   turn=.5+turn, look_room=.5+turn*(1-2*x),
                   face_detail=technical(gray[int(t):int(b),int(l):int(r)])['detail'])
        primary = (x,y,size,turn,mouth)
        if previous and previous[1]:
            ox,oy,os,ot,om = previous[1]
            if (abs(x-ox)+abs(y-oy)<.10 and .8<size/os<1.25 and abs(turn-ot)<.12
                    and eye_dist>=8):
                row.update(expression_known=1., mouth_change=min(1.,abs(mouth-om)*4))
    background = mask > 0
    if background.any():
        row['background_edges'] = float((cv2.Canny(gray,60,120)[background]>0).mean())
    if previous:
        shift = background_shift(previous[0],gray,mask)
        if shift is not None:
            row.update(motion_known=1., background_shift=shift)
    return row, (gray, primary)


def transition(before, after):
    """Only actual adjacent PGM samples, never the outgoing camera at a future tick."""
    out = dict.fromkeys(CUT,0.)
    if before is not None and after is not None:
        out.update(cut=1., light_delta=abs(before['luma']-after['luma']))
        if before['face_known'] and after['face_known']:
            d = abs(before['face_size']-after['face_size'])
            eye = abs(before['eye_line']-after['eye_line'])
            out.update(geometry_known=1., size_delta=d, eye_delta=eye,
                       similar_framing=float(d<.06 and eye<.06 and abs(before['center_x']-after['center_x'])<.1))
    return out


class AestheticProbe:
    def __init__(self, root, detector=None):
        self.root = Path(root).resolve()
        if detector is None:
            import cv2
            p = self.root/'data/perception_v2/active-speaker/yunet.onnx'
            if not p.resolve().is_relative_to(self.root/'data') or not p.is_file() or digest_file(p)!=ASSETS[p.name]:
                raise ValueError('Missing or altered local YuNet weights')
            detector = cv2.FaceDetectorYN.create(str(p),'',(320,320),.72,.3,100)
        self.detector = detector
        self.dimensions = {}
        self.previous = {}

    def sample(self, key, frame, end, age, dimensions):
        import cv2
        last, state = self.previous.get(key, (-np.inf, None))
        if not np.isfinite([end,age]).all() or age < 0 or age > .25 or end <= last+1e-6:
            self.previous[key] = (last, None)
            return None
        rgb = picture(frame, *dimensions)
        scaled = cv2.resize(frame,(320,320))
        _, faces = self.detector.detect(cv2.cvtColor(scaled,cv2.COLOR_RGB2BGR))
        if faces is not None:
            faces = faces.copy()
            faces[:,:14] *= SIZE/320
            faces[:,[0,4,6,8,10,12]] -= (SIZE-rgb.shape[1])//2
            faces[:,[1,5,7,9,11,13]] -= (SIZE-rgb.shape[0])//2
        row, state = measure(rgb, faces, state if end-last <= .8 else None)
        self.previous[key] = (end, state)
        return row

    def observe(self, cameras, arrays, delay, stop_file=None):
        times = arrays['times']
        for start in range(0,len(times),16):
            indices = np.arange(start,min(len(times),start+16))
            block = [{} for _ in indices]
            for k,cam in enumerate(cameras):
                if stop_file and Path(stop_file).exists():
                    raise InterruptedError('Aesthetic processing stopped')
                key = cam['id']
                path = self.root/cam['video']
                slots = np.flatnonzero(arrays['video_mask'][indices,k]>.5)
                if not len(slots):
                    self.previous.pop(key,None)
                    continue
                if path not in self.dimensions:
                    with open_media(path) as source:
                        stream = source.streams.video[0]
                        self.dimensions[path] = (stream.width,stream.height)
                used = indices[slots]
                target = times[used]+delay-cam['video_delay_s']
                frames,mask,age = video_samples(path,cam['video_offset_s']+target[0],target-target[0],SIZE)
                ends = arrays['video_end_s'][used,k]
                ready = arrays['video_available_s'][used,k]
                if (not mask.all() or not np.allclose(target-age,ends,atol=1e-5,rtol=0)
                        or (ends>ready+1e-6).any() or (ready>times[used]+delay+1e-6).any()):
                    raise ValueError('Aesthetic frame clock mismatch or future input')
                for j,slot in enumerate(slots):
                    if slot != (slots[j-1]+1 if j else 0):
                        self.previous.pop(key,None)
                    row = self.sample(key,frames[j],float(ends[j]),float(age[j]),self.dimensions[path])
                    if row is not None:
                        block[slot][key] = row
                if slots[-1] != len(indices)-1:
                    self.previous.pop(key,None)
            yield from block
