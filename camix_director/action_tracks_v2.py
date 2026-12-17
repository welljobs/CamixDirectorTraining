"""One causal episode, no camera IDs or transcript targets in the trainable features."""
from pathlib import Path

import numpy as np

from .action_probe_v2 import identity as detector_identity,overlap,area
from .storage import digest_file

FIELDS=('primary','size','height','extra','extra_size','extra_height','continuity',
        'motion','peak_motion','extra_motion','prop','other_vacant','colour_support','age')


def feature_spec():
    return dict(probe=detector_identity(),fields=list(FIELDS),tracks=digest_file(Path(__file__)))


class BodyView:
    def __init__(self):
        self.last=self.gray=self.secondary=self.empty_since=self.anchor=self.seen=None
        self.since=0.
        self.count=0
        self.vacant=False

    def observe(self,end,people,prop,gray):
        delta=np.zeros_like(gray) if self.gray is None else np.abs(gray-self.gray)
        self.last,self.gray=end,gray
        main,score,colour=people[0] if people else ((0.,)*4,0.,None)
        extra,strength,appearance=people[1] if len(people)>1 else ((0.,)*4,0.,None)
        if score>=.45 and area(main)>.065 and colour is not None:
            self.anchor,self.seen=colour,end
        if not people or max(s for _,s,_ in people)<.2:
            if self.empty_since is None:
                self.empty_since=end
            self.vacant=end-self.empty_since>=1.5-1e-6
        else:
            self.empty_since=None
            self.vacant=False
        if self.seen is not None and end-self.seen>10:
            self.anchor=self.seen=None
        if strength:
            if self.secondary is None or overlap(extra,self.secondary)<.25*max(area(extra),area(self.secondary)):
                self.since,self.count=end,0
            self.count+=1
            self.secondary=extra
        else:
            self.secondary=None
            self.count=0
        moving=0.
        if strength:
            x,y,r,b=[int(80*v) for v in extra]
            roi=delta[y:b,x:r]
            if roi.size:
                moving=float(roi.mean())
        tiles=delta.reshape(8,10,8,10).mean((1,3))
        duration=end-self.since if strength else 0.
        values=[score,area(main),main[3]-main[1],strength,area(extra),extra[3]-extra[1],
                min(1.,duration/2),float(delta.mean())/30.,float(tiles.max())/100.,moving/50.,prop,0.,0.,0.]
        return values,appearance


class ActionTracks:
    def __init__(self,ids):
        self.ids=tuple(ids)
        self.views={}
        self.last=None

    def step(self,t,block):
        if self.last is not None and t<=self.last:
            raise ValueError('Non-increasing activity clock')
        if self.last is not None and t-self.last>1.01:
            self.views.clear()
        self.last=t
        x=np.zeros((len(self.ids),len(FIELDS)),np.float32)
        valid=np.zeros(len(self.ids),bool)
        extra={}
        links={}
        for k,c in enumerate(self.ids):
            if c not in block:
                self.views.pop(c,None)
                continue
            end,*observation=block[c]
            v=self.views.setdefault(c,BodyView())
            if v.last is not None:
                if end<v.last:
                    raise ValueError('Reversed video capture')
                if end==v.last:
                    continue
                if end-v.last>1.01:
                    v=self.views[c]=BodyView()
            values,extra[c]=v.observe(end,*observation)
            x[k]=values
            valid[k]=True
        vacant=[c for c,ok in zip(self.ids,valid) if ok and self.views[c].vacant]
        visitors=[c for c,ok in zip(self.ids,valid) if ok and self.views[c].count>=2]
        for i,c in enumerate(self.ids):
            if not valid[i]:
                continue
            empty=[s for s in vacant if s!=c]
            x[i,-3]=bool(empty)
            if not empty or c not in visitors or extra[c] is None:
                continue
            if len(empty)!=1 or len(visitors)!=1:
                links[c]=dict(kind='ambiguous')
                continue
            source=empty[0]
            old=self.views[source]
            link=dict(kind='vacancy_context',vacant_camera=source)
            if old.anchor is not None and 0<=self.views[c].last-old.seen<=10:
                similarity=float(old.anchor@extra[c])
                x[i,-2:]=[similarity,1.-(self.views[c].last-old.seen)/10.]
                if similarity>=.8:
                    link.update(kind='possible_transfer',colour_similarity=round(similarity,4))
            links[c]=link
        return np.clip(x,0.,1.),valid,links
