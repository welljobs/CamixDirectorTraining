"""Offline Light-ASD inference over a *completed past window* only.

Adapted for Camix from Junhua-Liao/Light-ASD, commit ed38c232de5efe0261dbd68627c0ade7cdfe14eb
(model/Encoder.py, Classifier.py, Model.py and loss.py). Liao et al., CVPR 2023.
Copyright (c) 2023 Liao Junhua. MIT, see docs/third-party/Light-ASD-LICENSE.txt.
Only locally pinned weights are loaded. No executable code is downloaded.
"""
import torch
from torch import nn
from torch.nn import functional as F


class _Block(nn.Module):
    def __init__(self, cin, cout, visual):
        super().__init__()
        self.visual = visual
        layer, norm = (nn.Conv3d, nn.BatchNorm3d) if visual else (nn.Conv2d, nn.BatchNorm2d)
        self.spatial = 's' if visual else 'm'
        for k in (3, 5):
            for axis in (self.spatial, 't'):
                name = f'{axis}_{k}'
                temporal = axis == 't'
                kernel = ((k,1,1) if temporal else (1,k,k)) if visual else ((1,k) if temporal else (k,1))
                downsample = visual and not temporal and cin == 1
                conv = layer(cout if temporal else cin, cout, kernel, bias=False,
                             stride=(1,2,2) if downsample else 1, padding=tuple(i//2 for i in kernel))
                setattr(self, name, conv)
                setattr(self, 'bn_'+name, norm(cout, eps=.001))
        self.last = layer(cout, cout, 1, bias=False)
        self.bn_last = norm(cout, eps=.001)

    def fuse(self):
        for name in ('last','t_3','t_5',self.spatial+'_3',self.spatial+'_5'):
            bn='bn_'+name
            setattr(self, name, nn.utils.fuse_conv_bn_eval(getattr(self,name),getattr(self,bn)))
            setattr(self, bn, nn.Identity())

    def forward(self, x):
        def apply(name, data):
            return F.relu(getattr(self,'bn_'+name)(getattr(self,name)(data)),inplace=True)
        def branch(k):
            return apply('t_'+k,apply(self.spatial+'_'+k, x))
        return apply('last',branch('3')+branch('5'))


class _Encoder(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual
        self.block1 = _Block(1,32,visual)
        self.block2 = _Block(32,64,visual)
        self.block3 = _Block(64,128,visual)

    def forward(self, x):
        if self.visual:
            x = ((x[:,None]/255.-.4161)/.1688).contiguous(memory_format=torch.channels_last_3d)
        else:
            x = x[:,None].transpose(2,3)
        for block in (self.block1,self.block2):
            x = block(x)
            x = F.max_pool3d(x,(1,3,3),(1,2,2),(0,1,1)) if self.visual else F.max_pool2d(x,(1,3),(1,2),(0,1))
        x = self.block3(x)
        return (x.amax((-2,-1)) if self.visual else x.mean(2)).transpose(1,2)


class LightASD(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Module()
        self.model.visualEncoder=_Encoder(True)
        self.model.audioEncoder=_Encoder(False)
        self.model.GRU=nn.Module()
        self.model.GRU.gru_forward=nn.GRU(128,128,batch_first=True)
        self.model.GRU.gru_backward=nn.GRU(128,128,batch_first=True)
        for name in ('lossAV','lossV'):
            head=nn.Module()
            head.FC=nn.Linear(128,2)
            setattr(self,name,head)

    def fuse(self):
        self.eval()
        for m in list(self.modules()):
            if isinstance(m,_Block):
                m.fuse()
        return self

    def classify(self, audio, video):
        # Reversal is bounded to the supplied window. Never attach scores to earlier ticks.
        fwd,_ = self.model.GRU.gru_forward(video+audio)
        back,_ = self.model.GRU.gru_backward(F.gelu(fwd).flip(1))
        av = self.lossAV.FC(F.gelu(back.flip(1)))
        vision = self.lossV.FC(video)
        return av[...,1]-av[...,0], vision[...,1]-vision[...,0]

    def forward(self, mfcc, faces):
        return self.classify(self.model.audioEncoder(mfcc),self.model.visualEncoder(faces))
