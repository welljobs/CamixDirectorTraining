"""The policy sees base visual features, five independent groups and their presence bits."""
import numpy as np

GROUPS = {'speech':384, 'speaker':4, 'action_objects':515, 'temporal':512, 'quality':6}
EXTRA_DIM = sum(GROUPS.values()) + len(GROUPS)
TIME_FIELDS = ('perception_end_s', 'perception_available_s')
HOP = 2.
PUBLICATION_DELAY = .5  # declared offline budget, not an RTC latency measurement


def slices(base):
    for i,(key,width) in enumerate(GROUPS.items()):
        yield key, slice(base,base+width), i-len(GROUPS)
        base += width


def validate_perception(arrays, spec, cutoff):
    visual = arrays['visual']
    base = spec['base_dim']
    mask = visual[..., -len(GROUPS):]
    if (spec['groups'] != GROUPS or visual.shape[-1]!=base+EXTRA_DIM
            or not np.isin(mask, [0,1]).all()):
        raise ValueError('Invalid perception layout or group masks')
    present = mask.any(-1)
    end, ready = (arrays[k] for k in TIME_FIELDS)
    if (np.any(present & ((end < HOP) | (ready < end+PUBLICATION_DELAY-1e-6)
            | (ready > cutoff+1e-6) | (cutoff-ready >= HOP+1e-6) | (arrays['video_mask']==0)))
            or np.any(~present & ((ready!=-1) | (end!=-1)))):
        raise ValueError('Stale, future or unpublished perception input')
    for key,sl,i in slices(base):
        if np.any(visual[...,sl][mask[...,i]==0] != 0):
            raise ValueError('Missing perception group must be zero: '+key)
