"""Training-only scene analysis for the AMI director. No validation or test frame extraction."""
from pathlib import Path

import numpy as np
import torch

from .ami_narrative_v2 import TIMES, sources
from .ami_shared_v2 import empty_output, read_shared
from .contracts_v2 import fingerprint, load_json
from .runtime import atomic_json
from .scene_probe_v2 import SceneProbe, identity
from .storage import digest_file


def training_packs(shared):
    return [p for p in shared['packs'] if p['split']=='train']


def prepare(root,inputs,output):
    shared,_ = read_shared(inputs)
    empty_output(output)
    torch.set_num_threads(4)
    probe = SceneProbe(root)
    records = {}
    for pack,cameras in sources(root,dict(packs=training_packs(shared))):
        stem = pack['stem']
        path = root/'data/ami_originals_576/prepared_224_4x60'/(stem+'.npz')
        with np.load(path,allow_pickle=False) as z:
            t,mask = z['times'],z['modality_mask'][:,:,0]
            ends = t[:,None]-z['media_age'][:,:,0]
        if not np.array_equal(t,TIMES) or not mask.all():
            raise ValueError('Expected complete development video')
        arrays = dict(times=t,video_mask=mask,video_end_s=ends,video_available_s=ends)
        target = output/(stem+'.json')
        atomic_json(target,probe.observe(cameras,arrays,0.))
        records[stem] = digest_file(target)
        print(stem,'training scene observations',len(t),flush=True)
    atomic_json(output/'training-scenes.json',dict(shared=fingerprint(shared),probe=probe.spec,
                records=records,production_approved=False,execute_allowed=False))


def read(output,shared):
    doc = load_json(output/'training-scenes.json')
    expected = {p['stem'] for p in training_packs(shared)}
    if (doc['shared']!=fingerprint(shared) or doc['probe']!=identity() or set(doc['records'])!=expected
            or doc['production_approved'] is not False or doc['execute_allowed'] is not False):
        raise ValueError('Training scene provenance mismatch')
    result = {}
    for stem in sorted(expected):
        path = output/(stem+'.json')
        if path.is_symlink() or digest_file(path)!=doc['records'][stem]:
            raise ValueError('Changed training scene observations')
        result[stem] = load_json(path)
        if len(result[stem])!=len(TIMES):
            raise ValueError('Incomplete training observations')
    return result
