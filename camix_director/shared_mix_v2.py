"""Offline shared-track cache adapter. Do not reuse aligned microphone data as speaker evidence."""
from pathlib import Path

import numpy as np
import torch

from .annotations_v2 import bind_media
from .contracts_v2 import fingerprint
from .features_v2 import _cache_directory, cache_header, iter_features
from .prepare_v2 import validate_index
from .runtime import atomic_json, file_lock
from .shared_asd_v2 import WIDTH, identity, SharedSpeaker, asset_folder
from .storage import digest_file


def validate_shared(arrays, cutoff):
    """Run before padding or per-camera health filtering, including on shadow packets."""
    shape = arrays['video_mask'].shape
    v = arrays['visual']
    if len(shape) != 2 or v.ndim != 3 or v.shape[:2]!=shape or v.shape[-1]<=WIDTH:
        raise ValueError('Invalid shared speaker dimensions')
    for name in ('audio_mask','audio_rms','audio_end_s','audio_available_s'):
        a = arrays[name]
        if a.shape != shape or not np.isfinite(a).all() or (a != a[:,:1]).any():
            raise ValueError('Expected a single shared audio track: '+name)
    end, ready = arrays['audio_end_s'], arrays['audio_available_s']
    rms, valid = arrays['audio_rms'], arrays['audio_mask']
    if (not np.isin(valid,[0,1]).all() or (rms<0).any() or (rms>1.0001).any()
            or (rms[valid==0]!=0).any() or np.any((valid==1) &
            ((end<1.) | (end>ready+1e-6) | (ready>cutoff+1e-6)))):
        raise ValueError('Invalid shared audio timing or energy')
    evidence = v[...,-WIDTH:]
    present = evidence[...,-1]
    if (not np.isfinite(evidence).all() or not np.isin(present,[0,1]).all()
            or (np.abs(evidence[...,:4])>12).any() or (evidence[...,4]<0).any()
            or (evidence[...,4]>1).any() or (evidence[present==0]!=0).any()
            or np.any((present==1) & ((valid==0) | (arrays['video_mask']==0) | (evidence[...,4]<.72)))):
        raise ValueError('Invalid shared face evidence or mask')


def enrich_shared(root, index, base_cache, stop_file=None, backend=None):
    root = Path(root).resolve()
    validate_index(index)
    m = index['document']['manifest']
    bind_media(root,m,verify=True)
    base = cache_header(root,base_cache)
    if base['identity']['index_sha256']!=index['index_sha256'] or 'base_content_sha256' in base['identity']:
        raise ValueError('Choose a base cache for this exact index')
    spec = identity()
    key = dict(base['identity'],shared_mix=spec,base_content_sha256=base['content_sha256'])
    cache_id = fingerprint(key)
    directory = _cache_directory(root,cache_id)
    with file_lock(directory.parent/(cache_id+'.lock')):
        if (directory/'features.json').exists():
            for _,a in iter_features(root,cache_id):
                validate_shared(a,a['times'][:,None]+m['clock']['delay_s'])
            return cache_header(root,cache_id)
        if backend is None:
            torch.set_num_threads(4)
            backend = SharedSpeaker(root)
        if backend.root!=root:
            raise ValueError('Incompatible speaker engine')
        directory.mkdir(parents=True,exist_ok=True)
        chunks, costs = [], []
        count = coverage = 0
        for row,a in iter_features(root,base_cache):
            cutoff = a['times']+m['clock']['delay_s']
            r = backend.extract(m['cameras'],cutoff,m['duration_s'],stop_file=stop_file)
            for name,field in [('audio_mask','valid'),('audio_rms','rms'),
                               ('audio_end_s','end_s'),('audio_available_s','available_s')]:
                values = r[field] if field in ('valid','rms') else np.where(r['valid'],r[field],-1.)
                a[name][:] = values[:,None]
            evidence = r['asd']*a['video_mask'][...,None]
            a['visual'] = np.concatenate((a['visual'],evidence),-1)
            validate_shared(a,cutoff[:,None])
            count += int(evidence[...,-1].sum())
            coverage += int(r['valid'].sum())
            costs.append(r['elapsed_s'])
            path = directory/row['path']
            with path.open('wb') as f:
                np.savez_compressed(f,**a)
            chunks.append(dict(row,sha256=digest_file(path)))
            print('Shared speaker',len(chunks),'/',len(base['chunks']),flush=True)
        bind_media(root,m,verify=True)
        asset_folder(root)
        if spec!=identity() or cache_header(root,base_cache)['content_sha256']!=key['base_content_sha256']:
            raise ValueError('Speaker extractor or input changed')
        header = dict(base,identity=key,cache_id=cache_id,chunks=chunks,
                      description='Shared PCM + trailing anonymous AV speaker tracks; offline only',
                      feature_dim=base['feature_dim']+WIDTH,group_camera_ticks={'speaker':count},
                      audio_valid_fraction=[coverage/base['ticks']]*len(m['cameras']),
                      windows=coverage,window_compute_p95_s=None,total_compute_s=sum(costs))
        header.pop('content_sha256')
        header['content_sha256']=fingerprint(header)
        atomic_json(directory/'features.json',header)
        return header
