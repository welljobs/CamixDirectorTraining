"""Versioned V2 weights only; never loads code or promotes production approval."""
from pathlib import Path
import torch
from .contracts_v2 import fingerprint
from .model_v2 import CHECKPOINT_FORMAT, MODEL_FAMILY, FeatureDirector, PolicyConfig
from .storage import digest_file
from .perception_schema_v2 import GROUPS, EXTRA_DIM


def load_policy(path, device='cpu'):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 512*1024**2:
        raise ValueError('Missing/excessive V2 policy checkpoint')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != CHECKPOINT_FORMAT or payload.get('model_family') != MODEL_FAMILY:
        raise ValueError('Not a V2 feature policy checkpoint; V1/reward weights are not interchangeable')
    if payload.get('production_approved') is not False or payload.get('execute_allowed') is not False:
        raise ValueError('A research checkpoint cannot grant programme execution')
    if fingerprint(payload['feature_space']) != payload.get('feature_space_id'):
        raise ValueError('Policy encoder/preprocessing identity changed')
    config = PolicyConfig(**payload['config'])
    payload['config'] = config.to_dict()
    spec = payload['feature_space'].get('perception')
    if (bool(spec)!=config.perception or (spec and (spec['groups']!=GROUPS or spec['order']!=list(GROUPS)
            or spec['base_dim']+EXTRA_DIM!=config.visual_dim))):
        raise ValueError('Checkpoint perception layout mismatch')
    from .shared_asd_v2 import FIELDS, ASSETS
    shared = payload['feature_space'].get('shared_mix')
    if ('shared_mix' in payload['feature_space'])!=config.shared_mix or (config.shared_mix and (
            not isinstance(shared,dict) or shared.get('fields')!=list(FIELDS) or shared.get('assets')!=ASSETS
            or shared.get('version')!=1 or shared.get('window_s')!=1. or shared.get('fps')!=25)):
        raise ValueError('Checkpoint shared speaker layout mismatch')
    if config.visual_dim != payload['feature_space']['feature_dim']:
        raise ValueError('Policy feature dimension mismatch')
    model = FeatureDirector(config)
    model.load_state_dict(payload['model_state'], strict=True)
    return model.to(device).eval(), payload


def checkpoint_hash(path):
    return digest_file(Path(path))
