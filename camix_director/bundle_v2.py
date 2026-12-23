"""Versioned, relocatable P5 model artifacts. No media, credentials or execution rights."""
from pathlib import Path
import shutil

import torch

from .contracts_v2 import fingerprint, load_json
from .decision_v2 import DECISION_VERSION
from .export_v2 import export_policy
from .features_v2 import encoder_identity, local_weights
from .policy_io_v2 import load_policy
from .runtime import atomic_json
from .storage import digest_file

HEADS = ('activity', 'narrative', 'timing', 'episode', 'fusion', 'aesthetic')
FORMAT = 'camix_rehearsal_bundle_v2'
LIMITS = dict(production_approved=False, execute_allowed=False)
RUNTIME = ('live_v2.py','policy_runtime_v2.py','decision_v2.py','model_v2.py','memory_v2.py',
           'scene_guard_v2.py','rhythm_v2.py','policy_replay_v2.py','rehearsal_v2.py')


def runtime_identity():
    return {name:digest_file(Path(__file__).with_name(name)) for name in RUNTIME}


def inventory(folder):
    result = {}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError('Links in model bundle are not allowed')
        if path.is_file() and path != folder/'bundle.json':
            result[path.relative_to(folder).as_posix()] = digest_file(path)
    return result


def compact_weights(model, path, source_sha):
    """Per-output-row symmetric int8 storage. Inference is still float32."""
    state, scales = {}, {}
    for key,value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError('Non-finite model weights')
        if value.ndim == 2 and value.is_floating_point():
            scale = value.abs().amax(1,keepdim=True).clamp_min(1e-12)/127
            state[key] = (value/scale).round().clamp(-127,127).to(torch.int8)
            scales[key] = scale
        else:
            state[key] = value
    torch.save(dict(format='camix_int8_storage_v2', checkpoint_sha256=source_sha, state=state,
                    scales=scales, **LIMITS), path)


def restore_compact(actor, folder):
    """Load only weights into an already validated policy, never a serialized module."""
    from .model_v2 import FeatureDirector
    item = torch.load(folder/'compact.pt', map_location='cpu', weights_only=True)
    if (item['format'] != 'camix_int8_storage_v2' or item['checkpoint_sha256'] != digest_file(folder/'policy.pt')
            or any(item.get(k) is not v for k,v in LIMITS.items())):
        raise ValueError('Mismatched compact candidate')
    model = FeatureDirector(actor.model.config)
    state = item['state']
    for key,scale in item['scales'].items():
        if state[key].dtype != torch.int8 or scale.shape != (state[key].shape[0],1):
            raise ValueError('Invalid int8 row scales')
        state[key] = state[key].float()*scale
    model.load_state_dict(state,strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Non-finite compact candidate')
    actor.model = model.eval()
    actor.reset()


def build_bundle(root, folder, checkpoint, options, *, coreml=False, encoder=None):
    folder = Path(folder)
    _, p = load_policy(checkpoint)
    spec = p['feature_space']
    sources = {'policy.pt': Path(checkpoint)}
    for name in HEADS:
        weight = options.get(name+'_checkpoint')
        if weight is not None:
            sources[name+'.pt'] = Path(weight)
    if 'fusion.pt' in sources:
        sources['fusion-training.json'] = sources['fusion.pt'].with_name('fusion-training.json')
    if encoder:
        expected = encoder_identity(spec['encoder_kind'],spec['weights_sha256'])
        if any(spec.get(k)!=v for k,v in expected.items()):
            raise ValueError('Source encoder environment changed; use existing cache without packaging the encoder')
        sources['encoder.pt'] = local_weights(root,encoder,spec['weights_sha256'])
    folder.mkdir(parents=True,exist_ok=False)
    for name, source in sources.items():
        before = digest_file(source)
        shutil.copyfile(source,folder/name)
        if digest_file(folder/name)!=before or digest_file(source)!=before:
            raise ValueError('Model changed while building bundle: '+name)
    # Re-read the frozen copy so the candidate, parity tests and replay use the same snapshot.
    model, p = load_policy(folder/'policy.pt')
    if p['feature_space']!=spec:
        raise ValueError('Policy layout changed during packaging')
    exported = export_policy(folder/'policy.pt',folder/'export',coreml=coreml)
    compact_weights(model,folder/'compact.pt',exported['checkpoint_sha256'])
    files = inventory(folder)
    payload = dict(format=FORMAT, decision_version=DECISION_VERSION, runtime=runtime_identity(),
                   feature_space_id=p['feature_space_id'], clock_profiles=p['clock_profiles'],
                   qualification=p['qualification'], files=files, encoder_sha256=spec['weights_sha256'],
                   offline_heads=[name for name in HEADS if name+'.pt' in sources],
                   requires_external_features=bool(not encoder or model.config.shared_mix or model.config.perception),
                   compact_candidate_only=True, **LIMITS)
    payload['bundle_id'] = fingerprint(payload)
    atomic_json(folder/'bundle.json',payload)
    return verify_bundle(folder,payload['bundle_id'])


def verify_bundle(folder, expected_id):
    """Hash pin is an integrity check, not a publisher signature."""
    folder = Path(folder)
    if folder.is_symlink() or (folder/'bundle.json').is_symlink():
        raise ValueError('Linked bundle not permitted')
    doc = load_json(folder/'bundle.json')
    identity = fingerprint({k:v for k,v in doc.items() if k!='bundle_id'})
    if (doc['format']!=FORMAT or expected_id!=identity or doc['bundle_id']!=identity
            or doc['decision_version']!=DECISION_VERSION or doc['runtime']!=runtime_identity()
            or any(doc.get(k) is not v for k,v in LIMITS.items()) or doc['files']!=inventory(folder)):
        raise ValueError('Bundle identity, runtime or file hash mismatch')
    files = doc['files']
    if not {'policy.pt','compact.pt','export/signature.json','export/FeatureDirectorStep.pt',
            'export/export-report.json'} <= files.keys():
        raise ValueError('Incomplete bundle')
    heads = [name for name in HEADS if name+'.pt' in files]
    if heads!=doc['offline_heads'] or ('encoder.pt' in files and files['encoder.pt']!=doc['encoder_sha256']):
        raise ValueError('Invalid model inventory')
    if 'fusion' in heads:
        report = load_json(folder/'fusion-training.json')
        if (report['checkpoint_sha256']!=files['fusion.pt'] or not {'activity','narrative'}<=set(heads)
                or (report.get('director') and report.get('heads')!=
                    {k:files[k+'.pt'] for k in ('activity','narrative')})):
            raise ValueError('Unmatched director weights in package')
    export = load_json(folder/'export/export-report.json')
    if (export.get('parity_passed') is not True or export['checkpoint_sha256']!=files['policy.pt']
            or export['feature_space_id']!=doc['feature_space_id'] or export['decision_version']!=DECISION_VERSION
            or any(export.get(k) is not v for k,v in LIMITS.items())):
        raise ValueError('Parity report does not identify this policy')
    return doc
