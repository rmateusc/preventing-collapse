"""Strict reconstruction and freezing of the original encoder."""
import hashlib
import json
from pathlib import Path

import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def state_sha256(encoder):
    """Identify both parameters and persistent buffers without serialization metadata."""
    digest = hashlib.sha256()
    for key, value in sorted(encoder.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(canonical_json([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def source_provenance(repository_root):
    """Record HEAD plus dirty status and content hashes for extraction source."""
    import subprocess
    root = Path(repository_root).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    paths = list((root / 'frozen_eval').glob('*.py'))
    paths += [root / 'physics_jepa/data.py', root / 'physics_jepa/utils/model_utils.py']
    return {'git_revision': git('rev-parse', 'HEAD'),
            'git_status': git('status', '--porcelain'),
            'source_sha256': {str(p.relative_to(root)): file_sha256(p) for p in sorted(paths)}}


def load_config(path):
    """Compose repository configs or read a resolved config saved by the trainer."""
    from omegaconf import OmegaConf
    from physics_jepa.utils.hydra import compose

    cfg = compose(str(path))
    return OmegaConf.to_container(cfg, resolve=True)


def freeze_encoder(encoder, device='cpu'):
    encoder.to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    return encoder


def load_encoder(checkpoint, config, device='cpu', *, encoder_factory=None):
    """Load an instructor component state_dict only, with uniform module. support.

    config must be the resolved training config (prefer saved config.yaml).
    Factory injection exists solely for small synthetic correctness tests.
    """
    if encoder_factory is None:
        from physics_jepa.utils.model_utils import ConvEncoder
        encoder_factory = ConvEncoder
    model, dataset = config['model'], config['dataset']
    if model.get('objective', 'jepa') != 'jepa':
        raise ValueError('Only the original JEPA ConvEncoder is supported')
    if config.get('train', {}).get('fields') is not None:
        raise ValueError('Field-selected training is not supported without a verified field schema')
    if len(model['dims']) != len(model['num_res_blocks']):
        raise ValueError('Encoder stage/block counts disagree')
    encoder = encoder_factory(dims=model['dims'], num_res_blocks=model['num_res_blocks'],
                              num_frames=dataset['num_frames'], in_chans=dataset['num_chans'])
    # No pickle object fallback: checkpoints must contain tensor state dictionaries.
    checkpoint_hash = file_sha256(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if file_sha256(checkpoint) != checkpoint_hash:
        raise ValueError('Checkpoint changed while loading')
    if not isinstance(state, dict) or not state or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError('Expected a nonempty component tensor state_dict')
    prefixed = [key.startswith('module.') for key in state]
    if any(prefixed) and not all(prefixed):
        raise ValueError('Mixed module. prefixes are ambiguous')
    if all(prefixed):
        state = {key[len('module.'):]: value for key, value in state.items()}
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Checkpoint contains non-finite values')
    expected_state = encoder.state_dict()
    for key in set(state) & set(expected_state):
        if state[key].shape != expected_state[key].shape:
            raise ValueError(f'Checkpoint shape mismatch: {key}')
    encoder.load_state_dict(state, strict=True)
    freeze_encoder(encoder, device)
    return encoder, {
        'source': source_provenance(Path(__file__).resolve().parents[1]),
        'checkpoint_sha256': checkpoint_hash,
        'encoder_state_sha256': state_sha256(encoder),
        'checkpoint_path': str(Path(checkpoint).resolve()),
        'configuration': json.loads(canonical_json(config)),
        'config_sha256': hashlib.sha256(canonical_json(config).encode()).hexdigest(),
    }
