"""Bounded-memory, provenance-checked frozen feature caches (NumPy memmaps)."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .encoder import canonical_json, file_sha256, freeze_encoder, state_sha256

SCHEMA_VERSION = 1


def _outside_repository(path, repository_root):
    path, root = Path(path).resolve(), Path(repository_root).resolve()
    if path == root or root in path.parents:
        raise ValueError('Embedding caches must be outside the repository')
    return path


def _checked_array(value, name):
    if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
        raise ValueError(f'{name} must be a finite tensor')
    result = value.detach().to(device='cpu', dtype=torch.float32).numpy()
    if not np.isfinite(result).all():
        raise ValueError(f'{name} overflows float32 cache storage')
    return result


def extract_embeddings(encoder, dataset, output_dir, provenance, *, aggregation,
                       repository_root, device='cpu', batch_size=8):
    """Extract dataset order without dropping batches or fitting preprocessing.

    Dataset items: context tensor, targets tensor, sample_id string. Dataset must
    expose cache_metadata(), which includes protocol, ordered IDs and label order.
    aggregation is explicit: raw or flatten; no pooling is assumed/performed.
    """
    if aggregation not in ('raw', 'flatten'):
        raise ValueError('Choose raw or flatten explicitly; pooling is not implemented')
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    count = len(dataset)
    if count < 1:
        raise ValueError('Cannot extract an empty dataset')
    if hasattr(dataset, 'validate_snapshot'):
        dataset.validate_snapshot()
    metadata = json.loads(canonical_json(dataset.cache_metadata()))
    protocol = metadata.get('protocol')
    if isinstance(protocol, dict) and protocol.get('aggregation', aggregation) != aggregation:
        raise ValueError('Aggregation disagrees with dataset protocol')
    ids = metadata['sample_ids']
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError('Sample identifiers must be unique and match dataset length')
    if not metadata.get('label_order'):
        raise ValueError('Explicit target order is required')
    if provenance.get('encoder_state_sha256') != state_sha256(encoder):
        raise ValueError('Encoder does not match checkpoint provenance')
    expected = dict(schema_version=SCHEMA_VERSION, provenance=provenance,
                    dataset=metadata, aggregation=aggregation)
    # Validate JSON before creating any artifact. Do not overwrite partial caches.
    expected = json.loads(canonical_json(expected))
    output = _outside_repository(output_dir, repository_root)
    output.mkdir(parents=True, exist_ok=False)
    freeze_encoder(encoder, device)
    before = {key: value.detach().cpu().clone() for key, value in encoder.state_dict().items()}
    features = targets = None
    offset, raw_shape = 0, None
    try:
        generator = torch.Generator().manual_seed(0)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                            num_workers=0, generator=generator)
        with torch.inference_mode():
            for batch in loader:
                inputs = batch['context'].to(device)
                if not torch.isfinite(inputs).all():
                    raise ValueError('Non-finite encoder inputs')
                raw = encoder(inputs)
                values = _checked_array(raw, 'Encoder output')
                labels = _checked_array(batch['targets'], 'Targets')
                size = len(values)
                if values.ndim < 2 or labels.shape != (size, len(metadata['label_order'])):
                    raise ValueError('Invalid embedding or target dimensions')
                if list(batch['sample_id']) != ids[offset:offset + size]:
                    raise ValueError('Dataset ordering/label alignment changed')
                shape = list(values.shape[1:])
                if raw_shape is None:
                    raw_shape = shape
                    feature_shape = [int(np.prod(shape))] if aggregation == 'flatten' else shape
                    features = np.lib.format.open_memmap(output / 'features.npy', mode='w+',
                                                        dtype=np.float32, shape=(count, *feature_shape))
                    targets = np.lib.format.open_memmap(output / 'targets.npy', mode='w+',
                                                       dtype=np.float32, shape=(count, labels.shape[1]))
                elif shape != raw_shape:
                    raise ValueError('Encoder output shape changed across batches')
                features[offset:offset + size] = values.reshape(size, -1) if aggregation == 'flatten' else values
                targets[offset:offset + size] = labels
                offset += size
        if hasattr(dataset, 'validate_snapshot'):
            dataset.validate_snapshot()
        if offset != count:
            raise ValueError('Incomplete extraction')
        if encoder.training or any(p.requires_grad for p in encoder.parameters()):
            raise ValueError('Encoder must remain frozen in evaluation mode')
        after = encoder.state_dict()
        if set(after) != set(before) or any(not torch.equal(before[k], after[k].detach().cpu()) for k in before):
            raise ValueError('Encoder parameters or buffers changed during extraction')
        features.flush()
        targets.flush()
        manifest = dict(expected, sample_count=count, raw_latent_shape=raw_shape,
                        feature_shape=list(features.shape[1:]), dtype='float32', complete=True,
                        files={name: file_sha256(output / name) for name in ('features.npy', 'targets.npy')})
        temporary_manifest = output / 'manifest.partial.json'
        temporary_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
        temporary_manifest.rename(output / 'manifest.json')
        return manifest
    except Exception:
        # A failed cache is intentionally left without a completion manifest.
        # Never silently delete or reuse it; the caller chooses a new directory.
        raise


def open_cache(path, expected, *, repository_root):
    """Reject stale metadata or corrupted data; expected must match extraction identity."""
    path = _outside_repository(path, repository_root)
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest.get('complete') is not True or manifest.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Incomplete or unsupported cache')
    identity_keys = {'schema_version', 'provenance', 'dataset', 'aggregation'}
    if set(expected) != identity_keys:
        raise ValueError('Expected full cache identity: schema_version, provenance, dataset, aggregation')
    for key in identity_keys:
        if canonical_json(manifest.get(key)) != canonical_json(expected[key]):
            raise ValueError(f'Incompatible cache: {key}')
    for name in ('features.npy', 'targets.npy'):
        if file_sha256(path / name) != manifest['files'][name]:
            raise ValueError(f'Cache checksum mismatch: {name}')
    features = np.load(path / 'features.npy', mmap_mode='r', allow_pickle=False)
    targets = np.load(path / 'targets.npy', mmap_mode='r', allow_pickle=False)
    if (features.shape != (manifest['sample_count'], *manifest['feature_shape']) or
            targets.shape != (manifest['sample_count'], len(manifest['dataset']['label_order'])) or
            features.dtype != np.float32 or targets.dtype != np.float32):
        raise ValueError('Cache shape/dtype mismatch')
    return features, targets, manifest
