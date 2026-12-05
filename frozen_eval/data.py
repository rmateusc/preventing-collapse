"""Deterministic adapter around the original paired-window dataset.

Formal evaluation stays gated until context/count/aggregation ambiguities are
resolved. No subset is used to force the assignment's reported split counts.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .encoder import canonical_json, file_sha256
from .sampling import select_indices, target_diversity, validate_sampling


@dataclass(frozen=True)
class EvaluationProtocol:
    context_frames: int
    stride: int
    resolution: int
    aggregation: str
    status: str = 'unresolved'
    reference: str = ''
    expected_counts: dict = None

    def validate(self, *, smoke_limit=None):
        if self.context_frames not in (4, 16) or self.stride < 1 or self.resolution < 1:
            raise ValueError('Invalid context, stride or resolution')
        if self.aggregation not in ('raw', 'flatten'):
            raise ValueError('Only explicit raw or flatten representations are supported')
        if self.status not in ('unresolved', 'approved'):
            raise ValueError('Unknown protocol status')
        if smoke_limit is not None and (not isinstance(smoke_limit, int) or isinstance(smoke_limit, bool)
                                        or not 1 <= smoke_limit <= 128):
            raise ValueError('Smoke limit must be an integer from 1 to 128')
        if smoke_limit is None:
            if self.status != 'approved' or not self.reference:
                raise ValueError('Formal evaluation protocol is unresolved; only explicit smoke tests are allowed')
            if not self.expected_counts or any(
                    not isinstance(self.expected_counts.get(s), int) or self.expected_counts[s] < 1
                    for s in ('train', 'valid', 'test')):
                raise ValueError('Approved protocol requires explicit split counts')


def canonical_split(split, *, allow_test=False):
    split = 'valid' if split in ('val', 'validation') else split
    if split not in ('train', 'valid', 'test'):
        raise ValueError('Unknown dataset split')
    if split == 'test' and not allow_test:
        raise ValueError('Test access requires explicit opt-in')
    return split


class NamedWindowDataset(torch.utils.data.Dataset):
    """Reuse original context reads, but align labels by explicit scalar names.

    The base must have the original (file, object, start-frame) index. Inspection
    supplies per-object named labels and strong file identity, not metadata order.
    """
    def __init__(self, base, labels, inventory, protocol, split, *, smoke_limit=None, allow_test=False,
                 smoke_sampling='leading', sampling_seed=42):
        protocol.validate(smoke_limit=smoke_limit)
        smoke_sampling = smoke_sampling or 'leading'
        validate_sampling(smoke_sampling, smoke_limit, sampling_seed)
        split = canonical_split(split, allow_test=allow_test)
        if split == 'test' and smoke_limit is not None:
            raise ValueError('Smoke sampling must not access the test split')
        if getattr(base, 'noise_std', None) != 0 or getattr(base, 'subset_indices', None) is not None:
            raise ValueError('Evaluation forbids noise and implicit subsets')
        if len(base.index) == 0:
            raise ValueError('Empty window index')
        if smoke_limit is None and len(base.index) != protocol.expected_counts[split]:
            raise ValueError(f'Split count mismatch: {split} has {len(base.index)} windows')
        self.base, self.labels = base, labels
        self.count = len(base.index) if smoke_limit is None else min(smoke_limit, len(base.index))
        self.selected_indices = (list(range(len(base.index))) if smoke_limit is None else
                                 select_indices(base.index, labels, smoke_limit, smoke_sampling, sampling_seed))
        self.protocol, self.split = protocol, split
        self.inventory = inventory
        self.samples = []
        hashes = {x['file']: x['sha256'] for x in inventory}
        for original_index in self.selected_indices:
            filename, obj, start = base.index[original_index]
            if filename not in labels or filename not in hashes:
                raise ValueError('Index references an uninspected shard')
            target = np.asarray(labels[filename][obj])
            if target.shape != (2,) or not np.isfinite(target).all():
                raise ValueError('Each trajectory must have finite alpha and zeta labels')
            self.samples.append({
                'sample_id': canonical_json([split, filename, int(obj), int(start), protocol.context_frames]),
                'file': filename, 'trajectory_index': int(obj), 'context_start': int(start),
                'context_stop': int(start + protocol.context_frames),
                'target_stop': int(start + 2 * protocol.context_frames),
                'trajectory_identity': f'{hashes[filename]}:{obj}',
                'simulation_identity': None,
            })
        if len({x['sample_id'] for x in self.samples}) != self.count:
            raise ValueError('Duplicate window identifiers')
        self.metadata = {
            'dataset': 'active_matter', 'split': split, 'protocol': asdict(protocol),
            'formal_evaluation': smoke_limit is None, 'smoke_limit': smoke_limit,
            'full_split_count': len(base.index), 'sample_ids': [x['sample_id'] for x in self.samples],
            'samples': self.samples, 'label_order': ['alpha', 'zeta'],
            'inventory': inventory, 'noise_std': 0.0,
            'preprocessing': 'original context reads and bilinear resize; no field/target normalization',
            'identity_limitations': 'Exact duplicate shards/trajectory IDs detectable; simulation IDs unavailable; partial copies across different shards require external identity evidence.',
        }

        if smoke_limit is not None:
            targets = [labels[s['file']][s['trajectory_index']] for s in self.samples]
            self.metadata['smoke_sampling'] = {
                'version': 1, 'strategy': smoke_sampling,
                'seed': sampling_seed if smoke_sampling == 'distributed' else None,
                'requested_count': smoke_limit, 'actual_count': self.count,
                'selected_indices': self.selected_indices,
                'target_diversity': target_diversity(targets, self.samples),
                'selection_policy': 'seeded trajectory round-robin with label-diversity anchors; canonical index order'
                                    if smoke_sampling == 'distributed' else 'first N original windows',
            }

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        item = self.base[self.selected_indices[index]]
        sample = self.samples[index]
        target = self.labels[sample['file']][sample['trajectory_index']]
        return {'context': item['context'], 'targets': torch.tensor(target, dtype=torch.float32),
                'sample_id': sample['sample_id']}

    def validate_snapshot(self):
        # Original inputs are read lazily. Detect changed shards before completing a cache.
        directory = getattr(self.base, 'data_dir', None)
        if directory is not None:
            for entry in self.inventory:
                state = (Path(directory) / entry['file']).stat()
                if (state.st_size, state.st_mtime_ns) != (entry['size_bytes'], entry['mtime_ns']):
                    raise ValueError('Dataset changed since inspection')

    def cache_metadata(self):
        # Detach metadata so consumers cannot accidentally alter dataset identity.
        import json
        return json.loads(canonical_json(self.metadata))


def assert_disjoint(*datasets):
    """Reject repeated splits or identical shards/trajectories across supplied splits.

    Does not open other splits. In particular, train/valid checks never read test.
    Partial trajectory copies in differently packaged shards cannot be certified.
    """
    for i, left in enumerate(datasets):
        for right in datasets[i + 1:]:
            if left.split == right.split:
                raise ValueError('Repeated split in split-integrity check')
            a = {x['sha256'] for x in left.inventory}
            b = {x['sha256'] for x in right.inventory}
            if a & b:
                raise ValueError('Identical shard content crosses split boundaries')
            a = {x['trajectory_identity'] for x in left.samples}
            b = {x['trajectory_identity'] for x in right.samples}
            if a & b:
                raise ValueError('Trajectory identity crosses split boundaries')


def build_dataset(dataset_root, config, protocol, split, *, smoke_limit=None, allow_test=False,
                  smoke_sampling='leading', sampling_seed=42):
    """Inspect requested split, then wrap the unchanged instructor dataset.

    dataset_root is the active_matter directory (contains data/train, data/valid).
    Real data access is an HPC operation, not part of local unit testing.
    """
    protocol.validate(smoke_limit=smoke_limit)
    smoke_sampling = smoke_sampling or 'leading'
    validate_sampling(smoke_sampling, smoke_limit, sampling_seed)
    split = canonical_split(split, allow_test=allow_test)
    if split == 'test' and smoke_limit is not None:
        raise ValueError('Smoke sampling must not access the test split')
    if config['dataset']['name'] != 'active_matter':
        raise ValueError('Only assignment Active Matter data is supported')
    if protocol.context_frames != config['dataset']['num_frames']:
        raise ValueError('Context must match the saved encoder architecture; do not reinterpret checkpoint frames')
    import h5py
    from physics_jepa.data import WellDatasetForJEPA

    root = Path(dataset_root).resolve()
    if root.name != 'active_matter':
        raise ValueError('Dataset root must be the active_matter directory')
    directory = root / 'data' / split
    paths = sorted([*directory.rglob('*.h5'), *directory.rglob('*.hdf5')])
    if not paths:
        raise ValueError(f'No HDF5 shards in {directory}')
    # Original reader reconstructs paths from basename; do not silently misread nested files.
    if any(p.parent != directory for p in paths) or len({p.name for p in paths}) != len(paths):
        raise ValueError('Original reader requires flat shards with unique basenames')
    labels, inventory, reference_schema = {}, [], None
    for path in paths:
        before = path.stat()
        digest = file_sha256(path)
        with h5py.File(path, 'r') as handle:
            schema = []
            for group in ('t0_fields', 't1_fields', 't2_fields'):
                if group in handle:
                    for name, value in handle[group].items():
                        if isinstance(value, h5py.Dataset):
                            schema.append((f'{group}/{name}', tuple(value.shape), str(value.dtype)))
            if not schema or not schema[0][0].startswith('t0_fields/') or len(schema[0][1]) != 4:
                raise ValueError('Expected the original scalar-first field layout')
            n, time, height, width = schema[0][1]
            if any(shape[:4] != (n, time, height, width) for _, shape, _ in schema):
                raise ValueError('Field trajectory/time/spatial dimensions disagree')
            field_schema = [(name, shape[2:], dtype) for name, shape, dtype in schema]
            if reference_schema is None:
                reference_schema = field_schema
            elif field_schema != reference_schema:
                raise ValueError('Inconsistent shard field schemas')
            channels = sum(int(np.prod(shape[4:])) for _, shape, _ in schema)
            if channels != config['dataset']['num_chans']:
                raise ValueError('Dataset channel count disagrees with saved config')
            values = []
            for name in ('alpha', 'zeta'):
                if name not in handle['scalars']:
                    raise ValueError(f'Missing named physical parameter: {name}')
                value = np.asarray(handle['scalars'][name][()], dtype=np.float64)
                if value.shape == () or value.shape == (1,):
                    value = np.full(n, float(value.reshape(-1)[0]))
                if value.shape != (n,) or not np.isfinite(value).all():
                    raise ValueError(f'Unsupported/non-finite per-trajectory scalar shape: {name}')
                values.append(value)
            labels[path.name] = np.stack(values, axis=1)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Dataset shard changed during inspection')
        inventory.append({'file': path.name, 'sha256': digest, 'size_bytes': before.st_size,
                          'mtime_ns': before.st_mtime_ns, 'trajectory_count': n, 'time_steps': time,
                          'fields': field_schema, 'scalar_order_used': ['alpha', 'zeta']})
    windows = sum(x['trajectory_count'] * max(0, (x['time_steps'] - 2 * protocol.context_frames) // protocol.stride + 1) for x in inventory)
    if windows == 0:
        raise ValueError('No valid paired windows in requested split')
    base = WellDatasetForJEPA(data_dir=root, num_frames=protocol.context_frames, split=split,
                             resolution=(protocol.resolution, protocol.resolution), stride=protocol.stride,
                             noise_std=0.0, rdcc_nbytes=8 * 1024**2, max_open_files=2)
    return NamedWindowDataset(base, labels, inventory, protocol, split,
                              smoke_limit=smoke_limit, allow_test=allow_test,
                              smoke_sampling=smoke_sampling, sampling_seed=sampling_seed)
