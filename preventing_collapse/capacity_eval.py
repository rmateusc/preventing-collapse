"""Protocol-gated frozen extraction and linear/kNN regression for either model width.

No automatic test access. Protocol choices must be confirmed with evidence before
any HDF5 data is opened. Targets are read by explicit HDF5 keys, never scalar order.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from physics_jepa.utils.hydra import compose


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def read_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if protocol.get('confirmed') is not True or not str(protocol.get('evidence', '')).strip():
        raise ValueError('Evaluation protocol is unresolved: require confirmed=true and evidence')
    if protocol.get('dataset') != 'active_matter' or protocol.get('target_names') != ['alpha', 'zeta']:
        raise ValueError('Protocol requires Active Matter and named alpha/zeta targets')
    if protocol.get('aggregation') not in ('mean', 'flatten'):
        raise ValueError('Confirm one common mean or flatten aggregation for both architectures')
    if protocol.get('feature_preprocessing') not in ('none', 'standardize'):
        raise ValueError('Explicitly confirm feature preprocessing')
    if protocol.get('target_std_ddof') != 0 or protocol.get('noise_std') != 0:
        raise ValueError('This path requires population target z-scores and noise-free evaluation')
    if protocol.get('num_frames') != 4 or protocol.get('resolution') != 224 or protocol.get('stride') != 1:
        raise ValueError('Resolve the counts/window ambiguity before changing reference evaluation context')
    keys = protocol.get('hdf5_target_keys', {})
    if set(keys) != {'alpha', 'zeta'} or any(not isinstance(v, str) or not v for v in keys.values()):
        raise ValueError('Confirm actual HDF5 scalar keys for alpha and zeta')
    if len(set(keys.values())) != 2:
        raise ValueError('Targets require distinct HDF5 keys')
    splits = protocol.get('splits', {})
    if set(splits) != {'train', 'val', 'test'}:
        raise ValueError('Protocol must specify all split identities')
    for split, record in splits.items():
        sha = record.get('sample_ids_sha256', '')
        if not isinstance(record.get('count'), int) or record['count'] < 2 or len(sha) != 64:
            raise ValueError(f'Confirm actual count and ordered sample identity hash for {split}')
    return protocol


def load_encoder(cfg, checkpoint, device='cpu'):
    from physics_jepa.model import get_model_and_loss_cnn
    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks,
                                          cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'components' in state:
        saved = state.get('config', {})
        for key in ('dims', 'num_res_blocks'):
            if saved.get('model', {}).get(key) != list(cfg.model[key]):
                raise ValueError(f'Checkpoint model.{key} differs')
        # Check scalar dataset settings separately, keeping shape/list comparisons unambiguous.
        for key in ('num_frames', 'num_chans', 'resolution'):
            if saved.get('dataset', {}).get(key) != cfg.dataset[key]:
                raise ValueError(f'Checkpoint dataset.{key} differs')
        state = state['components']['ConvEncoder']
    encoder.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()}, strict=True)
    return encoder.to(device).eval().requires_grad_(False)


def sample_ids(dataset):
    return [f'{dataset.split}/{filename}:{int(obj)}:{int(t0)}' for filename, obj, t0 in dataset.index]


def guard_split(split, allow_test):
    if split == 'test' and not allow_test:
        raise ValueError('Test access requires explicit --allow-test after validation selection')


def prepare_dataset(cfg, root, protocol, split, allow_test=False):
    guard_split(split, allow_test)
    if (cfg.dataset.name != 'active_matter' or cfg.dataset.num_frames != protocol['num_frames']
            or cfg.dataset.resolution != protocol['resolution'] or cfg.dataset.offset != protocol['stride']):
        raise ValueError('Config differs from confirmed evaluation protocol')
    from physics_jepa.data import WellDatasetForJEPA
    # No arbitrary subset/limit. Existing reader retains reference window and resize behavior.
    dataset = WellDatasetForJEPA(Path(root) / 'active_matter', num_frames=protocol['num_frames'],
                                split=split, resolution=(224, 224), stride=protocol['stride'], noise_std=0.)
    ids = sample_ids(dataset)
    if dataset._C_total != cfg.dataset.num_chans:
        raise ValueError('HDF5 field schema does not match the configured input channel count')
    expected = protocol['splits'][split]
    if len(ids) != expected['count'] or identity_hash(ids) != expected['sample_ids_sha256']:
        raise ValueError(f'{split} sample identities/count do not match protocol; do not force a subset')
    return dataset, ids


def named_targets(dataset, protocol):
    import h5py
    values, file_records = {}, []
    for filename, _, _ in dataset.index:
        if filename in values:
            continue
        path = dataset.data_dir / filename
        values[filename] = {}
        with h5py.File(path, 'r') as handle:
            for target in ('alpha', 'zeta'):
                key = protocol['hdf5_target_keys'][target]
                if key not in handle['scalars']:
                    raise ValueError(f'{filename} lacks confirmed scalar key {key}')
                values[filename][target] = np.asarray(handle['scalars'][key][()])
        file_records.append({'file': filename, 'bytes': path.stat().st_size,
                             'mtime_ns': path.stat().st_mtime_ns})
    labels = []
    for filename, obj, _ in dataset.index:
        row = []
        for target in ('alpha', 'zeta'):
            value = values[filename][target]
            item = value if value.size == 1 else value[obj]
            if np.asarray(item).size != 1:
                raise ValueError('Expected one constant physical scalar per trajectory')
            row.append(float(np.asarray(item).reshape(-1)[0]))
        labels.append(row)
    labels = np.asarray(labels, dtype=np.float64)
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite physical targets')
    return labels, file_records


def inventory(cfg, root, split, allow_test=False):
    """Metadata inspection only; reports actual windows without claiming protocol resolution."""
    guard_split(split, allow_test)
    import h5py
    from physics_jepa.data import WellDatasetForJEPA
    dataset = WellDatasetForJEPA(Path(root) / 'active_matter', num_frames=cfg.dataset.num_frames,
                                split=split, resolution=(cfg.dataset.resolution, cfg.dataset.resolution),
                                stride=cfg.dataset.offset, noise_std=0.)
    ids = sample_ids(dataset)
    keys = {}
    for filename in dict.fromkeys(row[0] for row in dataset.index):
        with h5py.File(dataset.data_dir / filename, 'r') as handle:
            keys[filename] = list(handle['scalars'])
    return dict(status='metadata inventory; not confirmation of the official protocol', split=split,
                count=len(ids), sample_ids_sha256=identity_hash(ids), scalar_keys_by_file=keys,
                num_frames=cfg.dataset.num_frames, stride=cfg.dataset.offset,
                resolution=cfg.dataset.resolution, input_channels=dataset._C_total)


@torch.no_grad()
def extract(cfg, checkpoint, dataset_root, protocol_path, split, output, device='cuda', allow_test=False):
    protocol = read_protocol(protocol_path)
    guard_split(split, allow_test)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite cache {output}')
    dataset, ids = prepare_dataset(cfg, dataset_root, protocol, split, allow_test)
    labels, files = named_targets(dataset, protocol)
    encoder = load_encoder(cfg, checkpoint, device)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    features = []
    for batch in loader:
        maps = encoder(batch['context'].to(device))
        rows = maps.flatten(2).mean(-1) if protocol['aggregation'] == 'mean' else maps.flatten(1)
        features.append(rows.cpu().numpy())
    x = np.concatenate(features)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite frozen features')
    metadata = dict(format=1, split=split, checkpoint_sha256=digest(checkpoint),
                    protocol_sha256=digest(protocol_path), sample_ids_sha256=identity_hash(ids),
                    feature_dim=x.shape[1], latent_dim=int(cfg.model.dims[-1]),
                    aggregation=protocol['aggregation'], target_names=['alpha', 'zeta'],
                    source_files=files, targets_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        np.savez(stream, features=x, targets=labels, sample_ids=np.asarray(ids), metadata=json.dumps(metadata))
    return metadata


def load_cache(path, split, protocol, protocol_sha, allow_test=False):
    guard_split(split, allow_test)  # before opening any test cache
    with np.load(path, allow_pickle=False) as cache:
        x, y, ids = cache['features'], cache['targets'], cache['sample_ids'].tolist()
        metadata = json.loads(str(cache['metadata']))
    expected = protocol['splits'][split]
    if (metadata['split'] != split or metadata['protocol_sha256'] != protocol_sha
            or metadata['sample_ids_sha256'] != identity_hash(ids)
            or identity_hash(ids) != expected['sample_ids_sha256'] or len(ids) != expected['count']
            or len(set(ids)) != len(ids) or x.ndim != 2 or y.shape != (len(ids), 2)
            or len(x) != len(ids) or metadata['feature_dim'] != x.shape[1]
            or metadata['aggregation'] != protocol['aggregation']
            or metadata['target_names'] != ['alpha', 'zeta']
            or metadata['targets_sha256'] != hashlib.sha256(y.astype(np.float64).tobytes()).hexdigest()):
        raise ValueError(f'Invalid or mismatched {split} cache provenance')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite cache')
    return torch.from_numpy(x).double(), torch.from_numpy(y).double(), ids, metadata


def mse(prediction, target):
    values = (prediction - target).square().mean(0)
    return {'alpha': values[0].item(), 'zeta': values[1].item(), 'mean': values.mean().item()}


def evaluate(train, val, protocol_path, output, test=None, allow_test=False,
             lambdas=(1e-6, 1e-4, .01, 1.), ks=(1, 3, 5, 10, 20)):
    """One affine regression layer (ridge fit) and kNN; both select by validation MSE."""
    protocol = read_protocol(protocol_path)
    protocol_sha = digest(protocol_path)
    if test is not None:
        guard_split('test', allow_test)
    if Path(output).exists():
        raise FileExistsError('Choose a fresh evaluation output')
    xf, yf, train_ids, mt = load_cache(train, 'train', protocol, protocol_sha)
    xv, yv, val_ids, mv = load_cache(val, 'val', protocol, protocol_sha)
    if mt['checkpoint_sha256'] != mv['checkpoint_sha256'] or xf.shape[1] != xv.shape[1]:
        raise ValueError('Training and validation features must use the same frozen checkpoint')
    if set(train_ids) & set(val_ids):
        raise ValueError('Overlapping split identities')
    target_mean, target_std = yf.mean(0), yf.std(0, correction=0)
    if (target_std <= 0).any():
        raise ValueError('Training physical targets must vary')
    yf, yv = (yf - target_mean) / target_std, (yv - target_mean) / target_std
    if protocol['feature_preprocessing'] == 'standardize':
        feature_mean, feature_std = xf.mean(0), xf.std(0, correction=0)
        feature_std = torch.where(feature_std > 1e-12, feature_std, 1.)
    else:
        feature_mean, feature_std = torch.zeros(xf.shape[1]), torch.ones(xf.shape[1])
    xf, xv = (xf - feature_mean) / feature_std, (xv - feature_mean) / feature_std
    if min(xf.shape) > 16000:
        raise ValueError('Closed-form fit would require excessive memory; use confirmed mean aggregation')
    # Existing solvers infer D and choose a dual system for flattened maps.
    from .probe_eval import RidgePath, knn_predictions
    if not lambdas or any(not np.isfinite(v) or v <= 0 for v in lambdas):
        raise ValueError('Ridge penalties must be finite and positive')
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks) or min(ks) > len(xf):
        raise ValueError('No valid kNN neighbors')
    path = RidgePath(xf, yf, device='cpu')
    linear_predictions = {lam: path.predict(xv, lam) for lam in lambdas}
    neighbor_predictions = knn_predictions(xf, yf, xv, ks, device='cpu')
    linear_choice = min(linear_predictions, key=lambda k: mse(linear_predictions[k], yv)['mean'])
    knn_choice = min(neighbor_predictions, key=lambda k: mse(neighbor_predictions[k], yv)['mean'])
    result = dict(format=1, protocol_sha256=protocol_sha, checkpoint_sha256=mt['checkpoint_sha256'],
                  aggregation=protocol['aggregation'], feature_dim=xf.shape[1],
                  target_names=['alpha', 'zeta'], target_mean=target_mean.tolist(), target_std=target_std.tolist(),
                  target_std_ddof=0, preprocessing=protocol['feature_preprocessing'],
                  train_ids_sha256=mt['sample_ids_sha256'], val_ids_sha256=mv['sample_ids_sha256'],
                  train_targets_sha256=mt['targets_sha256'], val_targets_sha256=mv['targets_sha256'],
                  linear={'selected_lambda': linear_choice, 'val_mse': mse(linear_predictions[linear_choice], yv),
                          'val_mse_by_lambda': {str(k): mse(v, yv) for k, v in linear_predictions.items()}},
                  knn={'selected_k': knn_choice, 'val_mse': mse(neighbor_predictions[knn_choice], yv),
                       'val_mse_by_k': {str(k): mse(v, yv) for k, v in neighbor_predictions.items()}},
                  test_accessed=False)
    # Model choices are finalized before the explicitly opted-in test cache is read.
    if test is not None:
        xt, yt, test_ids, ms = load_cache(test, 'test', protocol, protocol_sha, allow_test)
        if ms['checkpoint_sha256'] != mt['checkpoint_sha256'] or xt.shape[1] != xf.shape[1]:
            raise ValueError('Test features use a different checkpoint or shape')
        if set(test_ids) & (set(train_ids) | set(val_ids)):
            raise ValueError('Overlapping test identities')
        xt, yt = (xt - feature_mean) / feature_std, (yt - target_mean) / target_std
        result['linear']['test_mse'] = mse(path.predict(xt, linear_choice), yt)
        result['knn']['test_mse'] = mse(knn_predictions(xf, yf, xt, [knn_choice], device='cpu')[knn_choice], yt)
        result['test_accessed'] = True
        result['test_ids_sha256'] = ms['sample_ids_sha256']
        result['test_targets_sha256'] = ms['targets_sha256']
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return result


def compare(paths, allow_test=False):
    """Report matched results; never use test metrics to pick a checkpoint/configuration."""
    records = [json.loads(Path(path).read_text()) for path in paths]
    if len(records) < 2:
        raise ValueError('Compare at least two evaluation reports')
    identity_keys = ('protocol_sha256', 'aggregation', 'preprocessing', 'target_names', 'target_std_ddof',
                     'train_ids_sha256', 'val_ids_sha256', 'train_targets_sha256', 'val_targets_sha256')
    if any(any(record[key] != records[0][key] for key in identity_keys) for record in records[1:]):
        raise ValueError('Comparison requires identical protocol, splits, labels and aggregation')
    if any(record['test_accessed'] for record in records):
        guard_split('test', allow_test)
        if not all(record['test_accessed'] for record in records):
            raise ValueError('Do not mix validation-only and final test reports')
        for key in ('test_ids_sha256', 'test_targets_sha256'):
            if any(record[key] != records[0][key] for record in records):
                raise ValueError('Different test samples/labels')
    return [{'file': str(path), 'feature_dim': record['feature_dim'],
             'checkpoint_sha256': record['checkpoint_sha256'],
             'linear': record['linear'], 'knn': record['knn']} for path, record in zip(paths, records)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    ex = modes.add_parser('extract')
    ex.add_argument('--config', required=True)
    ex.add_argument('--checkpoint', required=True)
    ex.add_argument('--dataset-root', required=True)
    ex.add_argument('--split', choices=('train', 'val', 'test'), required=True)
    ex.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    ev = modes.add_parser('evaluate')
    ev.add_argument('--train', required=True)
    ev.add_argument('--val', required=True)
    ev.add_argument('--test')
    comparison = modes.add_parser('compare')
    comparison.add_argument('reports', nargs='+')
    comparison.add_argument('--allow-test', action='store_true')
    inv = modes.add_parser('inventory')
    inv.add_argument('--config', required=True)
    inv.add_argument('--dataset-root', required=True)
    inv.add_argument('--split', choices=('train', 'val', 'test'), required=True)
    inv.add_argument('--allow-test', action='store_true')
    for mode in (ex, ev):
        mode.add_argument('--protocol', required=True)
        mode.add_argument('--output', required=True)
        mode.add_argument('--allow-test', action='store_true')
    args = parser.parse_args(argv)
    if args.mode == 'extract':
        result = extract(compose(args.config), args.checkpoint, args.dataset_root, args.protocol,
                         args.split, args.output, args.device, args.allow_test)
    elif args.mode == 'evaluate':
        result = evaluate(args.train, args.val, args.protocol, args.output, args.test, args.allow_test)
    elif args.mode == 'compare':
        result = compare(args.reports, args.allow_test)
    else:
        result = inventory(compose(args.config), args.dataset_root, args.split, args.allow_test)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
