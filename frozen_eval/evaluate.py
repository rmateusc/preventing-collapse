"""Frozen evaluation CLI. Real-data execution belongs on authorized NYU HPC jobs."""
import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch

from .cache import SCHEMA_VERSION, extract_embeddings, open_cache
from .data import EvaluationProtocol, assert_disjoint, build_dataset
from .encoder import canonical_json, file_sha256, load_config, load_encoder, source_provenance
from .preprocessing import FeatureSplit, mse_metrics, training_mean_metrics
from .probes import KNNConfig, LinearConfig, select_knn, select_linear
from .sampling import sampling_policy, sampling_summary

ROOT = Path(__file__).resolve().parents[1]
IDENTITY_KEYS = ('schema_version', 'provenance', 'dataset', 'aggregation')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def outside_repository(path):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Evaluation outputs and raw caches must be outside the repository')
    return path


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--mode', choices=('extract', 'linear', 'knn', 'both'), default='both')
    result.add_argument('--checkpoint', type=Path)
    result.add_argument('--config', type=Path, help='Prefer resolved config.yaml saved with the checkpoint')
    result.add_argument('--dataset-root', type=Path, help='Existing active_matter directory')
    result.add_argument('--protocol', type=Path, help='Explicit EvaluationProtocol JSON, not inferred')
    result.add_argument('--cache-root', type=Path)
    result.add_argument('--cache-index', type=Path, help='Reuse a previously exported cache_index.json')
    result.add_argument('--output-dir', type=Path, required=True, help='New directory outside Git')
    result.add_argument('--device', default='cpu')
    result.add_argument('--batch-size', type=int, default=8, help='Encoder extraction batch size')
    result.add_argument('--seed', type=int, default=42)
    result.add_argument('--aggregation', choices=('raw', 'flatten'), help='Must agree with protocol/index')
    result.add_argument('--split', choices=('valid', 'test'), default='valid', help='Always selects on train/valid before optional test')
    result.add_argument('--allow-test', action='store_true')
    result.add_argument('--smoke-limit', type=int, help='Nonformal deterministic subset, 1..128')
    result.add_argument('--smoke-sampling', choices=('leading', 'distributed'),
                        help='Extraction defaults to leading; cache-only defaults to recorded provenance')
    result.add_argument('--linear-epochs', type=int)
    result.add_argument('--linear-batch-size', type=int)
    result.add_argument('--linear-lr', type=float)
    result.add_argument('--linear-weight-decay', type=float)
    result.add_argument('--linear-warmup-epochs', type=int)
    result.add_argument('--linear-min-lr', type=float)
    result.add_argument('--linear-scheduler', choices=('none', 'cosine'))
    result.add_argument('--knn-neighbors', type=int, nargs='+', default=[1, 5, 10])
    result.add_argument('--knn-weights', choices=('uniform', 'distance'), nargs='+', default=['uniform'])
    result.add_argument('--knn-query-batch-size', type=int, default=32)
    result.add_argument('--knn-reference-batch-size', type=int, default=256)
    return result


def check_cache_split(entry, split):
    # Reject a mislabeled index before opening/hashing any target/feature file.
    if entry['expected_identity']['dataset']['split'] != split:
        raise ValueError('Cache index split disagrees with request; files were not opened')


def _check_metadata(manifest, split, *, smoke_limit, aggregation,
                    smoke_sampling=None, seed=42, targets=None):
    data = manifest['dataset']
    if data['split'] != split or data['dataset'] != 'active_matter':
        raise ValueError('Cache split/dataset disagrees with requested split')
    protocol = EvaluationProtocol(**data['protocol'])
    protocol.validate(smoke_limit=smoke_limit)
    if data['smoke_limit'] != smoke_limit or data['formal_evaluation'] != (smoke_limit is None):
        raise ValueError('Smoke/formal cache identity mismatch')
    if manifest['aggregation'] != protocol.aggregation:
        raise ValueError('Cache aggregation differs from protocol')
    if aggregation is not None and aggregation != manifest['aggregation']:
        raise ValueError('Requested aggregation differs from cache')
    count = manifest['sample_count']
    if count != len(data['sample_ids']) or count != len(data['samples']):
        raise ValueError('Cache sample counts disagree')
    if smoke_limit is None and (count != protocol.expected_counts[split] or count != data['full_split_count']):
        raise ValueError('Formal cache has unexpected count')
    if smoke_limit is not None and count != min(smoke_limit, data['full_split_count']):
        raise ValueError('Smoke cache does not contain the requested deterministic subset')
    if data['label_order'] != ['alpha', 'zeta'] or data['noise_std'] != 0:
        raise ValueError('Cache label order/noise is incompatible')
    sampling_summary(data, targets=targets, requested_strategy=smoke_sampling, seed=seed)
    return protocol


def compatible(manifests):
    first = next(iter(manifests.values()))
    identity = first['provenance']
    for current in manifests.values():
        if canonical_json(current['provenance']) != canonical_json(identity):
            raise ValueError('Splits were extracted from different checkpoint/config/source identities')
        for key in ('protocol', 'label_order', 'preprocessing', 'formal_evaluation', 'smoke_limit'):
            if canonical_json(current['dataset'][key]) != canonical_json(first['dataset'][key]):
                raise ValueError(f'Incompatible split preprocessing/protocol: {key}')
        if sampling_policy(current['dataset']) != sampling_policy(first['dataset']):
            raise ValueError('Incompatible split sampling strategy/seed')
        if current['feature_shape'] != first['feature_shape'] or current['raw_latent_shape'] != first['raw_latent_shape']:
            raise ValueError('Split latent dimensions disagree')
    # Reuse extraction integrity checks on cached metadata without opening other data.
    assert_disjoint(*(SimpleNamespace(split=m['dataset']['split'], inventory=m['dataset']['inventory'],
                                      samples=m['dataset']['samples']) for m in manifests.values()))


def export_metrics(path, method, records):
    fields = ['method', 'split', 'target', 'standardized_mse', 'original_scale_mse', 'sample_count']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for target in ('alpha', 'zeta', 'mean'):
                writer.writerow({'method': method, 'split': record['split'], 'target': target,
                                 'standardized_mse': record['mean_standardized_mse'] if target == 'mean' else record['standardized_mse'][target],
                                 'original_scale_mse': '' if target == 'mean' else record['original_scale_mse'][target],
                                 'sample_count': record['sample_count']})


def run(args):
    started = time.perf_counter()
    if args.smoke_sampling is not None and args.smoke_limit is None:
        raise ValueError('--smoke-sampling requires --smoke-limit; formal evaluation is unchanged')
    if args.batch_size < 1:
        raise ValueError('Extraction batch-size must be positive')
    if args.split == 'test' and (not args.allow_test or args.mode == 'extract' or args.smoke_limit is not None):
        raise ValueError('Test requires --allow-test, a probe mode and a formal protocol (no smoke test)')
    if args.allow_test and args.split != 'test':
        raise ValueError('--allow-test requires --split test')
    if args.cache_index:
        if any(value is not None for value in (args.dataset_root, args.protocol, args.cache_root)):
            raise ValueError('Cache-only mode cannot be mixed with extraction paths')
        if bool(args.config) != bool(args.checkpoint):
            raise ValueError('Optional cache artifact verification needs both --checkpoint and --config')
        index = json.loads(args.cache_index.read_text())
        if index.get('schema_version') != 1:
            raise ValueError('Unsupported cache index')
        entries = index['splits']
        config = load_config(args.config) if args.config else None
        provenance = None
        encoder = protocol = None
    else:
        if any(value is None for value in (args.checkpoint, args.config, args.dataset_root, args.protocol, args.cache_root)):
            raise ValueError('Extraction requires checkpoint, config, dataset-root, protocol and cache-root')
        config = load_config(args.config)
        protocol = EvaluationProtocol(**json.loads(args.protocol.read_text()))
        protocol.validate(smoke_limit=args.smoke_limit)
        if args.aggregation is not None and args.aggregation != protocol.aggregation:
            raise ValueError('Aggregation differs from protocol')
        if args.mode != 'extract' and protocol.aggregation != 'flatten':
            raise ValueError('Probes need explicit flatten aggregation; no implicit pooling')
        encoder, provenance = load_encoder(args.checkpoint, config, args.device)
        entries = {}
    output = outside_repository(args.output_dir)
    # Never write results beside or into training checkpoint artifacts.
    checkpoint = args.checkpoint
    if checkpoint is None and args.cache_index:
        checkpoint = Path(entries['train']['expected_identity']['provenance']['checkpoint_path'])
    if checkpoint and (output == checkpoint.resolve().parent or checkpoint.resolve().parent in output.parents):
        raise ValueError('Use a separate evaluation directory, not the checkpoint directory')
    if args.cache_root:
        cache_root = outside_repository(args.cache_root)
        if checkpoint and (cache_root == checkpoint.resolve().parent or checkpoint.resolve().parent in cache_root.parents):
            raise ValueError('Cache root must be separate from checkpoints')
    output.mkdir(parents=True, exist_ok=False)
    manifests, arrays, datasets = {}, {}, {}

    def acquire(split):
        nonlocal config, provenance
        if args.cache_index:
            entry = entries[split]
            check_cache_split(entry, split)
            # Index identities are trusted caller input, independently checked against files.
            values, targets, manifest = open_cache(entry['path'], entry['expected_identity'], repository_root=ROOT)
        else:
            dataset = build_dataset(args.dataset_root, config, protocol, split,
                                    smoke_limit=args.smoke_limit, allow_test=(split == 'test' and args.allow_test),
                                    smoke_sampling=args.smoke_sampling or 'leading', sampling_seed=args.seed)
            datasets[split] = dataset
            assert_disjoint(*datasets.values())
            expected = {'schema_version': SCHEMA_VERSION, 'provenance': provenance,
                        'dataset': dataset.cache_metadata(), 'aggregation': protocol.aggregation}
            digest = hashlib.sha256(canonical_json(expected).encode()).hexdigest()
            path = cache_root / f'{split}-{digest[:24]}'
            if not path.exists():
                extract_embeddings(encoder, dataset, path, provenance, aggregation=protocol.aggregation,
                                   repository_root=ROOT, device=args.device, batch_size=args.batch_size)
            values, targets, manifest = open_cache(path, expected, repository_root=ROOT)
            entries[split] = {'path': str(path), 'expected_identity': expected}
        _check_metadata(manifest, split, smoke_limit=args.smoke_limit, aggregation=args.aggregation,
                        smoke_sampling=args.smoke_sampling, seed=args.seed, targets=targets)
        if config is None:
            config = manifest['provenance']['configuration']
        if args.cache_index and args.checkpoint:
            if file_sha256(args.checkpoint) != manifest['provenance']['checkpoint_sha256']:
                raise ValueError('Requested checkpoint differs from cache')
            digest = hashlib.sha256(canonical_json(config).encode()).hexdigest()
            if digest != manifest['provenance']['config_sha256']:
                raise ValueError('Requested config differs from cache')
        manifests[split] = manifest
        compatible(manifests)
        arrays[split] = (values, targets)
        return manifest

    acquire('train')
    acquire('valid')
    index_export = {'schema_version': 1, 'splits': {name: entries[name] for name in manifests}}
    write_json(output / 'cache_index.json', index_export)
    first = manifests['train']
    selection = {'schema_version': 1, 'selection_split': 'valid', 'seed': args.seed,
                 'encoder_checkpoint_sha256': first['provenance']['checkpoint_sha256'],
                 'config_sha256': first['provenance']['config_sha256'], 'methods': {}}
    models, records = {}, {}
    if args.mode != 'extract':
        train, valid = (FeatureSplit.from_cache(*arrays[name], manifests[name], allow_smoke=args.smoke_limit is not None)
                        for name in ('train', 'valid'))
        if args.mode in ('linear', 'both'):
            cfg = LinearConfig.from_config(config, seed=args.seed)
            overrides = {name: getattr(args, 'linear_' + name) for name in
                         ('epochs', 'batch_size', 'lr', 'weight_decay', 'warmup_epochs', 'min_lr', 'scheduler')
                         if getattr(args, 'linear_' + name) is not None}
            cfg = replace(cfg, **overrides)
            model, summary = select_linear(train, valid, [cfg], device=args.device)
            models['linear'] = model
            selection['methods']['linear'] = {'selection': summary, 'probe': model.metadata()}
        if args.mode in ('knn', 'both'):
            candidates = [KNNConfig(k, weights, query_batch_size=args.knn_query_batch_size,
                                    reference_batch_size=args.knn_reference_batch_size)
                          for k, weights in itertools.product(args.knn_neighbors, args.knn_weights)]
            model, summary = select_knn(train, valid, candidates)
            models['knn'] = model
            selection['methods']['knn'] = {'selection': summary, 'probe': model.metadata()}
        for name, model in models.items():
            records[name] = [mse_metrics(model.predict(valid), valid, model.normalizer)]
        normalizer = next(iter(models.values())).normalizer
        records['training_mean'] = [training_mean_metrics(train, valid, normalizer)]
        selection['normalization'] = normalizer.metadata()
        # Commit selection to disk BEFORE touching the test cache or dataset.
        write_json(output / 'selection.json', selection)
        if args.split == 'test':
            acquire('test')
            test = FeatureSplit.from_cache(*arrays['test'], manifests['test'])
            for name, model in models.items():
                records[name].append(mse_metrics(model.predict(test, allow_test=True), test, model.normalizer))
            records['training_mean'].append(training_mean_metrics(train, test, normalizer, allow_test=True))
        for name, values in records.items():
            filename = 'linear_probe_metrics.csv' if name == 'linear' else f'{name}_metrics.csv'
            export_metrics(output / filename, name, values)
    warnings = [first['dataset']['identity_limitations']]
    summaries = {name: sampling_summary(m['dataset'], targets=arrays[name][1]) for name, m in manifests.items()}
    for summary in summaries.values():
        if summary:
            warnings.extend(summary.get('warnings', []))
            warnings.extend(summary['target_diversity']['warnings'])
    if args.smoke_limit is not None:
        warnings.append('NONFORMAL SMOKE TEST: outputs are functional checks, not scientific performance estimates')
    if models:
        warnings.extend(normalizer.metadata()['warnings'])
    write_json(output / 'cache_index.json', {'schema_version': 1, 'splits': {name: entries[name] for name in manifests}})
    result = {'schema_version': 1, 'complete': True, 'mode': args.mode,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'runtime_seconds': time.perf_counter() - started, 'seed': args.seed,
              'device': args.device, 'extraction_batch_size': args.batch_size,
              'execution': {'cache_only': bool(args.cache_index), 'knn_device': 'cpu',
                            'linear_device': args.device if 'linear' in models else None,
                            'slurm_job_id': os.environ.get('SLURM_JOB_ID')},
              'checkpoint': first['provenance'], 'evaluation_source': source_provenance(ROOT),
              'software': {'torch': str(torch.__version__), 'numpy': np.__version__},
              'protocol': first['dataset']['protocol'], 'formal_evaluation': first['dataset']['formal_evaluation'],
              'smoke_sampling': summaries,
              'split_counts': {name: m['sample_count'] for name, m in manifests.items()},
              'full_split_counts': {name: m['dataset']['full_split_count'] for name, m in manifests.items()},
              'feature_shape': first['feature_shape'], 'raw_latent_shape': first['raw_latent_shape'],
              'label_order': first['dataset']['label_order'], 'selection': selection if models else None,
              'metrics': records, 'warnings': warnings,
              'cache_manifest_sha256': {name: file_sha256(Path(entries[name]['path']) / 'manifest.json') for name in manifests}}
    write_json(output / 'evaluation_manifest.json', result)
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        result = run(args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as exc:
        cli.exit(1, f'Evaluation failed: {exc}\n')
    print(f"Completed {result['mode']} evaluation; results: {args.output_dir}")
    for warning in result['warnings']:
        print(f'WARNING: {warning}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
