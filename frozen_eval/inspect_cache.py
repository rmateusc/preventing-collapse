"""Inspect verified train/validation caches without loading an encoder or test data."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import evaluate
from .cache import open_cache
from .diagnostics import DiagnosticsConfig, RepresentationView, _moments
from .sampling import sampling_summary


def inspect(index_path, *, smoke_limit, smoke_sampling=None, seed=42):
    index = json.loads(Path(index_path).read_text())
    if index.get('schema_version') != 1:
        raise ValueError('Unsupported cache index')
    reports, manifests = {}, {}
    for name in ('train', 'valid'):
        entry = index['splits'][name]
        evaluate.check_cache_split(entry, name)
        features, targets, manifest = open_cache(entry['path'], entry['expected_identity'], repository_root=evaluate.ROOT)
        evaluate._check_metadata(manifest, name, smoke_limit=smoke_limit, aggregation='flatten',
                                 smoke_sampling=smoke_sampling, seed=seed, targets=targets)
        if len(features) == 1:
            mean = np.asarray(features[0], dtype=np.float64)
            if not np.isfinite(mean).all():
                raise ValueError('Non-finite embedding values')
            population_variance = np.zeros_like(mean)
        else:
            mean, variance, _, _ = _moments(RepresentationView(features, 'sample'),
                                            DiagnosticsConfig(batch_size=64), False)
            population_variance = variance * (len(features) - 1) / len(features)
        global_mean = mean.mean()
        reports[name] = {'embedding_shape': list(features.shape), 'embedding_dtype': str(features.dtype),
                         'all_values_finite': True, 'feature_std_ddof': 0,
                         'overall_embedding_std': float(np.sqrt(np.mean(population_variance + (mean - global_mean) ** 2))),
                         'mean_per_feature_std': float(np.sqrt(population_variance).mean()),
                         'sampling': sampling_summary(manifest['dataset'], targets=targets,
                                                      requested_strategy=smoke_sampling, seed=seed),
                         'sample_ids': manifest['dataset']['sample_ids'],
                         'trajectory_ids': sorted({s['trajectory_identity'] for s in manifest['dataset']['samples']})}
        manifests[name] = manifest
    evaluate.compatible(manifests)
    return reports


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-index', type=Path, required=True)
    p.add_argument('--smoke-limit', type=int, required=True)
    p.add_argument('--smoke-sampling', choices=('leading', 'distributed'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output-json', type=Path, help='New JSON file outside the repository; never overwritten')
    args = p.parse_args(argv)
    try:
        report = inspect(args.cache_index, smoke_limit=args.smoke_limit,
                         smoke_sampling=args.smoke_sampling, seed=args.seed)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(1, f'Cache inspection failed: {exc}\n')
    if args.output_json:
        try:
            output = evaluate.outside_repository(args.output_json)
            with output.open('x') as handle:
                json.dump(report, handle, indent=2, allow_nan=False)
                handle.write('\n')
        except (OSError, ValueError) as exc:
            p.exit(1, f'Cannot write inspection report: {exc}\n')
        print(f'Cache inspection saved to {output}')
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
