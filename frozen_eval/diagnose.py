"""Frozen representation diagnostics and epoch trajectories; no training or test plots."""
import argparse
from dataclasses import asdict
import json
from importlib import metadata as package_metadata
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np
import torch

from . import evaluate
from .cache import open_cache
from .diagnostics import DiagnosticsConfig, diagnose, view_from_cache
from .encoder import canonical_json, file_sha256, source_provenance
from .plotting import collect_plot_data, plot_diagnostics, plot_physical_parameters, plot_trajectory
from .preprocessing import FeatureSplit
from .sampling import sampling_summary

EPOCH = re.compile(r'^ConvEncoder_(\d+)\.pth$')


def discover_checkpoints(directory, epochs=(1, 9, 19, 29), *, all_epochs=False):
    available = {}
    for path in Path(directory).glob('ConvEncoder_*.pth'):
        match = EPOCH.fullmatch(path.name)
        if match:
            index = int(match.group(1))
            if index in available:
                raise ValueError(f'Duplicate epoch index {index}')
            available[index] = path
    selected = sorted(available) if all_epochs else sorted(epochs)
    if len(set(selected)) != len(selected):
        raise ValueError('Duplicate requested epochs')
    missing = set(selected) - set(available)
    if not selected or missing:
        raise ValueError(f'Missing requested epoch checkpoints {sorted(missing)}; available: {sorted(available)}')
    return [(index, available[index]) for index in selected]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument('--checkpoint', type=Path)
    sources.add_argument('--checkpoint-dir', type=Path)
    sources.add_argument('--cache-index', type=Path, nargs='+', help='One or more evaluation cache_index.json files')
    p.add_argument('--config', type=Path)
    p.add_argument('--dataset-root', type=Path)
    p.add_argument('--protocol', type=Path)
    p.add_argument('--cache-root', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--split', choices=('train', 'valid'), default='valid')
    p.add_argument('--levels', choices=('sample', 'channel'), nargs='+', default=['sample', 'channel'])
    p.add_argument('--diagnostics', choices=('all', 'basic', 'spectral', 'off_diagonal', 'pairwise'), nargs='+', default=['all'])
    p.add_argument('--device', default='cpu')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke-limit', type=int)
    p.add_argument('--smoke-sampling', choices=('leading', 'distributed'),
                   help='Extraction defaults to leading; caches retain their original sampling')
    p.add_argument('--epochs', type=int, nargs='+')
    p.add_argument('--all-epochs', action='store_true')
    p.add_argument('--max-spectral-observations', type=int, default=1024)
    p.add_argument('--max-spectral-matrix-dim', type=int, default=1024)
    p.add_argument('--statistics-batch-size', type=int, default=256)
    p.add_argument('--feature-block-size', type=int, default=256)
    p.add_argument('--covariance-pairs', type=int, default=4096)
    p.add_argument('--pairwise-pairs', type=int, default=2048)
    p.add_argument('--near-constant-std', type=float, default=1e-6)
    p.add_argument('--rank-rtol', type=float)
    p.add_argument('--rank-atol', type=float, default=0.)
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--plot-samples', type=int, default=256)
    p.add_argument('--heatmap-features', type=int, default=32)
    p.add_argument('--parameter-plots', action='store_true')
    p.add_argument('--pca-fit-samples', type=int, default=512)
    p.add_argument('--probe-mode', choices=('none', 'linear', 'knn', 'both'), default='none')
    p.add_argument('--probe-epochs', type=int)
    p.add_argument('--probe-warmup-epochs', type=int)
    p.add_argument('--probe-knn-neighbors', type=int, nargs='+', default=[1, 5])
    return p


def _write_csv(path, rows, fields):
    import csv
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


METRIC_FIELDS = ['epoch_index', 'checkpoint_sha256', 'level', 'split', 'observations', 'sample_count',
                 'feature_dimension', 'spectral_observations', 'attainable_rank', 'effective_rank',
                 'effective_rank_relative_to_attainable', 'participation_ratio', 'numerical_rank',
                 'covariance_trace', 'spectral_covariance_trace', 'near_constant_dimension_fraction',
                 'largest_eigenvalue_share', 'components_90', 'components_95', 'components_99',
                 'linear_validation_mse', 'knn_validation_mse']
EIGEN_FIELDS = ['epoch_index', 'checkpoint_sha256', 'level', 'component', 'eigenvalue', 'normalized_weight', 'cumulative_variance']


def _metric_row(result, epoch, manifest, split, probe_scores):
    rep, basic, spectral = result['representation'], result['basic'], result.get('spectral') or {}
    row = {'epoch_index': epoch, 'checkpoint_sha256': manifest['provenance']['checkpoint_sha256'],
           'level': rep['level'], 'split': split, 'observations': rep['observation_count'],
           'sample_count': rep['sample_count'], 'feature_dimension': rep['feature_dimension'],
           'spectral_observations': spectral.get('observation_count'),
           'covariance_trace': basic['covariance_trace'], 'spectral_covariance_trace': spectral.get('covariance_trace'),
           'near_constant_dimension_fraction': basic['near_constant_dimension_fraction'],
           'linear_validation_mse': probe_scores.get('linear'), 'knn_validation_mse': probe_scores.get('knn')}
    for key in ('attainable_rank', 'effective_rank', 'effective_rank_relative_to_attainable',
                'participation_ratio', 'numerical_rank', 'largest_eigenvalue_share'):
        row[key] = spectral.get(key)
    for percentage in (90, 95, 99):
        row[f'components_{percentage}'] = spectral.get('components_for_variance_percent', {}).get(str(percentage))
    return row


def _load_splits(index_path, args):
    index = json.loads(Path(index_path).read_text())
    if index.get('schema_version') != 1:
        raise ValueError('Unsupported cache index')
    names = {args.split}
    if args.parameter_plots or args.probe_mode != 'none':
        names |= {'train', 'valid'}
    arrays, manifests = {}, {}
    for name in sorted(names):
        entry = index['splits'][name]
        evaluate.check_cache_split(entry, name)
        features, targets, manifest = open_cache(entry['path'], entry['expected_identity'], repository_root=evaluate.ROOT)
        evaluate._check_metadata(manifest, name, smoke_limit=args.smoke_limit, aggregation=None,
                                 smoke_sampling=args.smoke_sampling, seed=args.seed, targets=targets)
        arrays[name] = features, targets
        manifests[name] = manifest
    evaluate.compatible(manifests)
    return arrays, manifests


def _trajectory_signature(manifest):
    return {'dataset': manifest['dataset'], 'feature_shape': manifest['feature_shape'],
            'raw_latent_shape': manifest['raw_latent_shape'], 'aggregation': manifest['aggregation'],
            'target_file_sha256': manifest['files']['targets.npy'],
            'config_sha256': manifest['provenance']['config_sha256'],
            'extraction_source': manifest['provenance']['source']}


def _extract(checkpoint, args, output):
    argv = ['--mode', 'extract', '--checkpoint', str(checkpoint), '--config', str(args.config),
            '--dataset-root', str(args.dataset_root), '--protocol', str(args.protocol),
            '--cache-root', str(args.cache_root), '--output-dir', str(output),
            '--device', args.device, '--batch-size', str(args.batch_size), '--seed', str(args.seed)]
    if args.smoke_limit is not None:
        argv += ['--smoke-limit', str(args.smoke_limit)]
    if args.smoke_sampling is not None:
        argv += ['--smoke-sampling', args.smoke_sampling]
    evaluate.run(evaluate.parser().parse_args(argv))
    return output / 'cache_index.json'


def run(args):
    started, cpu_started = time.perf_counter(), time.process_time()
    if args.smoke_sampling is not None and args.smoke_limit is None:
        raise ValueError('--smoke-sampling requires --smoke-limit; formal evaluation is unchanged')
    if len(set(args.levels)) != len(args.levels):
        raise ValueError('Duplicate representation levels')
    if args.no_plots and args.parameter_plots:
        raise ValueError('Parameter plots conflict with --no-plots')
    if args.epochs is not None and args.all_epochs:
        raise ValueError('Use --epochs or --all-epochs, not both')
    cfg = DiagnosticsConfig(batch_size=args.statistics_batch_size, feature_block_size=args.feature_block_size,
                            max_spectral_matrix_dim=args.max_spectral_matrix_dim,
                            max_spectral_observations=args.max_spectral_observations,
                            covariance_pairs=args.covariance_pairs, pairwise_pairs=args.pairwise_pairs,
                            seed=args.seed, near_constant_std=args.near_constant_std,
                            rank_rtol=args.rank_rtol, rank_atol=args.rank_atol)
    cfg.validate()
    sections = None if 'all' in args.diagnostics else args.diagnostics
    if args.cache_index:
        if any(value is not None for value in (args.config, args.dataset_root, args.protocol, args.cache_root)):
            raise ValueError('Cache analysis cannot be mixed with extraction arguments')
        if args.epochs is not None or args.all_epochs:
            raise ValueError('Choose cache index files explicitly; epoch selection applies to checkpoint directories')
        inputs = []
        for index_path in args.cache_index:
            index = json.loads(index_path.read_text())
            provenance = index['splits'][args.split]['expected_identity']['provenance']
            checkpoint = Path(provenance['checkpoint_path'])
            match = EPOCH.fullmatch(checkpoint.name)
            inputs.append((int(match.group(1)) if match else None, checkpoint, index_path))
        if len(inputs) > 1 and (any(item[0] is None for item in inputs) or len({item[0] for item in inputs}) != len(inputs)):
            raise ValueError('Cache trajectories require unique epoch-based ConvEncoder_N.pth identities')
        inputs.sort(key=lambda item: item[0] if item[0] is not None else -1)
    else:
        if any(value is None for value in (args.config, args.dataset_root, args.protocol, args.cache_root)):
            raise ValueError('Live diagnostics require config, dataset-root, protocol and cache-root')
        if args.checkpoint_dir:
            chosen = discover_checkpoints(args.checkpoint_dir, args.epochs or (1, 9, 19, 29), all_epochs=args.all_epochs)
        else:
            if args.epochs is not None or args.all_epochs:
                raise ValueError('Epoch selection requires --checkpoint-dir')
            match = EPOCH.fullmatch(args.checkpoint.name)
            chosen = [(int(match.group(1)) if match else None, args.checkpoint)]
        inputs = [(epoch, checkpoint, None) for epoch, checkpoint in chosen]
    output = evaluate.outside_repository(args.output_dir)
    for _, checkpoint, _ in inputs:
        parent = checkpoint.resolve().parent
        if output == parent or parent in output.parents:
            raise ValueError('Diagnostics must be separate from checkpoint directories')
    output.mkdir(parents=True, exist_ok=False)
    rows, all_eigenvalues, checkpoints, signature = [], [], [], None
    for epoch, checkpoint, input_index in inputs:
        folder = output / (f'epoch-{epoch}' if epoch is not None else 'single-checkpoint')
        folder.mkdir()
        index_path = input_index or _extract(checkpoint, args, folder / 'extraction')
        arrays, manifests = _load_splits(index_path, args)
        manifest = manifests[args.split]
        current_signature = _trajectory_signature(manifest)
        if signature is None:
            signature = current_signature
        elif canonical_json(signature) != canonical_json(current_signature):
            raise ValueError('Trajectory samples, targets, architecture/config, preprocessing or extraction source differ')
        probe_scores = {}
        if args.probe_mode != 'none':
            argv = ['--mode', args.probe_mode, '--cache-index', str(index_path), '--output-dir', str(folder / 'probes'),
                    '--device', args.device, '--seed', str(args.seed), '--knn-neighbors', *map(str, args.probe_knn_neighbors)]
            if args.smoke_limit is not None:
                argv += ['--smoke-limit', str(args.smoke_limit)]
            if args.smoke_sampling is not None:
                argv += ['--smoke-sampling', args.smoke_sampling]
            if args.probe_epochs is not None:
                argv += ['--linear-epochs', str(args.probe_epochs)]
            if args.probe_warmup_epochs is not None:
                argv += ['--linear-warmup-epochs', str(args.probe_warmup_epochs)]
            probe_report = evaluate.run(evaluate.parser().parse_args(argv))
            probe_scores = {method: records[0]['mean_standardized_mse'] for method, records in probe_report['metrics'].items()}
        parameter_report = None
        if args.parameter_plots:
            train, valid = [FeatureSplit.from_cache(*arrays[name], manifests[name], allow_smoke=args.smoke_limit is not None)
                            for name in ('train', 'valid')]
            parameter_report = plot_physical_parameters(train, valid, folder / 'physical_parameters', seed=args.seed,
                                                       fit_samples=args.pca_fit_samples, plot_samples=args.plot_samples,
                                                       formal_evaluation=manifest['dataset']['formal_evaluation'])
            evaluate.write_json(folder / 'physical_parameters.json', parameter_report)
        checkpoint_rows, checkpoint_eigenvalues, level_reports = [], [], {}
        for level in args.levels:
            view = view_from_cache(arrays[args.split][0], manifest, level)
            result = diagnose(view, cfg, sections=sections)
            level_folder = folder / level
            level_folder.mkdir()
            evaluate.write_json(level_folder / 'diagnostics.json', result)
            figure_files = []
            if not args.no_plots:
                plot_data = collect_plot_data(view, result, max_observations=args.plot_samples, max_features=args.heatmap_features)
                evaluate.write_json(level_folder / 'plot_data.json', plot_data)
                figure_files = plot_diagnostics(result, plot_data, level_folder / 'figures')
                evaluate.write_json(level_folder / 'figure_manifest.json', {
                    'representation': result['representation'], 'configuration': result['configuration'],
                    'figures': {name: file_sha256(level_folder / 'figures' / name) for name in figure_files},
                    'sampling': {'norm_observation_indices': plot_data['norm_observation_indices'],
                                 'heatmap_features': plot_data['heatmap']['feature_indices'] if plot_data['heatmap'] else []}})
            row = _metric_row(result, epoch, manifest, args.split, probe_scores)
            checkpoint_rows.append(row)
            spectrum = result.get('spectral')
            if spectrum:
                for index, (value, weight, cumulative) in enumerate(zip(spectrum['eigenvalues'], spectrum['normalized_weights'], spectrum['cumulative_explained_variance']), 1):
                    checkpoint_eigenvalues.append({'epoch_index': epoch, 'checkpoint_sha256': row['checkpoint_sha256'],
                                                  'level': level, 'component': index, 'eigenvalue': value,
                                                  'normalized_weight': weight, 'cumulative_variance': cumulative})
            level_reports[level] = {'representation': result['representation'], 'warnings': result['warnings'],
                                    'metrics': row, 'figure_files': figure_files}
        _write_csv(folder / 'representation_metrics.csv', checkpoint_rows, METRIC_FIELDS)
        _write_csv(folder / 'eigenvalues.csv', checkpoint_eigenvalues, EIGEN_FIELDS)
        checkpoint_report = {'schema_version': 1, 'complete': True, 'epoch_index': epoch,
                             'checkpoint': manifest['provenance'], 'cache_index': str(index_path.resolve()),
                             'cache_manifest_identity': {'configuration': manifest['provenance']['config_sha256'],
                                                         'targets': manifest['files']['targets.npy']},
                             'smoke_sampling': {name: sampling_summary(m['dataset'], targets=arrays[name][1])
                                                for name, m in manifests.items()},
                             'levels': level_reports, 'parameters': parameter_report, 'probe_scores': probe_scores}
        evaluate.write_json(folder / 'diagnostic_manifest.json', checkpoint_report)
        checkpoints.append(checkpoint_report)
        rows.extend(checkpoint_rows)
        all_eigenvalues.extend(checkpoint_eigenvalues)
    _write_csv(output / 'representation_metrics.csv', rows, METRIC_FIELDS)
    _write_csv(output / 'checkpoint_trajectory.csv', rows, METRIC_FIELDS)
    _write_csv(output / 'eigenvalues.csv', all_eigenvalues, EIGEN_FIELDS)
    if not args.no_plots:
        plot_trajectory(rows, output / 'effective_rank_comparison.png', formal_evaluation=manifest['dataset']['formal_evaluation'])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        matplotlib_version = package_metadata.version('matplotlib')
    except package_metadata.PackageNotFoundError:
        matplotlib_version = None
    report = {'schema_version': 1, 'complete': True, 'checkpoint_count': len(checkpoints),
              'diagnostic_configuration': asdict(cfg), 'levels': args.levels, 'split': args.split,
              'software': {'numpy': np.__version__, 'torch': str(torch.__version__), 'matplotlib': matplotlib_version},
              'plot_configuration': {'enabled': not args.no_plots, 'plot_samples': args.plot_samples,
                                     'heatmap_features': args.heatmap_features, 'parameter_plots': args.parameter_plots,
                                     'pca_fit_samples': args.pca_fit_samples},
              'requested_sections': args.diagnostics, 'source': source_provenance(evaluate.ROOT),
              'formal_evaluation': manifest['dataset']['formal_evaluation'],
              'protocol': manifest['dataset']['protocol'], 'checkpoints': checkpoints,
              'compute': {'wall_seconds': time.perf_counter() - started, 'process_cpu_seconds': time.process_time() - cpu_started,
                          'peak_process_rss_bytes': int(rss if sys.platform == 'darwin' else rss * 1024),
                          'peak_scope': 'process lifetime; may include earlier work in a reused interpreter',
                          'requested_device': args.device, 'diagnostic_device': 'cpu', 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                          'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated(args.device)) if args.device.startswith('cuda') and torch.cuda.is_available() else None},
              'sampling_warnings': [warning for item in checkpoints
                                    for summary in item['smoke_sampling'].values() if summary
                                    for warning in summary.get('warnings', []) + summary['target_diversity']['warnings']],
              'warnings': ['No test data is accessed or visualized.', 'High rank/PCA separation do not establish predictive usefulness.',
                           'Residual covariance loss does not prove collapse; regularization losses need not be comparable.',
                           'Trajectory consistency checks do not certify globally independent simulations.',
                           'NONFORMAL SMOKE: not scientific findings' if args.smoke_limit is not None else 'Formal protocol remains the owner\'s responsibility.']}
    evaluate.write_json(output / 'diagnostic_manifest.json', report)
    return report


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        report = run(args)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, np.linalg.LinAlgError) as exc:
        p.exit(1, f'Diagnostics failed: {exc}\n')
    print(f"Completed {report['checkpoint_count']} checkpoint(s); outputs: {args.output_dir}")
    for warning in report['sampling_warnings']:
        print(f'WARNING: {warning}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
