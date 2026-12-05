"""Headless, bounded diagnostic figures and training-fitted physical-parameter PCA."""
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import numpy as np

from .diagnostics import DiagnosticsConfig, _moments, _pairwise
from .preprocessing import batches, validate_pair


def _pyplot():
    # Avoid font-cache writes to the repository or a read-only home directory.
    if 'MPLCONFIGDIR' not in os.environ:
        os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp(prefix='dl-matplotlib-')
    if 'XDG_CACHE_HOME' not in os.environ:
        os.environ['XDG_CACHE_HOME'] = os.environ['MPLCONFIGDIR']
        (Path(os.environ['XDG_CACHE_HOME']) / 'fontconfig').mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg', force=True)
    from matplotlib import pyplot as plt
    return plt


def _save(fig, path):
    plt = _pyplot()
    fig.tight_layout()
    fig.savefig(path, dpi=130, metadata={'Software': 'physical-representation-learning'})
    plt.close(fig)


def _histogram_edges(values, bins=30):
    """Build finite, strictly increasing float64 edges without changing values.

    Near-constant ranges may contain fewer representable edges than requested.
    Constants use NumPy's usual +/-0.5 display range, or adjacent finite floats
    when that padding rounds away. Empty distributions have no bin edges.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Histogram values must be a finite 1D distribution')
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError('Histogram bin count must be a positive integer')
    if not values.size:
        return None
    lower, upper = float(values.min()), float(values.max())
    if lower == upper:
        value = lower
        lower, upper = value - .5, value + .5
        with np.errstate(over='ignore'):
            if lower == value:
                lower = float(np.nextafter(value, -np.inf))
            if upper == value:
                upper = float(np.nextafter(value, np.inf))
        # At float64 endpoints only the inward neighbor is finite.
        if not np.isfinite(lower):
            lower = value
        if not np.isfinite(upper):
            upper = value
    if np.isfinite(upper - lower):
        edges = np.linspace(lower, upper, bins + 1)
    else:
        # Opposite-sign extremes can overflow the span despite finite endpoints.
        fractions = np.linspace(0., 1., max(2, bins) + 1)
        edges = (1. - fractions) * lower + fractions * upper
    # Rounding can duplicate linspace edges over a one/few-ULP range. Preserve
    # endpoints and merge duplicates rather than perturbing the observations.
    edges = np.unique(np.concatenate(([lower], np.clip(edges, lower, upper), [upper])))
    if len(edges) < 2 or not np.isfinite(edges).all() or not np.all(edges[1:] > edges[:-1]):
        raise ValueError('Cannot construct representable histogram edges')
    return edges


def _histogram(ax, values, *, bins=30, empty_label='No values'):
    edges = _histogram_edges(values, bins)
    if edges is None:
        ax.text(.5, .5, empty_label, ha='center', transform=ax.transAxes)
        return None
    return ax.hist(values, bins=edges)


def _indices(n, limit, seed):
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError('Plot/PCA limits must be positive integers')
    return np.arange(n) if n <= limit else np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def collect_plot_data(view, result, *, max_observations=256, max_features=32):
    cfg = DiagnosticsConfig(**result['configuration'])
    rows = _indices(view.n, max_observations, cfg.seed + 10)
    _indices(view.d, max_features, cfg.seed)  # validate the feature limit
    columns = np.unique(np.linspace(0, view.d - 1, min(view.d, max_features), dtype=int))
    squared_norm = np.zeros(len(rows))
    for start in range(0, view.d, cfg.feature_block_size):
        block = view.read(rows, np.arange(start, min(start + cfg.feature_block_size, view.d)))
        squared_norm += np.einsum('ij,ij->i', block, block)
    heatmap = None
    if result.get('off_diagonal') is not None:
        class SelectedFeatures:
            n, d = view.n, len(columns)
            def read(self, selection):
                return view.read(selection, columns)
        _, variance, covariance, _ = _moments(SelectedFeatures(), cfg, True)
        std = np.sqrt(variance)
        valid = std > cfg.near_constant_std
        denominator = np.outer(std, std)
        mask = valid[:, None] & valid[None, :]
        correlation = np.full(covariance.shape, np.nan)
        correlation[mask] = np.clip(covariance[mask] / denominator[mask], -1, 1)
        heatmap = {'feature_indices': columns.tolist(), 'observation_count': view.n,
                   'covariance': covariance.tolist(),
                   'correlation': [[float(x) if np.isfinite(x) else None for x in row] for row in correlation],
                   'selection': 'evenly spaced coordinates; full observations; sample covariance ddof=1'}
    pairwise = _pairwise(view, cfg, include_values=True) if result.get('pairwise') is not None else None
    return {'norm_observation_indices': rows.tolist(), 'norms': np.sqrt(squared_norm).tolist(),
            'norm_sampling_seed': cfg.seed + 10, 'heatmap': heatmap, 'pairwise': pairwise}


def plot_diagnostics(result, plot_data, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    plt = _pyplot()
    rep = result['representation']
    title = f"{rep['level']} | observations={rep['observation_count']:,}, features={rep['feature_dimension']:,}"
    context = rep.get('source_cache') or {}
    details = []
    if context.get('split'):
        details.append(context['split'])
    if context.get('checkpoint_sha256'):
        details.append('checkpoint ' + context['checkpoint_sha256'][:10])
    if context.get('formal_evaluation') is False:
        details.append('NONFORMAL SMOKE')
    if details:
        title += '\n' + ' | '.join(details)
    files = []
    def save(fig, filename):
        _save(fig, output / filename)
        files.append(filename)
    spectrum = result.get('spectral')
    if spectrum is not None:
        values = np.asarray(spectrum['eigenvalues'])
        x = np.arange(1, len(values) + 1)
        subtitle = f"spectrum observations={spectrum['observation_count']}; subset={spectrum['subsampled']}"
        for logarithmic in (False, True):
            fig, ax = plt.subplots(figsize=(7, 4))
            positive = values > 0
            if logarithmic and positive.any():
                ax.semilogy(x[positive], values[positive])
                ax.text(.98, .95, f'{int((~positive).sum())} zero eigenvalues omitted', ha='right', va='top', transform=ax.transAxes)
            elif logarithmic:
                ax.text(.5, .5, 'Zero covariance: no positive eigenvalues', ha='center', transform=ax.transAxes)
            else:
                ax.plot(x, values)
            ax.set(xlabel='Covariance component (descending)', ylabel='Eigenvalue (latent units squared)',
                   title=title + '\n' + subtitle)
            save(fig, 'eigenspectrum_log.png' if logarithmic else 'eigenspectrum.png')
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(x, spectrum['cumulative_explained_variance'])
        for threshold in (.9, .95, .99):
            ax.axhline(threshold, linestyle=':', alpha=.5)
        ax.set(xlabel='Covariance components retained', ylabel='Cumulative variance fraction', ylim=(0, 1.02), title=title + '\n' + subtitle)
        save(fig, 'cumulative_variance.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    _histogram(ax, result['basic']['per_dimension_std'])
    ax.axvline(result['configuration']['near_constant_std'], linestyle=':', color='red', label='Near-constant threshold')
    ax.set(xlabel='Feature standard deviation (latent units, ddof=1)', ylabel='Feature count', title=title)
    ax.legend()
    save(fig, 'std_distribution.png')
    heatmap = plot_data['heatmap']
    if heatmap is not None:
        for name in ('covariance', 'correlation'):
            fig, ax = plt.subplots(figsize=(7, 5))
            matrix = np.asarray(heatmap[name], dtype=float)
            opts = {'vmin': -1, 'vmax': 1} if name == 'correlation' else {}
            image = ax.imshow(np.ma.masked_invalid(matrix), cmap='coolwarm', **opts)
            fig.colorbar(image, ax=ax, label='Correlation' if name == 'correlation' else 'Covariance (latent units squared)')
            ticks = np.arange(len(heatmap['feature_indices']))
            ax.set_xticks(ticks[::max(1, len(ticks) // 8)])
            ax.set_yticks(ticks[::max(1, len(ticks) // 8)])
            labels = [str(heatmap['feature_indices'][i]) for i in ticks[::max(1, len(ticks) // 8)]]
            ax.set_xticklabels(labels, rotation=45)
            ax.set_yticklabels(labels)
            ax.set(xlabel='Feature coordinate', ylabel='Feature coordinate', title=title + '\nSelected coordinates; all observations')
            if name == 'correlation' and not np.isfinite(matrix).any():
                ax.text(.5, .5, 'All correlations undefined', ha='center', transform=ax.transAxes)
            save(fig, f'{name}_heatmap.png')
    pairwise = plot_data['pairwise']
    if pairwise is not None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key, label in zip(axes, ('cosine_values', 'euclidean_values'), ('Cosine similarity', 'Euclidean distance (latent units)')):
            _histogram(ax, pairwise[key], empty_label='No defined pairs')
            ax.set(xlabel=label, ylabel='Pair count')
        fig.suptitle(title + f"\nPairs={pairwise['pair_count']}; undefined cosine={pairwise['undefined_cosine_pairs']}")
        save(fig, 'pairwise_distributions.png')
    fig, ax = plt.subplots(figsize=(7, 4))
    _histogram(ax, plot_data['norms'])
    ax.set(xlabel='Uncentered embedding L2 norm (latent units)', ylabel='Observation count',
           title=title + f"\nNorm histogram uses {len(plot_data['norms'])} deterministic observations")
    save(fig, 'norm_distribution.png')
    return files


@dataclass
class TrainingPCA:
    mean: np.ndarray
    components: np.ndarray
    metadata: dict

    @classmethod
    def fit(cls, train, *, max_samples=512, seed=42, feature_block_size=256):
        if train.split != 'train':
            raise ValueError('PCA may be fitted on training embeddings only')
        if feature_block_size < 1:
            raise ValueError('Invalid PCA feature block size')
        rows = _indices(len(train.features), max_samples, seed)
        if len(rows) < 2:
            raise ValueError('PCA needs at least two training observations')
        n, d = len(rows), train.features.shape[1]
        mean, gram = np.zeros(d), np.zeros((n, n))
        for part in batches(d, feature_block_size):
            block = np.asarray(train.features[np.ix_(rows, np.arange(part.start, part.stop))], dtype=float)
            mean[part] = block[0] + (block - block[0]).mean(axis=0)
            block -= mean[part]
            gram += block @ block.T
        values, vectors = np.linalg.eigh(gram)
        order = np.argsort(values)[::-1][:min(2, n, d)]
        components = np.zeros((2, d))
        tolerance = max(n, d) * np.finfo(float).eps * max(0., float(values[-1]))
        for component, index in enumerate(order):
            if values[index] > tolerance:
                for part in batches(d, feature_block_size):
                    block = np.asarray(train.features[np.ix_(rows, np.arange(part.start, part.stop))], dtype=float) - mean[part]
                    components[component, part] = vectors[:, index] @ block / np.sqrt(values[index])
                pivot = np.argmax(np.abs(components[component]))
                if components[component, pivot] < 0:
                    components[component] *= -1
        if not np.isfinite(mean).all() or not np.isfinite(components).all():
            raise ValueError('Non-finite PCA fit')
        return cls(mean, components, {'fit_split': 'train', 'fit_sample_indices': rows.tolist(),
                                     'fit_sample_ids': [train.sample_ids[i] for i in rows],
                                     'fit_count': n, 'feature_dimension': d, 'seed': seed,
                                     'method': 'training-subset-centered Gram PCA; two components; no labels used',
                                     'component_sign': 'largest absolute loading positive',
                                     'constant_policy': 'unsupported components are zero'})

    def transform(self, split, rows=None, *, batch_size=64):
        if split.split == 'test':
            raise ValueError('Test-set visualizations are prohibited during development')
        if split.features.shape[1] != len(self.mean):
            raise ValueError('PCA feature dimensions disagree')
        rows = np.arange(len(split.features)) if rows is None else np.asarray(rows, dtype=int)
        output = np.zeros((len(rows), 2))
        for part in batches(len(rows), batch_size):
            output[part] = (np.asarray(split.features[rows[part]], dtype=float) - self.mean) @ self.components.T
        if not np.isfinite(output).all():
            raise ValueError('Non-finite PCA projections')
        return output


def plot_physical_parameters(train, valid, output_dir, *, seed=42, fit_samples=512, plot_samples=512, formal_evaluation=None):
    if train is None or valid is None:
        return {'skipped': 'Optional train/validation targets not supplied', 'files': []}
    validate_pair(train, valid, required_split='valid')
    pca = TrainingPCA.fit(train, max_samples=fit_samples, seed=seed)
    rows = {part.split: _indices(len(part.features), plot_samples, seed) for part in (train, valid)}
    projections = {part.split: pca.transform(part, rows[part.split]) for part in (train, valid)}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    plt, files = _pyplot(), []
    for column, name in enumerate(('alpha', 'zeta')):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
        low, high = float(train.targets[:, column].min()), float(train.targets[:, column].max())
        if low == high:
            low, high = low - .5, high + .5
        for ax, part in zip(axes, (train, valid)):
            coordinates = projections[part.split]
            scatter = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=part.targets[rows[part.split], column],
                                 s=12, cmap='viridis', vmin=low, vmax=high)
            ax.set(xlabel='PC1 (latent units)', ylabel='PC2 (latent units)',
                   title=f'{part.split}: {len(coordinates)} observations; training-fitted PCA')
        fig.colorbar(scatter, ax=axes[-1], label=f'{name} (original parameter value; training color range)')
        status = ' | NONFORMAL SMOKE' if formal_evaluation is False else ' | exploratory'
        fig.suptitle(f'Sample embeddings colored by {name}; PCA fit on {pca.metadata["fit_count"]} training samples' + status)
        name_png = f'pca_{name}.png'
        _save(fig, output / name_png)
        files.append(name_png)
    np.savez(output / 'pca_transform.npz', mean=pca.mean, components=pca.components)
    from .encoder import file_sha256
    transform_hash = file_sha256(output / 'pca_transform.npz')
    return {'files': files, 'pca': pca.metadata, 'transform_file': 'pca_transform.npz', 'transform_sha256': transform_hash,
            'formal_evaluation': formal_evaluation, 'plot_sample_indices': {key: value.tolist() for key, value in rows.items()},
            'interpretation': 'Visual separation is exploratory and does not establish predictive performance.'}


def plot_validation_predictions(valid, predictions, normalizer, sample_ids, output_dir):
    if valid.split != 'valid' or tuple(sample_ids) != valid.sample_ids:
        raise ValueError('Prediction plots require aligned validation sample IDs')
    predictions = np.asarray(predictions, dtype=float)
    if predictions.shape != valid.targets.shape or not np.isfinite(predictions).all():
        raise ValueError('Invalid validation predictions')
    targets = normalizer.transform(valid.targets)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    plt, files = _pyplot(), []
    for errors in (False, True):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for column, (ax, name) in enumerate(zip(axes, ('alpha', 'zeta'))):
            if errors:
                _histogram(ax, predictions[:, column] - targets[:, column])
                ax.set(xlabel=f'{name} prediction - target (training z-score)', ylabel='Validation sample count')
            else:
                ax.scatter(targets[:, column], predictions[:, column], s=10)
                lower = float(min(targets[:, column].min(), predictions[:, column].min()))
                upper = float(max(targets[:, column].max(), predictions[:, column].max()))
                ax.plot([lower, upper], [lower, upper], linestyle=':', color='black')
                ax.set(xlabel=f'True {name} (training z-score)', ylabel=f'Predicted {name} (training z-score)')
        fig.suptitle('Frozen probe validation errors' if errors else 'Frozen probe validation predictions')
        filename = 'validation_errors.png' if errors else 'validation_predictions.png'
        _save(fig, output / filename)
        files.append(filename)
    return {'files': files, 'split': 'valid', 'normalization': normalizer.metadata()}


def plot_trajectory(rows, output_path, *, formal_evaluation=None):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plotted = False
    for level in sorted({row['level'] for row in rows}):
        selected = [row for row in rows if row['level'] == level and row['effective_rank'] is not None]
        if not selected:
            continue
        plotted = True
        labels = [str(row['epoch_index']) if row['epoch_index'] is not None else 'single' for row in selected]
        for ax, key in zip(axes, ('effective_rank', 'participation_ratio')):
            ax.plot(np.arange(len(selected)), [row[key] for row in selected], marker='o', label=level)
            ax.set_xticks(np.arange(len(selected)))
            ax.set_xticklabels(labels)
            ax.set(xlabel='Zero-based checkpoint epoch', ylabel=key.replace('_', ' '))
            ax.legend()
    if not plotted:
        for ax, label in zip(axes, ('Effective rank', 'Participation ratio')):
            ax.set(xlabel='Zero-based checkpoint epoch', ylabel=label)
            ax.text(.5, .5, 'Spectral diagnostics not requested', ha='center', transform=ax.transAxes)
    status = ' | NONFORMAL SMOKE' if formal_evaluation is False else ''
    fig.suptitle('Representation trajectory; matched samples/settings' + status + '\nSample and channel axes are distinct; rank does not establish physical usefulness')
    _save(fig, Path(output_path))
