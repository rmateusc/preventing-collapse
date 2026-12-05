"""Representation statistics with explicit axes, sample limits and numerical policies."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DiagnosticsConfig:
    batch_size: int = 256
    feature_block_size: int = 256
    max_spectral_matrix_dim: int = 1024
    max_spectral_observations: int = 1024
    covariance_pairs: int = 4096
    pairwise_pairs: int = 2048
    seed: int = 42
    near_constant_std: float = 1e-6
    rank_rtol: float = None
    rank_atol: float = 0.
    negative_eigenvalue_rtol: float = 1e-10
    cosine_norm_epsilon: float = 0.

    def validate(self):
        for name in ('batch_size', 'feature_block_size', 'max_spectral_matrix_dim',
                     'max_spectral_observations', 'covariance_pairs', 'pairwise_pairs'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if min(self.max_spectral_matrix_dim, self.max_spectral_observations) < 2:
            raise ValueError('Spectral limits must permit at least two observations/dimensions')
        for name in ('near_constant_std', 'rank_atol', 'negative_eigenvalue_rtol', 'cosine_norm_epsilon'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.rank_rtol is not None and (not np.isfinite(self.rank_rtol) or self.rank_rtol < 0):
            raise ValueError('rank_rtol must be finite and nonnegative')
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')


class RepresentationView:
    """Read bounded row/feature blocks without materializing all channel positions.

    sample: N×D frozen probe embeddings. channel: N×C×... raw maps, or a
    flattened cache with its recorded raw_latent_shape supplied for reconstruction.
    """
    def __init__(self, array, level, *, raw_latent_shape=None):
        if not isinstance(array, np.ndarray) or array.dtype.kind not in 'fiu' or array.ndim < 2:
            raise ValueError('Expected a real NumPy array/memmap with at least two axes')
        if any(x < 1 for x in array.shape):
            raise ValueError('Empty representation axis')
        if level not in ('sample', 'channel'):
            raise ValueError('Representation level must be sample or channel')
        self.level, self.array = level, array
        self.cache_context = None
        self.sample_count = len(array)
        if raw_latent_shape is not None:
            raw_latent_shape = tuple(raw_latent_shape)
            if not raw_latent_shape or any(not isinstance(x, int) or x < 1 for x in raw_latent_shape):
                raise ValueError('Invalid raw latent shape')
            if int(np.prod(raw_latent_shape)) != int(np.prod(array.shape[1:])):
                raise ValueError('Raw shape disagrees with stored feature count')
        if level == 'sample':
            if array.ndim != 2:
                raise ValueError('Sample level requires explicit flattened probe features')
            self.n, self.d = array.shape
            self.raw_shape = raw_latent_shape
        else:
            shape = raw_latent_shape if array.ndim == 2 else tuple(array.shape[1:])
            if shape is None:
                raise ValueError('Channel reconstruction needs recorded raw_latent_shape')
            if array.ndim > 2 and raw_latent_shape is not None and shape != raw_latent_shape:
                raise ValueError('Raw latent axes disagree')
            self.raw_shape = shape
            self.d = shape[0]
            self.positions = int(np.prod(shape[1:]))
            self.n = self.sample_count * self.positions
            self.raw = array.reshape(self.sample_count, self.d, self.positions)
            if not np.shares_memory(self.raw, array):
                raise ValueError('Channel reconstruction would copy all data; supply a contiguous cache')
        if self.n < 2:
            raise ValueError('Covariance diagnostics require at least two observations')

    def read(self, rows, columns=None):
        rows = np.asarray(rows, dtype=np.int64)
        columns = np.arange(self.d) if columns is None else np.asarray(columns, dtype=np.int64)
        if rows.ndim != 1 or columns.ndim != 1 or np.any(rows < 0) or np.any(rows >= self.n):
            raise ValueError('Invalid observation selection')
        if np.any(columns < 0) or np.any(columns >= self.d):
            raise ValueError('Invalid feature selection')
        if self.level == 'sample':
            values = self.array[np.ix_(rows, columns)]
        else:
            values = self.raw[(rows // self.positions)[:, None], columns[None, :],
                              (rows % self.positions)[:, None]]
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Representation contains NaN or infinite values')
        return values

    def metadata(self):
        return {'level': self.level, 'source_shape': list(self.array.shape),
                'raw_latent_shape': list(self.raw_shape) if self.raw_shape is not None else None,
                'sample_count': self.sample_count, 'observation_count': self.n,
                'feature_dimension': self.d, 'pooling': 'none',
                'observation_axis': 'samples' if self.level == 'sample' else 'sample × temporal/spatial positions',
                'feature_axis': 'flattened latent coordinates' if self.level == 'sample' else 'encoder channels',
                'row_order': 'sample order' if self.level == 'sample' else 'sample, then flattened temporal/spatial position',
                'source_cache': self.cache_context}


def view_from_cache(features, manifest, level):
    """Consume arrays returned by open_cache; never duplicate cache/checkpoint loading."""
    if level == 'sample' and manifest['aggregation'] != 'flatten':
        raise ValueError('Sample diagnostics require the explicit downstream flatten cache')
    if tuple(features.shape) != (manifest['sample_count'], *manifest['feature_shape']):
        raise ValueError('Cache feature dimensions disagree with manifest')
    view = RepresentationView(features, level, raw_latent_shape=manifest['raw_latent_shape'])
    provenance, dataset = manifest.get('provenance', {}), manifest.get('dataset', {})
    view.cache_context = {'aggregation': manifest['aggregation'], 'split': dataset.get('split'),
                          'formal_evaluation': dataset.get('formal_evaluation'),
                          'checkpoint_sha256': provenance.get('checkpoint_sha256'),
                          'config_sha256': provenance.get('config_sha256')}
    return view


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {'count': 0, 'mean': None, 'std': None, 'min': None, 'max': None}
    return {'count': len(values), 'mean': float(values.mean()), 'std': float(values.std()),
            'min': float(values.min()), 'max': float(values.max())}


def spectral_summary(eigenvalues, observations, features, *, rank_rtol=None, rank_atol=0.,
                     negative_rtol=1e-10):
    """Summarize covariance eigenvalues (omitted dimensions are exact zeros).

    Threshold = rank_atol + rank_rtol * largest eigenvalue. Default rank_rtol
    is max(n,d)*float64 epsilon. Entropy uses natural logs and all positive values.
    """
    if observations < 2 or features < 1:
        raise ValueError('Invalid covariance dimensions')
    values = np.asarray(eigenvalues, dtype=np.float64)
    if values.ndim != 1 or len(values) > features or not np.isfinite(values).all():
        raise ValueError('Invalid eigenspectrum')
    if any(not np.isfinite(x) or x < 0 for x in (rank_atol, negative_rtol)):
        raise ValueError('Invalid eigenvalue tolerance')
    rtol = max(observations, features) * np.finfo(np.float64).eps if rank_rtol is None else rank_rtol
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError('Invalid rank tolerance')
    negative_limit = negative_rtol * (float(np.max(np.abs(values))) if len(values) else 0.)
    if not np.isfinite(negative_limit):
        raise ValueError('Negative eigenvalue tolerance overflowed')
    if np.any(values < -negative_limit):
        raise ValueError('Materially negative covariance eigenvalue')
    negative_count = int(np.sum(values < 0))
    values = np.sort(np.maximum(values, 0))[::-1]
    values = np.pad(values, (0, features - len(values)))
    trace = float(values.sum())
    if not np.isfinite(trace):
        raise ValueError('Covariance trace overflowed')
    tolerance = rank_atol + rtol * (float(values[0]) if len(values) else 0.)
    if not np.isfinite(tolerance):
        raise ValueError('Rank tolerance overflowed')
    positive = values[values > tolerance]
    rank = len(positive)
    attainable = min(observations - 1, features)
    if trace == 0:
        weights = np.zeros(features)
        cumulative = np.zeros(features)
        entropy = effective = participation = leading = 0.
        components = {str(p): 0 for p in (90, 95, 99)}
    else:
        weights = values / trace
        nonzero = weights[weights > 0]
        entropy = float(-np.sum(nonzero * np.log(nonzero)))
        effective = float(np.exp(entropy))
        participation = float(1 / np.sum(weights ** 2))
        leading = float(weights[0])
        cumulative = np.minimum(np.cumsum(weights), 1.)
        cumulative[-1] = 1.
        components = {str(p): int(np.searchsorted(cumulative, p / 100) + 1) for p in (90, 95, 99)}
    return {'eigenvalues': values.tolist(), 'normalized_weights': weights.tolist(),
            'cumulative_explained_variance': cumulative.tolist(), 'covariance_trace': trace,
            'spectral_entropy': entropy, 'effective_rank': effective, 'participation_ratio': participation,
            'numerical_rank': rank, 'rank_tolerance': float(tolerance), 'rank_rtol': float(rtol),
            'rank_atol': rank_atol, 'attainable_rank': attainable,
            'effective_rank_relative_to_attainable': effective / attainable,
            'components_for_variance_percent': components, 'largest_eigenvalue_share': leading,
            'positive_subspace_condition': float(positive[0] / positive[-1]) if rank else None,
            'full_covariance_condition': float(positive[0] / positive[-1]) if rank == features else None,
            'full_covariance_condition_status': 'finite' if rank == features else 'numerically singular',
            'clipped_negative_eigenvalues': negative_count, 'negative_eigenvalue_tolerance': negative_limit}


def _moments(view, cfg, covariance):
    count, mean, m2 = 0, np.zeros(view.d), np.zeros(view.d)
    cross = np.zeros((view.d, view.d)) if covariance else None
    norm_count, norm_mean, norm_m2, norm_min, norm_max = 0, 0., 0., float('inf'), 0.
    for start in range(0, view.n, cfg.batch_size):
        block = view.read(np.arange(start, min(start + cfg.batch_size, view.n)))
        size = len(block)
        local_mean = block[0] + (block - block[0]).mean(axis=0)
        centered = block - local_mean
        delta = local_mean - mean
        combined = count + size
        factor = count * size / combined
        m2 += np.einsum('ij,ij->j', centered, centered) + delta ** 2 * factor
        if covariance:
            cross += centered.T @ centered + np.outer(delta, delta) * factor
        mean += delta * size / combined
        count = combined
        norms = np.sqrt(np.einsum('ij,ij->i', block, block))
        nmean = float(norms.mean())
        ndelta = nmean - norm_mean
        ncombined = norm_count + size
        norm_m2 += float(np.sum((norms - nmean) ** 2)) + ndelta ** 2 * norm_count * size / ncombined
        norm_mean += ndelta * size / ncombined
        norm_count = ncombined
        norm_min, norm_max = min(norm_min, float(norms.min())), max(norm_max, float(norms.max()))
    variance = np.maximum(m2 / (count - 1), 0)
    return mean, variance, cross / (count - 1) if covariance else None, {
        'count': norm_count, 'mean': norm_mean, 'std': float(np.sqrt(max(0., norm_m2 / norm_count))),
        'min': norm_min, 'max': norm_max}


def _off_diagonal(view, cfg, mean, variance, covariance):
    if view.d == 1:
        return {'method': 'exact', 'ordered_pair_count': 0, 'mean_absolute_covariance': 0.,
                'mean_absolute_correlation': None, 'defined_correlation_pairs': 0}
    if covariance is not None:
        left, right = np.where(~np.eye(view.d, dtype=bool))
        values = covariance[left, right]
        method = 'exact'
    else:
        rng = np.random.default_rng(cfg.seed + 1)
        left = rng.integers(view.d, size=cfg.covariance_pairs)
        right = rng.integers(view.d - 1, size=cfg.covariance_pairs)
        right += right >= left
        values = np.zeros(len(left))
        for start in range(0, view.n, cfg.batch_size):
            rows = np.arange(start, min(start + cfg.batch_size, view.n))
            a = view.read(rows, left) - mean[left]
            b = view.read(rows, right) - mean[right]
            values += np.einsum('ij,ij->j', a, b)
        values /= view.n - 1
        method = 'uniform_ordered_feature_pairs_with_replacement'
    std = np.sqrt(variance)
    defined = (std[left] > cfg.near_constant_std) & (std[right] > cfg.near_constant_std)
    correlations = np.abs(values[defined] / std[left[defined]] / std[right[defined]])
    return {'method': method, 'ordered_pair_count': len(left),
            'mean_absolute_covariance': float(np.abs(values).mean()),
            'mean_absolute_correlation': float(np.minimum(correlations, 1.).mean()) if len(correlations) else None,
            'defined_correlation_pairs': int(defined.sum()),
            'total_ordered_feature_pairs': view.d * (view.d - 1), 'seed': cfg.seed + 1,
            'correlation_policy': 'exclude features at/below near_constant_std; roundoff clipped to [0,1]'}


def _observation_pairs(n, maximum, seed):
    total = n * (n - 1) // 2
    if total <= maximum:
        return np.asarray([(i, j) for i in range(n) for j in range(i + 1, n)], dtype=np.int64), True
    rng = np.random.default_rng(seed)
    pairs = set()
    while len(pairs) < maximum:
        a, b = rng.integers(n, size=2)
        if a != b:
            pairs.add((int(min(a, b)), int(max(a, b))))
    return np.asarray(sorted(pairs), dtype=np.int64), False


def _pairwise(view, cfg, *, include_values=False):
    pairs, exact = _observation_pairs(view.n, cfg.pairwise_pairs, cfg.seed + 2)
    squared_distance, dot, na, nb = (np.zeros(len(pairs)) for _ in range(4))
    for start in range(0, view.d, cfg.feature_block_size):
        columns = np.arange(start, min(start + cfg.feature_block_size, view.d))
        a, b = view.read(pairs[:, 0], columns), view.read(pairs[:, 1], columns)
        delta = a - b
        squared_distance += np.einsum('ij,ij->i', delta, delta)
        dot += np.einsum('ij,ij->i', a, b)
        na += np.einsum('ij,ij->i', a, a)
        nb += np.einsum('ij,ij->i', b, b)
    norma, normb = np.sqrt(na), np.sqrt(nb)
    valid = (norma > cfg.cosine_norm_epsilon) & (normb > cfg.cosine_norm_epsilon)
    cosine = np.clip(dot[valid] / norma[valid] / normb[valid], -1., 1.)
    result = {'method': 'all_unordered_distinct_pairs' if exact else 'uniform_unordered_pairs_without_replacement',
            'pair_count': len(pairs), 'total_possible_pairs': view.n * (view.n - 1) // 2,
            'self_pairs_excluded': True, 'seed': cfg.seed + 2,
            'undefined_cosine_pairs': int((~valid).sum()),
            'cosine_similarity': _summary(cosine),
            'euclidean_distance': _summary(np.sqrt(squared_distance))}
    if include_values:
        result['cosine_values'] = cosine.tolist()
        result['euclidean_values'] = np.sqrt(squared_distance).tolist()
    return result


def diagnose(view, config=DiagnosticsConfig(), *, sections=None):
    """Compute diagnostics, not a categorical verdict or a downstream quality score."""
    config.validate()
    sections = set(sections or ('basic', 'spectral', 'off_diagonal', 'pairwise'))
    if sections - {'basic', 'spectral', 'off_diagonal', 'pairwise'}:
        raise ValueError('Unknown diagnostic section')
    use_covariance = view.d <= min(view.n, config.max_spectral_matrix_dim) and bool(sections & {'spectral', 'off_diagonal'})
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            mean, variance, covariance, norms = _moments(view, config, use_covariance)
            spectrum, spectral_n = None, view.n
            if 'spectral' in sections:
                if covariance is not None:
                    eigenvalues = np.linalg.eigvalsh(covariance)
                    spectral_n = view.n
                    indices = None
                    method = 'streaming_full_feature_covariance'
                else:
                    spectral_n = min(view.n, config.max_spectral_observations, config.max_spectral_matrix_dim)
                    rng = np.random.default_rng(config.seed)
                    indices = np.arange(view.n) if spectral_n == view.n else np.sort(rng.choice(view.n, spectral_n, replace=False))
                    gram = np.zeros((spectral_n, spectral_n))
                    for start in range(0, view.d, config.feature_block_size):
                        columns = np.arange(start, min(start + config.feature_block_size, view.d))
                        block = view.read(indices, columns)
                        block -= block[0] + (block - block[0]).mean(axis=0)
                        gram += block @ block.T
                    eigenvalues = np.linalg.eigvalsh(gram / (spectral_n - 1))
                    method = 'feature_blocked_centered_observation_gram'
                spectrum = spectral_summary(eigenvalues, spectral_n, view.d,
                                            rank_rtol=config.rank_rtol, rank_atol=config.rank_atol,
                                            negative_rtol=config.negative_eigenvalue_rtol)
                spectrum.update({'method': method, 'observation_count': spectral_n,
                                 'full_observation_count': view.n, 'subsampled': spectral_n != view.n,
                                 'observation_indices': indices.tolist() if indices is not None else None,
                                 'seed': config.seed, 'centered_on': 'spectral observations',
                                 'full_data_attainable_rank': min(view.n - 1, view.d)})
            std = np.sqrt(variance)
            basic = {'per_dimension_mean': mean.tolist(), 'per_dimension_variance': variance.tolist(),
                     'per_dimension_std': std.tolist(), 'variance_ddof': 1,
                     'near_constant_dimension_count': int(np.sum(std <= config.near_constant_std)),
                     'near_constant_dimension_fraction': float(np.mean(std <= config.near_constant_std)),
                     'near_constant_std_threshold': config.near_constant_std,
                     'embedding_norm': norms, 'covariance_trace': float(variance.sum())}
            off_diagonal = _off_diagonal(view, config, mean, variance, covariance) if 'off_diagonal' in sections else None
            pairwise = _pairwise(view, config) if 'pairwise' in sections else None
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError(f'Diagnostics numerical failure: {exc}') from exc
    warnings = ['Rank alone does not establish physical usefulness or learned collapse.',
                'Empirical covariance rank cannot exceed min(observations-1, features).']
    if spectral_n != view.n:
        warnings.append('Spectrum uses a deterministic observation subset; its trace/rank are not full-data estimates without qualification.')
    if covariance is None and 'off_diagonal' in sections:
        warnings.append('Off-diagonal magnitudes estimate full-observation statistics over sampled feature pairs.')
    if view.level == 'channel':
        warnings.append('Channel observations include correlated positions; observation count is not an independent-sample count. This is not a reproduction of chunked predictor/target VICReg loss.')
    return {'schema_version': 1, 'representation': view.metadata(), 'configuration': asdict(config),
            'requested_sections': sorted(sections | {'basic'}),
            'basic': basic, 'off_diagonal': off_diagonal, 'pairwise': pairwise,
            'spectral': spectrum, 'warnings': warnings}
