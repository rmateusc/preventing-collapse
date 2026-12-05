"""Train-only target scaling and validated, named frozen feature splits."""
from dataclasses import dataclass

import numpy as np

LABEL_ORDER = ('alpha', 'zeta')


def batches(count, batch_size):
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    for start in range(0, count, batch_size):
        yield slice(start, min(start + batch_size, count))


def finite_matrix(array, name, batch_size=1024):
    if not isinstance(array, np.ndarray) or array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f'{name} must be a nonempty 2D NumPy array/memmap')
    if array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be real numeric')
    for part in batches(len(array), batch_size):
        if not np.isfinite(array[part]).all():
            raise ValueError(f'{name} contains non-finite values')


@dataclass(frozen=True)
class FeatureSplit:
    features: np.ndarray
    targets: np.ndarray
    split: str
    sample_ids: tuple
    label_order: tuple = LABEL_ORDER

    def __post_init__(self):
        if self.split not in ('train', 'valid', 'test'):
            raise ValueError('Use canonical train, valid or test split')
        if tuple(self.label_order) != LABEL_ORDER:
            raise ValueError('Targets must be explicitly ordered alpha, zeta')
        finite_matrix(self.features, 'Features')
        finite_matrix(self.targets, 'Targets')
        if self.targets.shape != (len(self.features), 2):
            raise ValueError('Feature/target alignment mismatch')
        if len(self.sample_ids) != len(self.features) or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError('Sample IDs must be unique and aligned')
        if not all(isinstance(x, str) for x in self.sample_ids):
            raise ValueError('Sample IDs must be strings')

    @classmethod
    def from_cache(cls, features, targets, manifest, *, allow_smoke=False):
        """Use only after cache.open_cache verifies identity and checksums."""
        if manifest['aggregation'] != 'flatten' or features.ndim != 2:
            raise ValueError('Probes require explicitly approved flattened features, not implicit pooling')
        data = manifest['dataset']
        if data.get('formal_evaluation') is not True and not allow_smoke:
            raise ValueError('Nonformal/smoke cache requires explicit allow_smoke=True')
        return cls(features, targets, data['split'], tuple(data['sample_ids']), tuple(data['label_order']))


def validate_pair(train, query, *, required_split=None, allow_test=False):
    if train.split != 'train':
        raise ValueError('Reference/fitting split must be train')
    if required_split is not None and query.split != required_split:
        raise ValueError(f'This operation requires {required_split}, never test selection')
    if query.split == 'test' and not allow_test:
        raise ValueError('Test prediction requires explicit opt-in')
    if train.features.shape[1] != query.features.shape[1]:
        raise ValueError('Feature dimensions disagree')
    if query.split != 'train' and set(train.sample_ids) & set(query.sample_ids):
        raise ValueError('Reference/query sample identities overlap')


@dataclass(frozen=True)
class TargetNormalizer:
    mean: np.ndarray
    scale: np.ndarray
    population_std: np.ndarray
    constant_targets: tuple
    count: int
    epsilon: float

    @classmethod
    def fit(cls, train, *, epsilon=1e-12, batch_size=1024):
        if train.split != 'train':
            raise ValueError('Target normalization may be fitted on train only')
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError('epsilon must be finite and nonnegative')
        # Stable parallel-Welford accumulation without loading all targets at once.
        count, mean, m2 = 0, np.zeros(2), np.zeros(2)
        for part in batches(len(train.targets), batch_size):
            values = np.asarray(train.targets[part], dtype=np.float64)
            size = len(values)
            local_mean = values.mean(axis=0)
            delta = local_mean - mean
            total = count + size
            m2 += ((values - local_mean) ** 2).sum(axis=0) + delta ** 2 * count * size / total
            mean += delta * size / total
            count = total
        std = np.sqrt(m2 / count)
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError('Target statistics overflowed')
        constant = std <= epsilon
        return cls(mean, np.where(constant, 1., std), std, tuple(bool(x) for x in constant), count, epsilon)

    def transform(self, values):
        return (values - self.mean) / self.scale

    def inverse(self, values):
        return values * self.scale + self.mean

    def metadata(self):
        return {'fit_split': 'train', 'label_order': list(LABEL_ORDER), 'mean': self.mean.tolist(),
                'scale': self.scale.tolist(), 'population_std': self.population_std.tolist(),
                'constant_targets': list(self.constant_targets), 'constant_threshold': self.epsilon,
                'constant_policy': 'scale=1; retain differences from training mean',
                'count': self.count, 'ddof': 0, 'feature_preprocessing': 'none',
                'warnings': ['Training-constant targets do not have a defined z-score; scale=1 fallback recorded'] if any(self.constant_targets) else []}


def mse_metrics(predictions_standardized, query, normalizer):
    """Primary standardized per-target MSE and arithmetic mean; supplementary units."""
    finite_matrix(predictions_standardized, 'Predictions')
    if predictions_standardized.shape != query.targets.shape:
        raise ValueError('Prediction shape does not match targets')
    error_sum = np.zeros(2)
    for part in batches(len(query.targets), 1024):
        delta = predictions_standardized[part] - normalizer.transform(query.targets[part])
        error_sum += np.square(delta, dtype=np.float64).sum(axis=0)
    mse = error_sum / len(query.targets)
    if not np.isfinite(mse).all():
        raise ValueError('MSE overflowed')
    physical = mse * normalizer.scale ** 2
    return {'split': query.split, 'sample_count': len(query.targets),
            'standardized_mse': dict(zip(LABEL_ORDER, mse.tolist())),
            'mean_standardized_mse': float(mse.mean()),
            'original_scale_mse': dict(zip(LABEL_ORDER, physical.tolist())),
            'constant_targets': list(normalizer.constant_targets)}


def training_mean_metrics(train, query, normalizer, *, allow_test=False):
    validate_pair(train, query, allow_test=allow_test)
    return mse_metrics(np.zeros((len(query.targets), 2)), query, normalizer)
