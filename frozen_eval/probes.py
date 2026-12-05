"""A single linear layer and train-reference kNN; no backbone access."""
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from .preprocessing import TargetNormalizer, batches, mse_metrics, validate_pair


@dataclass(frozen=True)
class LinearConfig:
    epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    seed: int = 42
    bias: bool = True
    scheduler: str = 'cosine'
    warmup_epochs: int = 2
    min_lr: float = 0.

    @classmethod
    def from_config(cls, config, *, seed=42):
        ft = config['ft']
        if ft.get('task', 'regression') != 'regression' or ft.get('head_type', 'linear') != 'linear' or ft.get('use_attentive_pooling', False):
            raise ValueError('Only single-layer regression probe configurations are supported')
        return cls(epochs=ft.get('num_epochs', 100), batch_size=ft.get('batch_size', 32),
                   lr=ft.get('lr', 1e-3), weight_decay=ft.get('weight_decay', .01), seed=seed,
                   scheduler=ft.get('lr_scheduler', 'none'),
                   warmup_epochs=ft.get('lr_scheduler_warmup_epochs', 0), min_lr=ft.get('min_lr', 0.))

    def validate(self):
        for name in ('epochs', 'batch_size'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if (not all(math.isfinite(v) for v in (self.lr, self.weight_decay, self.min_lr)) or
                self.lr <= 0 or self.weight_decay < 0 or not 0 <= self.min_lr <= self.lr):
            raise ValueError('Invalid learning rate/decay')
        if self.scheduler not in ('none', 'cosine'):
            raise ValueError('Scheduler must be none or cosine')
        if not isinstance(self.warmup_epochs, int) or not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError('warmup_epochs must be nonnegative and below epochs')
        if not isinstance(self.seed, int) or not isinstance(self.bias, bool):
            raise ValueError('Invalid seed or bias flag')


def _tensor(values, device):
    # Copy memmap slices to writable RAM; never mutate the feature cache.
    result = torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).to(device)
    if not torch.isfinite(result).all():
        raise ValueError('Input exceeds float32 probe range')
    return result


class LinearProbe:
    def __init__(self, layer, normalizer, train, config, selected_epoch, history):
        self.layer, self.normalizer, self.train = layer, normalizer, train
        self.config, self.selected_epoch, self.history = config, selected_epoch, history

    def predict(self, query, *, allow_test=False, batch_size=1024):
        validate_pair(self.train, query, allow_test=allow_test)
        device = next(self.layer.parameters()).device
        predictions = np.empty((len(query.targets), 2), dtype=np.float64)
        self.layer.eval()
        with torch.inference_mode():
            for part in batches(len(query.targets), batch_size):
                predictions[part] = self.layer(_tensor(query.features[part], device)).cpu().numpy()
        if not np.isfinite(predictions).all():
            raise ValueError('Non-finite linear predictions')
        return predictions

    def metadata(self):
        return {'method': 'single_linear_layer', 'configuration': asdict(self.config),
                'selected_epoch_index': self.selected_epoch, 'selection_split': 'valid',
                'selection_metric': 'mean_standardized_mse',
                'normalization': self.normalizer.metadata(), 'epoch_history': self.history}


def fit_linear(train, valid, config=LinearConfig(), *, device='cpu'):
    validate_pair(train, valid, required_split='valid')
    config.validate()
    normalizer = TargetNormalizer.fit(train)
    # Local CPU initialization/shuffle generators avoid changing caller RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        layer = torch.nn.Linear(train.features.shape[1], 2, bias=config.bias)
    layer.to(device)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(config.seed)
    history, best, best_state, best_epoch = [], float('inf'), None, None
    updates_per_epoch = math.ceil(len(train.targets) / config.batch_size)
    total_updates = updates_per_epoch * config.epochs
    warmup_updates = updates_per_epoch * config.warmup_epochs
    probe = LinearProbe(layer, normalizer, train, config, None, history)
    update = 0
    for epoch in range(config.epochs):
        layer.train()
        order = torch.randperm(len(train.targets), generator=generator).numpy()
        for part in batches(len(order), config.batch_size):
            if config.scheduler == 'cosine':
                if update < warmup_updates:
                    lr = config.min_lr + (config.lr - config.min_lr) * (update + 1) / warmup_updates
                else:
                    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates - 1)
                    lr = config.min_lr + .5 * (config.lr - config.min_lr) * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group['lr'] = lr
            rows = order[part]
            x = _tensor(train.features[rows], device)
            y = _tensor(normalizer.transform(train.targets[rows]), device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(layer(x), y)
            if not torch.isfinite(loss):
                raise ValueError('Linear training loss became non-finite')
            loss.backward()
            optimizer.step()
            update += 1
        predictions = probe.predict(valid)
        metrics = mse_metrics(predictions, valid, normalizer)
        score = metrics['mean_standardized_mse']
        history.append({'epoch_index': epoch, 'validation_mean_standardized_mse': score})
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in layer.state_dict().items()}
    layer.load_state_dict(best_state)
    layer.eval()
    layer.requires_grad_(False)
    probe.selected_epoch = best_epoch
    return probe


@dataclass(frozen=True)
class KNNConfig:
    neighbors: int = 5
    weights: str = 'uniform'
    metric: str = 'euclidean'
    query_batch_size: int = 32
    reference_batch_size: int = 256

    def validate(self, reference_count):
        for name in ('neighbors', 'query_batch_size', 'reference_batch_size'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.neighbors > reference_count:
            raise ValueError('Neighbor count exceeds training reference size')
        if self.metric != 'euclidean' or self.weights not in ('uniform', 'distance'):
            raise ValueError('Supported kNN: Euclidean with uniform or inverse-distance weighting')


class KNNProbe:
    def __init__(self, train, config=KNNConfig()):
        if train.split != 'train':
            raise ValueError('kNN references must be training samples')
        config.validate(len(train.targets))
        self.train, self.config = train, config
        self.normalizer = TargetNormalizer.fit(train)

    def predict(self, query, *, allow_test=False):
        validate_pair(self.train, query, allow_test=allow_test)
        cfg = self.config
        output = np.empty((len(query.targets), 2))
        reference_ids = np.asarray(self.train.sample_ids)
        for part in batches(len(query.targets), cfg.query_batch_size):
            x = np.asarray(query.features[part], dtype=np.float64)
            query_ids = np.asarray(query.sample_ids[part])
            best_dist = np.empty((len(x), 0))
            best_idx = np.empty((len(x), 0), dtype=np.int64)
            for ref in batches(len(self.train.targets), cfg.reference_batch_size):
                reference = np.asarray(self.train.features[ref], dtype=np.float64)
                # Direct differences avoid cancellation for identical/large embeddings.
                # One query at a time bounds the temporary array to reference_block × D.
                distances = np.empty((len(x), len(reference)))
                with np.errstate(over='ignore', invalid='ignore'):
                    for row, value in enumerate(x):
                        delta = reference - value
                        distances[row] = np.einsum('ij,ij->i', delta, delta)
                if not np.isfinite(distances).all():
                    raise ValueError('kNN squared distances overflowed')
                distances[query_ids[:, None] == reference_ids[ref][None, :]] = np.inf
                indices = np.broadcast_to(np.arange(ref.start, ref.stop), distances.shape)
                candidate_d = np.concatenate((best_dist, distances), axis=1)
                candidate_i = np.concatenate((best_idx, indices), axis=1)
                # Deterministic ties: original training row order, preserved by extraction.
                selected = np.lexsort((candidate_i, candidate_d), axis=1)[:, :cfg.neighbors]
                best_dist = np.take_along_axis(candidate_d, selected, axis=1)
                best_idx = np.take_along_axis(candidate_i, selected, axis=1)
            if not np.isfinite(best_dist).all() or best_dist.shape[1] != cfg.neighbors:
                raise ValueError('Not enough eligible neighbors after self-exclusion')
            labels = self.normalizer.transform(self.train.targets[best_idx])
            if cfg.weights == 'uniform':
                output[part] = labels.mean(axis=1)
            else:
                exact = best_dist == 0
                weight = 1 / np.sqrt(np.maximum(best_dist, np.finfo(np.float64).tiny))
                # Any exact match excludes all nonzero-distance neighbors from weighting.
                weight = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), weight)
                output[part] = np.sum(labels * weight[:, :, None], axis=1) / weight.sum(axis=1, keepdims=True)
        if not np.isfinite(output).all():
            raise ValueError('Non-finite kNN predictions')
        return output

    def metadata(self):
        return {'method': 'knn_regression', 'configuration': asdict(self.config),
                'reference_split': 'train', 'normalization': self.normalizer.metadata(),
                'self_exclusion': 'matching sample IDs', 'tie_policy': 'training row order'}


def select_knn(train, valid, candidates):
    validate_pair(train, valid, required_split='valid')
    if not candidates:
        raise ValueError('At least one candidate is required')
    best, best_score, history = None, float('inf'), []
    for config in candidates:
        probe = KNNProbe(train, config)
        score = mse_metrics(probe.predict(valid), valid, probe.normalizer)['mean_standardized_mse']
        history.append({'configuration': asdict(config), 'validation_mean_standardized_mse': score})
        if score < best_score:
            best, best_score = probe, score
    return best, {'selection_split': 'valid', 'selection_metric': 'mean_standardized_mse',
                  'selected_configuration': asdict(best.config), 'candidates': history,
                  'tie_policy': 'first candidate'}


def select_linear(train, valid, candidates, *, device='cpu'):
    """Fit candidates on train, choose configuration and epoch on validation only."""
    validate_pair(train, valid, required_split='valid')
    if not candidates:
        raise ValueError('At least one candidate is required')
    best, best_score, history = None, float('inf'), []
    for config in candidates:
        probe = fit_linear(train, valid, config, device=device)
        score = mse_metrics(probe.predict(valid), valid, probe.normalizer)['mean_standardized_mse']
        history.append({'configuration': asdict(config), 'selected_epoch_index': probe.selected_epoch,
                        'validation_mean_standardized_mse': score})
        if score < best_score:
            best, best_score = probe, score
    return best, {'selection_split': 'valid', 'selection_metric': 'mean_standardized_mse',
                  'selected_configuration': asdict(best.config), 'candidates': history,
                  'tie_policy': 'first candidate'}
