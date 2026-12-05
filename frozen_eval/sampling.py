"""Nonformal smoke sampling and explicit compatibility for historical caches."""
from collections import OrderedDict
import copy
from itertools import islice

import numpy as np

from .encoder import canonical_json


def validate_sampling(strategy, smoke_limit, seed=42):
    if strategy not in (None, 'leading', 'distributed'):
        raise ValueError('Smoke sampling must be leading or distributed')
    if smoke_limit is None:
        if strategy == 'distributed':
            raise ValueError('Distributed sampling is restricted to nonformal smoke tests')
        return  # No sampling RNG is used; preserve formal evaluation seed behavior.
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError('Sampling seed must be a nonnegative integer')


def select_indices(index, labels, limit, strategy='leading', seed=42):
    """Select using existing index/label metadata only, never decode a window.

    Distributed v1: seeded trajectory round-robin, two diversity anchors where
    possible, unique seeded windows within each trajectory, canonical final order.
    Label anchors are strictly a functional-smoke safeguard, not formal sampling.
    """
    validate_sampling(strategy, limit, seed)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 128:
        raise ValueError('Smoke limit must be an integer from 1 to 128')
    strategy = strategy or 'leading'
    count = min(limit, len(index))
    if strategy == 'leading':
        return list(range(count))
    groups = OrderedDict()
    for position, (filename, obj, _) in enumerate(index):
        groups.setdefault((filename, obj), []).append(position)
    keys = list(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys)).tolist()
    targets = np.asarray([labels[name][obj] for name, obj in keys], dtype=np.float32).astype(np.float64)
    if targets.shape != (len(keys), 2) or not np.isfinite(targets).all():
        raise ValueError('Sampling needs finite named alpha/zeta labels per trajectory')
    if count >= 2:
        anchor = order[0]
        both = [i for i in order if np.all(targets[i] != targets[anchor])]
        if both:
            anchors = [anchor, both[0]]
        else:
            alpha = [i for i in order if targets[i, 0] != targets[anchor, 0]]
            zeta = [i for i in order if targets[i, 1] != targets[anchor, 1]]
            anchors = [alpha[0], zeta[0]] if alpha and zeta else [anchor] + (alpha or zeta)[:1]
        order = anchors + [i for i in order if i not in anchors]
    pools, chosen = {}, []
    while len(chosen) < count:
        for group in order:
            if group not in pools:
                positions = groups[keys[group]]
                pools[group] = rng.choice(positions, min(count, len(positions)), replace=False).tolist()
            if pools[group]:
                chosen.append(int(pools[group].pop()))
                if len(chosen) == count:
                    break
    return sorted(chosen)


def target_diversity(targets, samples):
    values = np.asarray(targets, dtype=np.float32).astype(np.float64)
    if values.shape != (len(samples), 2) or not len(values) or not np.isfinite(values).all():
        raise ValueError('Target diversity requires finite aligned alpha/zeta targets')
    names = ('alpha', 'zeta')
    unique = {name: np.unique(values[:, i]).tolist() for i, name in enumerate(names)}
    std = values.std(axis=0, ddof=0)
    warnings = [f'Smoke {name} is constant; this subset cannot exercise its z-score regression.'
                for i, name in enumerate(names) if len(unique[name]) < 2]
    return {'label_order': list(names), 'unique_pairs': np.unique(values, axis=0).tolist(),
            'unique_values': unique, 'unique_value_counts': {name: len(unique[name]) for name in names},
            'means': dict(zip(names, values.mean(axis=0).tolist())),
            'population_std': dict(zip(names, std.tolist())), 'ddof': 0,
            'trajectory_count': len({sample['trajectory_identity'] for sample in samples}),
            'both_targets_vary': bool(np.all(std > 0)), 'warnings': warnings}


def _legacy_leading(data):
    """Prove leading membership from the old inventory/window specification.

    Do not rewrite or relabel historical cache manifests. Insufficient inventory
    is an explicit failure; an unknown old cache is never guessed to be leading.
    """
    try:
        frames, stride = data['protocol']['context_frames'], data['protocol']['stride']
        inventory = sorted(data['inventory'], key=lambda item: item['file'])
        total = sum(item['trajectory_count'] * max(0, (item['time_steps'] - 2 * frames) // stride + 1)
                    for item in inventory)
        if total != data['full_split_count']:
            raise ValueError('Historical inventory/window count disagrees')
        def windows():
            for item in inventory:
                for obj in range(item['trajectory_count']):
                    for start in range(0, item['time_steps'] - 2 * frames + 1, stride):
                        yield item, obj, start
        expected = list(islice(windows(), len(data['samples'])))
        if len(expected) != len(data['samples']):
            raise ValueError('Historical window inventory is incomplete')
        for sample, (item, obj, start) in zip(data['samples'], expected):
            expected_id = canonical_json([data['split'], item['file'], obj, start, frames])
            if (sample['sample_id'] != expected_id or sample['file'] != item['file'] or
                    sample['trajectory_index'] != obj or sample['context_start'] != start or
                    sample['context_stop'] != start + frames or sample['target_stop'] != start + 2 * frames or
                    sample['trajectory_identity'] != f"{item['sha256']}:{obj}"):
                raise ValueError('Historical samples are not the leading windows')
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError('Legacy smoke cache cannot be established as leading; re-extract to a fresh cache') from exc
    return {'version': 0, 'strategy': 'leading', 'seed': None, 'requested_count': data['smoke_limit'],
            'actual_count': len(data['samples']), 'selected_indices': list(range(len(data['samples']))),
            'legacy_verified': True,
            'warnings': ['Legacy leading cache verified from inventory; original manifest remains unchanged.']}


def sampling_summary(data, *, targets=None, requested_strategy=None, seed=42):
    """Validate original sampling provenance; never mutate the on-disk identity."""
    validate_sampling(requested_strategy, data['smoke_limit'], seed)
    if data['smoke_limit'] is None:
        return None
    if data['split'] == 'test':
        raise ValueError('Smoke sampling must not access the test split')
    if (len(set(data['sample_ids'])) != len(data['sample_ids']) or
            data['sample_ids'] != [sample['sample_id'] for sample in data['samples']]):
        raise ValueError('Trajectory samples: sample identity/order disagrees with metadata')
    recorded = data.get('smoke_sampling')
    summary = copy.deepcopy(recorded) if recorded is not None else _legacy_leading(data)
    if summary.get('version') not in (0, 1) or summary.get('strategy') not in ('leading', 'distributed'):
        raise ValueError('Unsupported smoke sampling provenance')
    if summary['strategy'] == 'distributed' and summary['version'] != 1:
        raise ValueError('Unsupported distributed sampling version')
    indices = summary['selected_indices']
    count = len(data['samples'])
    if (summary['requested_count'] != data['smoke_limit'] or summary['actual_count'] != count or
            len(indices) != count or any(not isinstance(i, int) or isinstance(i, bool) for i in indices) or
            indices != sorted(set(indices)) or any(i < 0 or i >= data['full_split_count'] for i in indices)):
        raise ValueError('Invalid smoke sample index/count provenance')
    if summary['strategy'] == 'leading':
        if summary['seed'] is not None or indices != list(range(count)):
            raise ValueError('Leading smoke provenance disagrees with original indices')
    elif not isinstance(summary['seed'], int) or isinstance(summary['seed'], bool) or summary['seed'] < 0:
        raise ValueError('Invalid distributed sampling seed')
    if requested_strategy is not None and summary['strategy'] != requested_strategy:
        raise ValueError('Requested smoke sampling differs from original cache')
    if requested_strategy == 'distributed' and summary['seed'] != seed:
        raise ValueError('Requested sampling seed differs from original cache')
    if targets is not None:
        diversity = target_diversity(targets, data['samples'])
        if recorded is not None and canonical_json(recorded['target_diversity']) != canonical_json(diversity):
            raise ValueError('Cached target diversity disagrees with target values')
        summary['target_diversity'] = diversity
    return summary


def sampling_policy(data):
    summary = sampling_summary(data)
    return {key: summary[key] for key in ('version', 'strategy', 'seed', 'requested_count')} if summary else None
