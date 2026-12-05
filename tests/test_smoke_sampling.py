"""Trajectory-ordered synthetic fixtures; never accesses project data or test split."""
import copy
from dataclasses import asdict
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frozen_eval import evaluate, diagnose, inspect_cache
from frozen_eval.data import EvaluationProtocol, NamedWindowDataset, build_dataset
from frozen_eval.encoder import canonical_json, load_encoder
from frozen_eval.sampling import sampling_summary
import test_evaluation_harness as fixtures


class OrderedBase:
    noise_std = 0
    subset_indices = None

    def __init__(self, windows=40):
        self.index = [(f'f{file}.h5', obj, start) for file in range(2) for obj in range(2) for start in range(windows)]
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return {'context': torch.full((2, 2, 2), float(index) / 100)}


def make_dataset(split='train', *, limit=32, strategy='distributed', seed=42, windows=40,
                 labels=None, allow_test=False, protocol=None):
    base = OrderedBase(windows)
    labels = labels or {'f0.h5': np.array([[0., 0.], [0., 1.]]), 'f1.h5': np.array([[1., 0.], [1., 1.]])}
    inventory = [{'file': f'f{i}.h5', 'sha256': f'synthetic-{split}-{i}',
                  'trajectory_count': 2, 'time_steps': windows + 7} for i in range(2)]
    protocol = protocol or EvaluationProtocol(4, 1, 224, 'flatten')
    return NamedWindowDataset(base, labels, inventory, protocol, split, smoke_limit=limit,
                              smoke_sampling=strategy, sampling_seed=seed, allow_test=allow_test)


class SamplingTests(unittest.TestCase):
    def test_distributed_is_reproducible_unique_and_does_not_decode_windows(self):
        first, repeat = make_dataset(), make_dataset()
        self.assertEqual(first.cache_metadata(), repeat.cache_metadata())
        self.assertEqual(first.base.reads, [])
        indices = first.selected_indices
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(len(indices), 32)
        self.assertTrue(all(0 <= i < 160 for i in indices))
        self.assertNotEqual(indices, make_dataset(seed=43).selected_indices)
        item = first[0]
        self.assertEqual(first.base.reads, [indices[0]])
        self.assertAlmostEqual(item['context'].flatten()[0].item(), indices[0] / 100, places=6)
        self.assertEqual(item['sample_id'], first.cache_metadata()['sample_ids'][0])

    def test_distributed_covers_trajectories_and_both_targets(self):
        data = make_dataset()
        sampling = data.cache_metadata()['smoke_sampling']
        diversity = sampling['target_diversity']
        self.assertEqual(diversity['trajectory_count'], 4)
        self.assertEqual(diversity['unique_value_counts'], {'alpha': 2, 'zeta': 2})
        self.assertTrue(diversity['both_targets_vary'])
        self.assertEqual(diversity['warnings'], [])
        for position, sample in enumerate(data.samples):
            np.testing.assert_array_equal(data[position]['targets'], data.labels[sample['file']][sample['trajectory_index']])
        self.assertEqual(sampling['seed'], 42)

    def test_two_sample_diversity_safeguard(self):
        # No single partner differs on both targets for one corner; a cross-pair does.
        labels = {'f0.h5': np.array([[0., 0.], [0., 1.]]), 'f1.h5': np.array([[1., 0.], [0., 0.]])}
        for seed in range(10):
            data = make_dataset(limit=2, seed=seed, labels=labels)
            self.assertTrue(data.cache_metadata()['smoke_sampling']['target_diversity']['both_targets_vary'])

    def test_leading_preserved_and_constant_targets_reported(self):
        data = make_dataset(strategy='leading')
        self.assertEqual(data.selected_indices, list(range(32)))
        summary = data.cache_metadata()['smoke_sampling']
        self.assertIsNone(summary['seed'])
        self.assertEqual(summary['target_diversity']['population_std'], {'alpha': 0., 'zeta': 0.})
        self.assertEqual(len(summary['target_diversity']['warnings']), 2)
        self.assertEqual(data[31]['context'].flatten()[0].item(), np.float32(.31))

    def test_limits_and_insufficient_diversity(self):
        for windows in (1, 2, 40):
            for limit in (1, 2, 3, 5, 32, 128):
                with self.subTest(windows=windows, limit=limit):
                    data = make_dataset(windows=windows, limit=limit)
                    self.assertEqual(len(data), min(4 * windows, limit))
                    self.assertEqual(len(set(data.selected_indices)), len(data))
        labels = {'f0.h5': np.array([[0., 1.], [1., 1.]]), 'f1.h5': np.array([[2., 1.], [3., 1.]])}
        diversity = make_dataset(labels=labels).cache_metadata()['smoke_sampling']['target_diversity']
        self.assertGreater(diversity['population_std']['alpha'], 0)
        self.assertEqual(diversity['population_std']['zeta'], 0)
        self.assertTrue(any('zeta' in message for message in diversity['warnings']))

    def test_formal_behavior_and_test_guard(self):
        protocol = EvaluationProtocol(4, 1, 224, 'flatten', status='approved', reference='synthetic only',
                                      expected_counts={'train': 160, 'valid': 160, 'test': 160})
        formal = make_dataset(limit=None, strategy='leading', protocol=protocol)
        self.assertEqual(formal.selected_indices, list(range(160)))
        self.assertNotIn('smoke_sampling', formal.cache_metadata())
        self.assertEqual(make_dataset(limit=None, strategy='leading', seed=-1, protocol=protocol).selected_indices,
                         formal.selected_indices)
        with self.assertRaisesRegex(ValueError, 'restricted'):
            make_dataset(limit=None, strategy='distributed', protocol=protocol)
        with self.assertRaisesRegex(ValueError, 'test split'):
            make_dataset(split='test', allow_test=True)
        # The factory must reject smoke test access before HDF5 imports/reads.
        with self.assertRaisesRegex(ValueError, 'test split'):
            build_dataset('/must/not/be/read', {}, EvaluationProtocol(4, 1, 224, 'flatten'), 'test',
                          smoke_limit=32, allow_test=True, smoke_sampling='distributed')

    def test_cache_sampling_identity_and_seed_checks(self):
        leading, distributed = make_dataset(strategy='leading'), make_dataset()
        self.assertNotEqual(canonical_json(leading.cache_metadata()), canonical_json(distributed.cache_metadata()))
        meta = distributed.cache_metadata()
        self.assertEqual(sampling_summary(meta, seed=99)['seed'], 42)
        with self.assertRaisesRegex(ValueError, 'sampling differs'):
            sampling_summary(meta, requested_strategy='leading')
        with self.assertRaisesRegex(ValueError, 'seed differs'):
            sampling_summary(meta, requested_strategy='distributed', seed=43)
        invalid = copy.deepcopy(meta)
        invalid['smoke_sampling']['selected_indices'][1] = invalid['smoke_sampling']['selected_indices'][0]
        with self.assertRaisesRegex(ValueError, 'index/count'):
            sampling_summary(invalid)

    def test_legacy_leading_proof_is_explicit_and_does_not_mutate_metadata(self):
        old = make_dataset(strategy='leading').cache_metadata()
        del old['smoke_sampling']
        before = copy.deepcopy(old)
        result = sampling_summary(old)
        self.assertTrue(result['legacy_verified'])
        self.assertEqual(result['selected_indices'], list(range(32)))
        self.assertTrue(result['warnings'])
        self.assertEqual(old, before)
        with self.assertRaisesRegex(ValueError, 'sampling differs'):
            sampling_summary(old, requested_strategy='distributed')
        del old['inventory'][0]['time_steps']
        with self.assertRaisesRegex(ValueError, 'cannot be established'):
            sampling_summary(old)


class DistributedIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'weights').mkdir()
        for epoch, value in ((1, 2.), (29, 3.)):
            torch.save({'scale': torch.tensor(value)}, self.root / f'weights/ConvEncoder_{epoch}.pth')
        self.cfg = {'model': {'objective': 'jepa', 'dims': [2], 'num_res_blocks': [1]},
                    'dataset': {'name': 'active_matter', 'num_frames': 4, 'num_chans': 2},
                    'ft': {'num_epochs': 3, 'batch_size': 8, 'lr': .01, 'lr_scheduler': 'none', 'lr_scheduler_warmup_epochs': 0}}
        self.protocol = self.root / 'protocol.json'
        self.protocol.write_text(json.dumps(asdict(EvaluationProtocol(4, 1, 224, 'flatten'))))
        self.config = self.root / 'config.yaml'
        self.config.write_text('synthetic; config loader mocked')
        self.addCleanup(patch.stopall)
        patch.object(evaluate, 'load_config', return_value=self.cfg).start()
        patch.object(evaluate, 'load_encoder', side_effect=lambda path, cfg, device:
                     load_encoder(path, cfg, device, encoder_factory=fixtures.TinyEncoder)).start()
        patch.object(evaluate, 'build_dataset', side_effect=lambda root, cfg, protocol, split, **kw:
                     make_dataset(split, limit=kw['smoke_limit'], strategy=kw['smoke_sampling'], seed=kw['sampling_seed'])).start()

    def extract(self, name='final', epoch=29, strategy='distributed', seed=42, mode='extract'):
        args = evaluate.parser().parse_args([
            '--mode', mode, '--checkpoint', str(self.root / f'weights/ConvEncoder_{epoch}.pth'),
            '--config', str(self.config), '--dataset-root', str(self.root / 'active_matter'),
            '--protocol', str(self.protocol), '--cache-root', str(self.root / 'cache'),
            '--output-dir', str(self.root / name), '--smoke-limit', '32', '--smoke-sampling', strategy,
            '--seed', str(seed), '--knn-neighbors', '1', '5'])
        return evaluate.run(args)

    def test_distributed_extraction_probes_cache_only_and_inspection(self):
        result = self.extract(mode='both')
        self.assertEqual(result['split_counts'], {'train': 32, 'valid': 32})
        self.assertTrue(all(summary['target_diversity']['both_targets_vary'] for summary in result['smoke_sampling'].values()))
        self.assertTrue(all(x > 0 for x in result['selection']['normalization']['population_std']))
        index = self.root / 'final/cache_index.json'
        inspection = inspect_cache.inspect(index, smoke_limit=32, smoke_sampling='distributed', seed=42)
        self.assertEqual(inspection['train']['sampling']['target_diversity']['trajectory_count'], 4)
        self.assertEqual(inspection['train']['embedding_dtype'], 'float32')
        entry = json.loads(index.read_text())['splits']['train']
        x = np.load(Path(entry['path']) / 'features.npy').astype(np.float64)
        self.assertAlmostEqual(inspection['train']['overall_embedding_std'], x.std())
        self.assertAlmostEqual(inspection['train']['mean_per_feature_std'], x.std(axis=0).mean())
        args = evaluate.parser().parse_args(['--mode', 'knn', '--cache-index', str(index),
                                            '--output-dir', str(self.root / 'reuse'), '--smoke-limit', '32',
                                            '--seed', '99', '--knn-neighbors', '1', '5'])
        with patch.object(evaluate, 'load_encoder', side_effect=AssertionError('no encoder access')):
            reused = evaluate.run(args)
        self.assertEqual(reused['smoke_sampling']['train']['seed'], 42)
        self.assertEqual(reused['seed'], 99)
        args.output_dir, args.smoke_sampling = self.root / 'wrong', 'leading'
        with self.assertRaisesRegex(ValueError, 'sampling differs'):
            evaluate.run(args)

    def test_distributed_checkpoint_consistency_and_mixed_strategy_rejection(self):
        self.extract('early', 1)
        self.extract('final', 29)
        paths = [self.root / name / 'cache_index.json' for name in ('early', 'final')]
        indexes = [json.loads(path.read_text()) for path in paths]
        self.assertEqual(indexes[0]['splits']['valid']['expected_identity']['dataset'],
                         indexes[1]['splits']['valid']['expected_identity']['dataset'])
        self.assertNotEqual(indexes[0]['splits']['valid']['path'], indexes[1]['splits']['valid']['path'])
        args = diagnose.parser().parse_args(['--cache-index', *map(str, paths), '--output-dir', str(self.root / 'trajectory'),
                                            '--smoke-limit', '32', '--smoke-sampling', 'distributed',
                                            '--no-plots', '--max-spectral-matrix-dim', '32', '--statistics-batch-size', '4'])
        result = diagnose.run(args)
        self.assertEqual([x['epoch_index'] for x in result['checkpoints']], [1, 29])
        self.assertEqual(result['checkpoints'][0]['smoke_sampling']['valid']['selected_indices'],
                         result['checkpoints'][1]['smoke_sampling']['valid']['selected_indices'])
        self.extract('leading', 1, strategy='leading')
        args.cache_index = [self.root / 'leading/cache_index.json', paths[1]]
        args.output_dir, args.smoke_sampling = self.root / 'mixed', None
        with self.assertRaisesRegex(ValueError, 'Trajectory samples'):
            diagnose.run(args)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional plotting dependency unavailable')
    def test_distributed_caches_integrate_probes_diagnostics_and_physical_plots(self):
        self.extract()
        args = diagnose.parser().parse_args([
            '--cache-index', str(self.root / 'final/cache_index.json'), '--output-dir', str(self.root / 'figures'),
            '--smoke-limit', '32', '--smoke-sampling', 'distributed', '--seed', '42',
            '--statistics-batch-size', '4', '--plot-samples', '4', '--pca-fit-samples', '4',
            '--parameter-plots', '--probe-mode', 'both', '--probe-epochs', '3', '--probe-warmup-epochs', '0'])
        with patch.object(evaluate, 'load_encoder', side_effect=AssertionError('cache-only')):
            result = diagnose.run(args)
        checkpoint = result['checkpoints'][0]
        self.assertEqual(checkpoint['parameters']['pca']['fit_split'], 'train')
        self.assertIn('linear', checkpoint['probe_scores'])
        self.assertIn('knn', checkpoint['probe_scores'])
        self.assertTrue(checkpoint['smoke_sampling']['valid']['target_diversity']['both_targets_vary'])
        self.assertEqual(len(checkpoint['levels']['sample']['figure_files']), 8)

    def test_mislabeled_test_cache_is_rejected_before_file_access(self):
        self.extract()
        path = self.root / 'final/cache_index.json'
        index = json.loads(path.read_text())
        index['splits']['train']['expected_identity']['dataset']['split'] = 'test'
        bad = self.root / 'bad_index.json'
        bad.write_text(json.dumps(index))
        args = evaluate.parser().parse_args(['--mode', 'extract', '--cache-index', str(bad),
                                            '--smoke-limit', '32', '--output-dir', str(self.root / 'bad')])
        with patch.object(evaluate, 'open_cache', side_effect=AssertionError('must not open test cache')):
            with self.assertRaisesRegex(ValueError, 'files were not opened'):
                evaluate.run(args)

    def test_existing_leading_caches_remain_usable_without_rewriting(self):
        self.extract('leading', strategy='leading')
        index_path = self.root / 'leading/cache_index.json'
        index = json.loads(index_path.read_text())
        for entry in index['splits'].values():
            manifest_path = Path(entry['path']) / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            del manifest['dataset']['smoke_sampling']
            del entry['expected_identity']['dataset']['smoke_sampling']
            manifest_path.write_text(json.dumps(manifest))
        index_path.write_text(json.dumps(index))
        before = index_path.read_bytes()
        args = evaluate.parser().parse_args(['--mode', 'extract', '--cache-index', str(index_path),
                                            '--output-dir', str(self.root / 'legacy-use'), '--smoke-limit', '32'])
        result = evaluate.run(args)
        self.assertTrue(result['smoke_sampling']['train']['legacy_verified'])
        self.assertEqual(index_path.read_bytes(), before)
        self.assertTrue(any('Legacy leading' in warning for warning in result['warnings']))
