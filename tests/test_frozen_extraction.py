"""Synthetic correctness tests only; no project data, weights, or GPU execution."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from frozen_eval.cache import SCHEMA_VERSION, extract_embeddings, open_cache
from frozen_eval.encoder import load_encoder


class MockEncoder(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, x):
        return x * self.scale


class MockDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, index):
        return {'context': torch.full((2, 2, 2), float(index)),
                'targets': torch.tensor([float(index), -float(index)]), 'sample_id': str(index)}

    def cache_metadata(self):
        return {'sample_ids': [str(i) for i in range(5)], 'label_order': ['alpha', 'zeta'],
                'split': 'train', 'protocol': 'synthetic_fixture_only'}


class FrozenExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.cfg = {'model': {'dims': [2], 'num_res_blocks': [1], 'objective': 'jepa'},
                    'dataset': {'num_frames': 4, 'num_chans': 2}}
        self.ckpt = self.root / 'synthetic.pth'
        torch.save(MockEncoder().state_dict(), self.ckpt)

    def encoder(self):
        return load_encoder(self.ckpt, self.cfg, encoder_factory=MockEncoder)

    def extract(self, name='cache', aggregation='flatten', batch_size=2, encoder=None, dataset=None):
        model, provenance = self.encoder()
        return extract_embeddings(encoder or model, dataset or MockDataset(), self.root / name,
                                  provenance, aggregation=aggregation, batch_size=batch_size,
                                  repository_root=self.repo)

    def test_loading_freezes_and_checks_prefixes(self):
        encoder, provenance = self.encoder()
        self.assertFalse(encoder.training)
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        self.assertEqual(len(provenance['checkpoint_sha256']), 64)
        torch.save({'module.scale': torch.tensor(3.)}, self.ckpt)
        self.assertEqual(self.encoder()[0].scale.item(), 3.)
        torch.save({'module.scale': torch.tensor(3.), 'other': torch.tensor(1.)}, self.ckpt)
        with self.assertRaisesRegex(ValueError, 'Mixed'):
            self.encoder()

    def test_incompatible_checkpoints(self):
        for state in ({'wrong': torch.tensor(1.)}, {'scale': torch.ones(2)},
                      {'scale': torch.tensor(float('nan'))}, {'state_dict': {}}, {}):
            torch.save(state, self.ckpt)
            with self.subTest(state=state), self.assertRaises((ValueError, RuntimeError)):
                self.encoder()

    def test_dimensions_order_alignment_and_partial_batch(self):
        manifest = self.extract()
        expected = {k: manifest[k] for k in ('schema_version', 'provenance', 'dataset', 'aggregation')}
        features, targets, _ = open_cache(self.root / 'cache', expected, repository_root=self.repo)
        self.assertEqual(features.shape, (5, 8))
        self.assertEqual(manifest['raw_latent_shape'], [2, 2, 2])
        np.testing.assert_array_equal(features[:, 0], np.arange(5) * 2)
        np.testing.assert_array_equal(targets[:, 1], -np.arange(5))
        self.assertEqual(manifest['sample_count'], 5)

    def test_raw_and_deterministic_batching(self):
        self.extract('one', aggregation='raw', batch_size=1)
        self.extract('two', aggregation='raw', batch_size=3)
        one, two = [np.load(self.root / name / 'features.npy') for name in ('one', 'two')]
        self.assertEqual(one.shape, (5, 2, 2, 2))
        np.testing.assert_array_equal(one, two)

    def test_stale_corrupt_and_in_repository_caches_rejected(self):
        manifest = self.extract()
        expected = {k: manifest[k] for k in ('schema_version', 'provenance', 'dataset', 'aggregation')}
        stale = copy.deepcopy(expected)
        stale['dataset']['split'] = 'valid'
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            open_cache(self.root / 'cache', stale, repository_root=self.repo)
        with (self.root / 'cache/features.npy').open('ab') as handle:
            handle.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            open_cache(self.root / 'cache', expected, repository_root=self.repo)
        encoder, provenance = self.encoder()
        with self.assertRaisesRegex(ValueError, 'outside'):
            extract_embeddings(encoder, MockDataset(), self.repo / 'cache', provenance,
                               aggregation='raw', repository_root=self.repo)

    def test_no_overwrite_or_implicit_aggregation(self):
        self.extract()
        with self.assertRaises(FileExistsError):
            self.extract()
        with self.assertRaises(ValueError):
            self.extract('bad', aggregation='mean_pool')

    def test_order_and_nonfinite_fail_without_completion_manifest(self):
        class BadOrder(MockDataset):
            def __getitem__(self, index):
                value = super().__getitem__(index)
                value['sample_id'] = 'wrong'
                return value
        class BadValue(MockDataset):
            def __getitem__(self, index):
                value = super().__getitem__(index)
                value['targets'][0] = float('nan')
                return value
        for number, dataset in enumerate((BadOrder(), BadValue())):
            with self.assertRaises(ValueError):
                self.extract(str(number), dataset=dataset)
            self.assertFalse((self.root / str(number) / 'manifest.json').exists())

    def test_named_adapter_to_cache_integration(self):
        from frozen_eval.data import EvaluationProtocol, NamedWindowDataset
        class Base:
            noise_std = 0
            subset_indices = None
            index = [('fixture.h5', 0, i) for i in range(5)]
            def __getitem__(self, i):
                return {'context': torch.full((2, 2, 2), float(i))}
        protocol = EvaluationProtocol(4, 1, 224, 'flatten')
        data = NamedWindowDataset(Base(), {'fixture.h5': np.array([[-3., 9.]])},
                                  [{'file': 'fixture.h5', 'sha256': 'synthetic'}],
                                  protocol, 'train', smoke_limit=5)
        manifest = self.extract(dataset=data)
        expected = {k: manifest[k] for k in ('schema_version', 'provenance', 'dataset', 'aggregation')}
        features, targets, _ = open_cache(self.root / 'cache', expected, repository_root=self.repo)
        self.assertEqual(features.shape, (5, 8))
        np.testing.assert_array_equal(targets, np.tile([-3., 9.], (5, 1)))
        self.assertFalse(manifest['dataset']['formal_evaluation'])

    def test_weight_mutation_is_detected(self):
        class MutatingEncoder(MockEncoder):
            def forward(self, x):
                self.scale.add_(1)
                return super().forward(x)
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.extract(encoder=MutatingEncoder())
        self.assertFalse((self.root / 'cache/manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
