"""Synthetic adapter/index tests; no real HDF5 data or Active Matter access."""
import unittest

import numpy as np
import torch

from frozen_eval.data import EvaluationProtocol, NamedWindowDataset, assert_disjoint, canonical_split


class Base:
    noise_std = 0
    subset_indices = None
    index = [('mock.h5', 0, i) for i in range(3)]

    def __getitem__(self, i):
        # Deliberately wrong legacy label order: the adapter must ignore it.
        return {'context': torch.tensor([float(i)]), 'physical_params': torch.tensor([99., 88.])}


class EvaluationDataTests(unittest.TestCase):
    def dataset(self, split='train', digest='a', protocol=None, **kwargs):
        protocol = protocol or EvaluationProtocol(4, 1, 224, 'flatten')
        return NamedWindowDataset(Base(), {'mock.h5': np.array([[-3., 9.]])},
                                  [{'file': 'mock.h5', 'sha256': digest}], protocol, split, **kwargs)

    def test_unresolved_protocol_and_test_are_gated(self):
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            self.dataset()
        with self.assertRaisesRegex(ValueError, 'opt-in'):
            self.dataset('test', smoke_limit=2)
        self.assertEqual(canonical_split('validation'), 'valid')
        with self.assertRaises(ValueError):
            canonical_split('../test')

    def test_named_labels_ids_and_smoke_order(self):
        data = self.dataset(smoke_limit=2)
        self.assertEqual(len(data), 2)
        self.assertEqual(data.cache_metadata()['full_split_count'], 3)
        self.assertFalse(data.cache_metadata()['formal_evaluation'])
        self.assertEqual(data.cache_metadata()['label_order'], ['alpha', 'zeta'])
        torch.testing.assert_close(data[1]['targets'], torch.tensor([-3., 9.]))
        self.assertNotEqual(data[0]['sample_id'], data[1]['sample_id'])
        self.assertEqual(data.cache_metadata()['samples'][1]['context_start'], 1)
        self.assertEqual(data.cache_metadata()['samples'][1]['target_stop'], 9)

    def test_count_mismatch_not_silently_subsampled(self):
        protocol = EvaluationProtocol(4, 1, 224, 'flatten', status='approved',
                                      reference='synthetic-test-protocol',
                                      expected_counts={'train': 2, 'valid': 2, 'test': 2})
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            self.dataset(protocol=protocol)
        protocol.expected_counts['train'] = 3
        self.assertEqual(len(self.dataset(protocol=protocol)), 3)

    def test_overlap_detection_only_supplied_splits(self):
        train = self.dataset(smoke_limit=2)
        valid = self.dataset('valid', smoke_limit=2)
        with self.assertRaisesRegex(ValueError, 'crosses split'):
            assert_disjoint(train, valid)
        assert_disjoint(train, self.dataset('valid', digest='different', smoke_limit=2))
        with self.assertRaisesRegex(ValueError, 'Repeated split'):
            assert_disjoint(train, train)

    def test_noise_subsets_and_bad_limits_rejected(self):
        for limit in (0, -1, 129, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.dataset(smoke_limit=limit)
        base = Base()
        base.noise_std = 1
        with self.assertRaisesRegex(ValueError, 'noise'):
            NamedWindowDataset(base, {}, [], EvaluationProtocol(4, 1, 224, 'raw'), 'train', smoke_limit=1)


if __name__ == '__main__':
    unittest.main()
