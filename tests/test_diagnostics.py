"""Artificial representations verify mathematics; none are project findings."""
from dataclasses import replace
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from frozen_eval.diagnostics import (DiagnosticsConfig, RepresentationView, diagnose,
                                     spectral_summary, view_from_cache)


class DiagnosticsTests(unittest.TestCase):
    def analyze(self, values, **kwargs):
        return diagnose(RepresentationView(np.asarray(values, dtype=float), 'sample'),
                        replace(DiagnosticsConfig(), **kwargs))

    def test_complete_zero_collapse(self):
        result = self.analyze(np.zeros((7, 4)))
        self.assertEqual(result['basic']['covariance_trace'], 0)
        self.assertEqual(result['basic']['near_constant_dimension_fraction'], 1)
        for key in ('numerical_rank', 'effective_rank', 'participation_ratio', 'largest_eigenvalue_share'):
            self.assertEqual(result['spectral'][key], 0)
        self.assertEqual(result['spectral']['components_for_variance_percent'], {'90': 0, '95': 0, '99': 0})
        self.assertIsNone(result['pairwise']['cosine_similarity']['mean'])
        self.assertEqual(result['pairwise']['euclidean_distance']['mean'], 0)
        self.assertIsNone(result['off_diagonal']['mean_absolute_correlation'])
        json.dumps(result, allow_nan=False)

    def test_identical_nonzero_vectors(self):
        result = self.analyze(np.tile([1., 2., 3.], (5, 1)))
        self.assertEqual(result['spectral']['effective_rank'], 0)
        self.assertAlmostEqual(result['pairwise']['cosine_similarity']['mean'], 1)
        self.assertEqual(result['pairwise']['euclidean_distance']['mean'], 0)
        self.assertAlmostEqual(result['basic']['embedding_norm']['mean'], np.sqrt(14))

    def test_identical_decimal_vectors_do_not_create_spurious_variance(self):
        x = np.tile([.1, .2, .7], (35, 1))
        exact = self.analyze(x, batch_size=4)
        gram = self.analyze(x, max_spectral_matrix_dim=2, max_spectral_observations=2, batch_size=4)
        self.assertEqual(exact['basic']['covariance_trace'], 0)
        self.assertEqual(gram['spectral']['effective_rank'], 0)

    def test_rank_one_and_redundancy(self):
        x = np.arange(-3., 4.)[:, None] * np.array([[1., 2., 3., 4.]])
        result = self.analyze(x)
        self.assertEqual(result['spectral']['numerical_rank'], 1)
        self.assertAlmostEqual(result['spectral']['effective_rank'], 1)
        self.assertAlmostEqual(result['spectral']['participation_ratio'], 1)
        self.assertAlmostEqual(result['off_diagonal']['mean_absolute_correlation'], 1)
        self.assertIsNone(result['spectral']['full_covariance_condition'])
        self.assertAlmostEqual(result['spectral']['positive_subspace_condition'], 1)

    def test_exact_isotropic_covariance_and_anisotropy(self):
        x = np.vstack([np.eye(4), -np.eye(4)])
        healthy = self.analyze(x)
        self.assertEqual(healthy['spectral']['numerical_rank'], 4)
        self.assertAlmostEqual(healthy['spectral']['effective_rank'], 4)
        self.assertAlmostEqual(healthy['spectral']['participation_ratio'], 4)
        self.assertAlmostEqual(healthy['spectral']['effective_rank_relative_to_attainable'], 1)
        self.assertEqual(healthy['off_diagonal']['mean_absolute_covariance'], 0)
        self.assertAlmostEqual(healthy['spectral']['full_covariance_condition'], 1)
        anisotropic = self.analyze(x * [1, 2, 3, 10])
        self.assertEqual(anisotropic['spectral']['numerical_rank'], 4)
        self.assertLess(anisotropic['spectral']['effective_rank'], 4)
        self.assertAlmostEqual(anisotropic['spectral']['full_covariance_condition'], 100)

    def test_low_dimensional_subspace_and_empirical_rank_bound(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(12, 2)) @ rng.normal(size=(2, 20))
        result = self.analyze(x)
        self.assertEqual(result['spectral']['numerical_rank'], 2)
        self.assertEqual(result['spectral']['attainable_rank'], 11)
        self.assertLessEqual(result['spectral']['effective_rank_relative_to_attainable'], 1 + 1e-12)
        self.assertEqual(result['spectral']['method'], 'feature_blocked_centered_observation_gram')
        self.assertEqual(len(result['spectral']['eigenvalues']), 20)

    def test_full_stats_agree_with_numpy(self):
        x = np.random.default_rng(3).normal(size=(21, 5)) + 1000
        result = self.analyze(x, batch_size=4)
        covariance = np.cov(x, rowvar=False)
        np.testing.assert_allclose(result['basic']['per_dimension_mean'], x.mean(axis=0))
        np.testing.assert_allclose(result['basic']['per_dimension_variance'], x.var(axis=0, ddof=1))
        np.testing.assert_allclose(result['spectral']['eigenvalues'], np.linalg.eigvalsh(covariance)[::-1])
        self.assertAlmostEqual(result['basic']['covariance_trace'], np.trace(covariance))
        mask = ~np.eye(5, dtype=bool)
        self.assertAlmostEqual(result['off_diagonal']['mean_absolute_covariance'], np.abs(covariance[mask]).mean())
        self.assertAlmostEqual(result['off_diagonal']['mean_absolute_correlation'], np.abs(np.corrcoef(x, rowvar=False)[mask]).mean())
        norms = np.linalg.norm(x, axis=1)
        self.assertAlmostEqual(result['basic']['embedding_norm']['std'], norms.std())

    def test_gram_matches_full_spectrum_and_does_not_make_wide_covariance(self):
        x = np.random.default_rng(6).normal(size=(9, 80))
        original = np.linalg.eigvalsh
        shapes = []
        def record(matrix):
            shapes.append(matrix.shape)
            return original(matrix)
        with patch('frozen_eval.diagnostics.np.linalg.eigvalsh', side_effect=record):
            result = self.analyze(x, feature_block_size=7, batch_size=3)
        self.assertEqual(shapes, [(9, 9)])
        expected = np.linalg.eigvalsh(np.cov(x, rowvar=False))[::-1]
        np.testing.assert_allclose(result['spectral']['eigenvalues'], expected, atol=1e-13)
        self.assertEqual(result['spectral']['attainable_rank'], 8)

    def test_subsampling_is_explicit_and_reproducible(self):
        x = np.random.default_rng(7).normal(size=(40, 30))
        kwargs = {'max_spectral_matrix_dim': 10, 'max_spectral_observations': 8,
                  'pairwise_pairs': 12, 'covariance_pairs': 20, 'seed': 3}
        first, second = self.analyze(x, **kwargs), self.analyze(x, **kwargs)
        self.assertEqual(first, second)
        self.assertTrue(first['spectral']['subsampled'])
        self.assertEqual(first['spectral']['observation_count'], 8)
        self.assertEqual(first['spectral']['attainable_rank'], 7)
        self.assertEqual(first['spectral']['full_data_attainable_rank'], 30)
        self.assertEqual(first['pairwise']['pair_count'], 12)
        self.assertEqual(first['off_diagonal']['ordered_pair_count'], 20)
        self.assertTrue(any('subset' in warning for warning in first['warnings']))

    def test_sampled_covariance_pairs_use_full_observations(self):
        x = np.random.default_rng(15).normal(size=(18, 20))
        result = self.analyze(x, max_spectral_matrix_dim=4, max_spectral_observations=3,
                              covariance_pairs=11, seed=2)
        rng = np.random.default_rng(3)
        left = rng.integers(20, size=11)
        right = rng.integers(19, size=11)
        right += right >= left
        covariance = np.cov(x, rowvar=False)
        correlation = np.corrcoef(x, rowvar=False)
        self.assertAlmostEqual(result['off_diagonal']['mean_absolute_covariance'],
                               float(np.abs(covariance[left, right]).mean()))
        self.assertAlmostEqual(result['off_diagonal']['mean_absolute_correlation'],
                               float(np.abs(correlation[left, right]).mean()))
        self.assertAlmostEqual(result['basic']['covariance_trace'], float(np.trace(covariance)))
        rows = result['spectral']['observation_indices']
        subset_eigenvalues = np.linalg.eigvalsh(np.cov(x[rows], rowvar=False))[::-1]
        np.testing.assert_allclose(result['spectral']['eigenvalues'], subset_eigenvalues, atol=1e-13)
        self.assertEqual(result['spectral']['attainable_rank'], 2)

    def test_channel_axes_match_original_vicreg_reshape(self):
        raw = np.arange(3 * 2 * 2 * 3., dtype=float).reshape(3, 2, 2, 3)
        view = RepresentationView(raw, 'channel')
        expected = raw.transpose(0, 2, 3, 1).reshape(-1, 2)
        np.testing.assert_array_equal(view.read(np.arange(view.n)), expected)
        result = diagnose(view)
        direct = self.analyze(expected)
        self.assertEqual(result['basic'], direct['basic'])
        self.assertEqual(result['spectral'], direct['spectral'])
        self.assertEqual(view.metadata()['observation_count'], 18)
        self.assertEqual(view.metadata()['sample_count'], 3)
        sample = self.analyze(raw.reshape(3, -1))
        self.assertEqual(sample['representation']['feature_dimension'], 12)
        self.assertNotEqual(sample['representation']['observation_count'], view.n)

    def test_temporal_channel_axes_and_flat_cache_reconstruction(self):
        raw = np.arange(2 * 3 * 2 * 2 * 2., dtype=float).reshape(2, 3, 2, 2, 2)
        flat = raw.reshape(2, -1)
        manifest = {'aggregation': 'flatten', 'sample_count': 2,
                    'feature_shape': [24], 'raw_latent_shape': [3, 2, 2, 2]}
        view = view_from_cache(flat, manifest, 'channel')
        np.testing.assert_array_equal(view.read(np.arange(view.n)), raw.transpose(0, 2, 3, 4, 1).reshape(-1, 3))
        sample = view_from_cache(flat, manifest, 'sample')
        self.assertEqual(sample.n, 2)
        manifest['aggregation'] = 'raw'
        with self.assertRaises(ValueError):
            view_from_cache(flat, manifest, 'sample')

    def test_near_constant_threshold_and_single_feature(self):
        x = np.column_stack([np.arange(5), np.arange(5) * 1e-10, np.ones(5)])
        result = self.analyze(x)
        self.assertAlmostEqual(result['basic']['near_constant_dimension_fraction'], 2 / 3)
        self.assertIsNone(result['off_diagonal']['mean_absolute_correlation'])
        one = self.analyze(np.arange(5).reshape(-1, 1))
        self.assertEqual(one['off_diagonal']['mean_absolute_covariance'], 0)
        self.assertEqual(one['spectral']['numerical_rank'], 1)

    def test_spectral_definitions_and_roundoff_policy(self):
        result = spectral_summary([3, 1, -1e-12], 10, 3)
        self.assertEqual(result['clipped_negative_eigenvalues'], 1)
        self.assertEqual(result['numerical_rank'], 2)
        self.assertAlmostEqual(result['spectral_entropy'], -.75 * np.log(.75) - .25 * np.log(.25))
        self.assertAlmostEqual(result['participation_ratio'], 1.6)
        self.assertEqual(result['components_for_variance_percent']['90'], 2)
        with self.assertRaisesRegex(ValueError, 'negative'):
            spectral_summary([3, 1, -.1], 10, 3)
        small = spectral_summary([1e-100, 1e-100], 4, 2)
        self.assertAlmostEqual(small['effective_rank'], 2)
        self.assertAlmostEqual(small['effective_rank_relative_to_attainable'], 1)

    def test_pairwise_hand_checked_values_and_zero_norm_policy(self):
        x = np.array([[0, 0], [3, 0], [0, 4.]])
        result = self.analyze(x)
        self.assertEqual(result['pairwise']['pair_count'], 3)
        self.assertEqual(result['pairwise']['undefined_cosine_pairs'], 2)
        self.assertEqual(result['pairwise']['cosine_similarity']['mean'], 0)
        self.assertEqual(result['pairwise']['euclidean_distance']['mean'], 4)
        self.assertEqual(result['pairwise']['euclidean_distance']['min'], 3)
        self.assertEqual(result['pairwise']['euclidean_distance']['max'], 5)

    def test_memmap_read_and_no_input_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fixture.npy'
            x = np.arange(60.).reshape(5, 12)
            np.save(path, x)
            source = np.load(path, mmap_mode='r')
            before = path.read_bytes()
            result = diagnose(RepresentationView(source, 'channel', raw_latent_shape=[3, 2, 2]))
            self.assertEqual(result['representation']['observation_count'], 20)
            self.assertEqual(path.read_bytes(), before)

    def test_reject_nonfinite_empty_and_invalid_shapes(self):
        for values in (np.zeros((1, 3)), np.zeros((4, 0)), np.array([1., 2.])):
            with self.assertRaises(ValueError):
                RepresentationView(values, 'sample')
        for value in (float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'NaN or infinite'):
                self.analyze([[0, 1], [2, value]])
        with self.assertRaises(ValueError):
            RepresentationView(np.zeros((3, 12)), 'channel', raw_latent_shape=[5, 2])
        with self.assertRaises(ValueError):
            self.analyze(np.zeros((3, 4)), pairwise_pairs=0)
        with self.assertRaises(ValueError):
            self.analyze(np.zeros((3, 4)), near_constant_std=-1)

    def test_numerical_overflow_fails_without_nonfinite_results(self):
        with self.assertRaisesRegex(ValueError, 'numerical failure'):
            self.analyze([[1e308, -1e308], [-1e308, 1e308]])


if __name__ == '__main__':
    unittest.main()
