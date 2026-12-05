"""Headless synthetic figures only; not project experiment artifacts."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from frozen_eval.diagnostics import RepresentationView, diagnose
from frozen_eval.plotting import (TrainingPCA, collect_plot_data, plot_diagnostics,
                                 plot_physical_parameters, plot_validation_predictions)
from frozen_eval.preprocessing import FeatureSplit
from frozen_eval.probes import LinearConfig, fit_linear


def split(x, name, targets=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(targets, dtype=float) if targets is not None else np.column_stack((x[:, 0], x[:, 0] * 2))
    return FeatureSplit(x, y, name, tuple(f'{name}-{i}' for i in range(len(x))))


class PCATests(unittest.TestCase):
    def test_training_only_projection_and_sign(self):
        train = split([[-2, 0], [-1, 0], [1, 0], [2, 0]], 'train')
        valid = split([[100, 0], [200, 0]], 'valid')
        pca = TrainingPCA.fit(train, max_samples=4)
        np.testing.assert_allclose(pca.mean, [0, 0])
        np.testing.assert_allclose(pca.transform(valid)[:, 0], [100, 200])
        self.assertEqual(pca.metadata['fit_split'], 'train')
        with self.assertRaises(ValueError):
            TrainingPCA.fit(valid)
        with self.assertRaises(ValueError):
            pca.transform(split([[1, 0]], 'test'))

    def test_constant_pca_is_finite_and_subsampling_reproducible(self):
        train = split(np.full((10, 4), .1), 'train')
        a, b = TrainingPCA.fit(train, max_samples=4, seed=3), TrainingPCA.fit(train, max_samples=4, seed=3)
        np.testing.assert_array_equal(a.components, np.zeros((2, 4)))
        np.testing.assert_array_equal(a.transform(train), np.zeros((10, 2)))
        self.assertEqual(a.metadata, b.metadata)
        self.assertEqual(a.metadata['fit_count'], 4)


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional plotting dependency is unavailable')
class PlotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_all_figures_and_reproducible_names(self):
        x = np.random.default_rng(3).normal(size=(8, 4))
        view = RepresentationView(x, 'sample')
        result = diagnose(view)
        data = collect_plot_data(view, result, max_observations=4, max_features=3)
        files = plot_diagnostics(result, data, self.root / 'first')
        self.assertEqual(set(files), {'eigenspectrum.png', 'eigenspectrum_log.png', 'cumulative_variance.png',
                                     'std_distribution.png', 'covariance_heatmap.png', 'correlation_heatmap.png',
                                     'pairwise_distributions.png', 'norm_distribution.png'})
        self.assertEqual(len(data['norms']), 4)
        columns = data['heatmap']['feature_indices']
        np.testing.assert_allclose(data['heatmap']['covariance'], np.cov(x[:, columns], rowvar=False))
        second = plot_diagnostics(result, data, self.root / 'second')
        self.assertEqual(files, second)
        for filename in files:
            a, b = self.root / 'first' / filename, self.root / 'second' / filename
            self.assertGreater(a.stat().st_size, 1000)
            self.assertEqual(hashlib.sha256(a.read_bytes()).digest(), hashlib.sha256(b.read_bytes()).digest())
        import matplotlib
        self.assertEqual(matplotlib.get_backend().lower(), 'agg')

    def test_constant_features_and_zero_log_spectrum(self):
        view = RepresentationView(np.zeros((5, 3)), 'sample')
        result = diagnose(view)
        data = collect_plot_data(view, result)
        self.assertTrue(all(value is None for row in data['heatmap']['correlation'] for value in row))
        self.assertEqual(data['pairwise']['cosine_values'], [])
        self.assertEqual(len(plot_diagnostics(result, data, self.root / 'constant')), 8)

    def test_optional_targets_and_validation_prediction_plots(self):
        self.assertEqual(plot_physical_parameters(None, None, self.root / 'absent')['files'], [])
        train = split([[-2, 0], [-1, 1], [1, 0], [2, 1]], 'train')
        valid = split([[-1.5, .1], [1.5, .9]], 'valid')
        metadata = plot_physical_parameters(train, valid, self.root / 'pca', fit_samples=4)
        self.assertEqual(metadata['files'], ['pca_alpha.png', 'pca_zeta.png'])
        self.assertEqual(metadata['pca']['fit_split'], 'train')
        self.assertTrue((self.root / 'pca' / metadata['transform_file']).exists())
        self.assertEqual(len(metadata['transform_sha256']), 64)
        probe = fit_linear(train, valid, LinearConfig(epochs=3, warmup_epochs=0, batch_size=4))
        report = plot_validation_predictions(valid, probe.predict(valid), probe.normalizer, valid.sample_ids, self.root / 'predictions')
        self.assertEqual(report['files'], ['validation_predictions.png', 'validation_errors.png'])
        with self.assertRaises(ValueError):
            plot_validation_predictions(valid, probe.predict(valid), probe.normalizer, tuple(reversed(valid.sample_ids)), self.root / 'bad')
