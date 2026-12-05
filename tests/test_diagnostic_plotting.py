"""Headless synthetic figures only; not project experiment artifacts."""
import hashlib
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from frozen_eval.diagnostics import RepresentationView, diagnose
from frozen_eval.plotting import (TrainingPCA, collect_plot_data, plot_diagnostics,
                                 plot_physical_parameters, plot_validation_predictions,
                                 _histogram_edges, _histogram)
from frozen_eval.preprocessing import FeatureSplit
from frozen_eval.probes import LinearConfig, fit_linear


def split(x, name, targets=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(targets, dtype=float) if targets is not None else np.column_stack((x[:, 0], x[:, 0] * 2))
    return FeatureSplit(x, y, name, tuple(f'{name}-{i}' for i in range(len(x))))


class HistogramTests(unittest.TestCase):
    def assert_valid_edges(self, values):
        original = values.copy()
        values.setflags(write=False)
        edges = _histogram_edges(values)
        self.assertTrue(np.isfinite(edges).all())
        self.assertTrue(np.all(edges[1:] > edges[:-1]))
        self.assertTrue(np.isfinite(np.diff(edges)).all())
        self.assertLessEqual(edges[0], values.min())
        self.assertGreaterEqual(edges[-1], values.max())
        counts, _ = np.histogram(values, bins=edges)
        self.assertEqual(counts.sum(), len(values))
        np.testing.assert_array_equal(values, original)
        return edges

    def test_hpc_fixture_one_ulp_cosines(self):
        # Actual integrated-fixture range: only two representable edge values.
        values = np.array([0.9999999999999998, 0.9999999999999999, 0.9999999999999998])
        automatic = np.linspace(values.min(), values.max(), 31)
        self.assertTrue(np.any(automatic[1:] == automatic[:-1]))
        edges = self.assert_valid_edges(values)
        np.testing.assert_array_equal(edges, [values.min(), values.max()])
        # Explicit bins bypass the failing integer-bin construction on NumPy 2.4.
        ax = Mock()
        _histogram(ax, values)
        np.testing.assert_array_equal(ax.hist.call_args.kwargs['bins'], edges)
        np.testing.assert_array_equal(ax.hist.call_args.args[0], values)

    def test_constant_and_nearly_constant_ranges(self):
        largest = np.finfo(np.float64).max
        for value in (0., 1., -.1, 1e20, -1e20, largest, -largest):
            with self.subTest(constant=value):
                self.assert_valid_edges(np.full(5, value))
        for start, stop in ((0., np.nextafter(0., 1.)),
                            (1., np.nextafter(1., 2.)),
                            (-1., np.nextafter(-1., 0.)),
                            (1e20, np.nextafter(1e20, np.inf))):
            with self.subTest(range=(start, stop)):
                self.assert_valid_edges(np.array([start, stop, start]))

    def test_ordinary_distribution_keeps_numpy_bins_and_counts(self):
        values = np.linspace(-3., 5., 101)
        expected_counts, expected_edges = np.histogram(values, bins=30)
        edges = self.assert_valid_edges(values)
        np.testing.assert_array_equal(edges, expected_edges)
        np.testing.assert_array_equal(np.histogram(values, bins=edges)[0], expected_counts)

    def test_wide_finite_range_does_not_overflow_edges(self):
        largest = np.finfo(np.float64).max
        with np.errstate(over='raise', invalid='raise'):
            self.assert_valid_edges(np.array([-largest, 0., largest]))

    def test_empty_and_invalid_distributions(self):
        self.assertIsNone(_histogram_edges([]))
        ax = Mock()
        self.assertIsNone(_histogram(ax, [], empty_label='No defined pairs'))
        ax.hist.assert_not_called()
        self.assertEqual(ax.text.call_args.args[2], 'No defined pairs')
        for values in ([np.nan], [np.inf], [[1., 2.]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                _histogram_edges(values)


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
        original_result, original_data = copy.deepcopy(result), copy.deepcopy(data)
        files = plot_diagnostics(result, data, self.root / 'first')
        self.assertEqual(result, original_result)
        self.assertEqual(data, original_data)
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

    def test_real_histograms_accept_constant_near_constant_and_ordinary_data(self):
        from frozen_eval.plotting import _pyplot
        plt = _pyplot()
        cases = ([0.] * 4, [1.] * 4,
                 [0.9999999999999998, 0.9999999999999999],
                 np.linspace(-2., 3., 20))
        for values in cases:
            fig, ax = plt.subplots()
            try:
                counts, edges, _ = _histogram(ax, values)
                self.assertEqual(counts.sum(), len(values))
                self.assertTrue(np.all(edges[1:] > edges[:-1]))
            finally:
                plt.close(fig)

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
