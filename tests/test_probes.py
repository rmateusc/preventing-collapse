"""Small synthetic probe tests, not Active Matter experiments or findings."""
import unittest

import numpy as np
import torch

from frozen_eval.preprocessing import FeatureSplit, TargetNormalizer, mse_metrics, training_mean_metrics
from frozen_eval.probes import KNNConfig, KNNProbe, LinearConfig, fit_linear, select_knn, select_linear


def split(x, y, name='train', ids=None):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return FeatureSplit(x, y, name, tuple(ids or [f'{name}-{i}' for i in range(len(x))]))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.train = split([[0], [2], [4]], [[0, 10], [2, 20], [4, 30]])
        self.valid = split([[1], [3]], [[1, 15], [3, 25]], 'valid')

    def test_training_only_normalization_inverse_and_constants(self):
        normalizer = TargetNormalizer.fit(self.train, batch_size=1)
        np.testing.assert_allclose(normalizer.mean, [2, 20])
        np.testing.assert_allclose(normalizer.population_std, np.std(self.train.targets, axis=0))
        np.testing.assert_allclose(normalizer.inverse(normalizer.transform(self.valid.targets)), self.valid.targets)
        for name in ('valid', 'test'):
            wrong = split([[1]], [[999, 999]], name)
            with self.assertRaisesRegex(ValueError, 'train only'):
                TargetNormalizer.fit(wrong)
        constant = split([[1], [1]], [[3, 9], [3, 9]])
        fitted = TargetNormalizer.fit(constant)
        self.assertEqual(fitted.constant_targets, (True, True))
        np.testing.assert_array_equal(fitted.transform([[4, 11]]), [[1, 2]])
        self.assertEqual(fitted.metadata()['ddof'], 0)

    def test_metric_definitions_and_mean_reference(self):
        normalizer = TargetNormalizer.fit(self.train)
        prediction = normalizer.transform(self.valid.targets) + [1, 2]
        metrics = mse_metrics(prediction, self.valid, normalizer)
        self.assertEqual(metrics['standardized_mse'], {'alpha': 1., 'zeta': 4.})
        self.assertEqual(metrics['mean_standardized_mse'], 2.5)
        np.testing.assert_allclose(list(metrics['original_scale_mse'].values()), [8 / 3, 800 / 3])
        reference = training_mean_metrics(self.train, self.valid, normalizer)
        self.assertGreater(reference['mean_standardized_mse'], 0)

    def test_hand_checked_knn_and_block_independence(self):
        probe = KNNProbe(self.train, KNNConfig(neighbors=2, query_batch_size=1, reference_batch_size=1))
        predicted = probe.normalizer.inverse(probe.predict(self.valid))
        np.testing.assert_allclose(predicted, [[1, 15], [3, 25]])
        other = KNNProbe(self.train, KNNConfig(neighbors=2, query_batch_size=20, reference_batch_size=20))
        np.testing.assert_array_equal(probe.predict(self.valid), other.predict(self.valid))

    def test_duplicate_embeddings_distance_weighting_and_ties(self):
        train = split([[1], [1], [3]], [[2, 4], [4, 8], [100, 200]])
        valid = split([[1]], [[3, 6]], 'valid')
        probe = KNNProbe(train, KNNConfig(neighbors=3, weights='distance', reference_batch_size=1))
        np.testing.assert_allclose(probe.normalizer.inverse(probe.predict(valid)), [[3, 6]])
        one = KNNProbe(train, KNNConfig(neighbors=1, reference_batch_size=1))
        np.testing.assert_allclose(one.normalizer.inverse(one.predict(valid)), [[2, 4]])

    def test_self_exclusion_uses_identity_not_equal_embedding(self):
        probe = KNNProbe(self.train, KNNConfig(neighbors=1))
        physical = probe.normalizer.inverse(probe.predict(self.train))
        np.testing.assert_allclose(physical, [[2, 20], [0, 10], [2, 20]], atol=1e-14)
        with self.assertRaisesRegex(ValueError, 'eligible'):
            KNNProbe(self.train, KNNConfig(neighbors=3)).predict(self.train)

    def test_validation_selection_and_test_gates(self):
        best, record = select_knn(self.train, self.valid, [KNNConfig(neighbors=1), KNNConfig(neighbors=2)])
        self.assertEqual(best.config.neighbors, 2)
        self.assertEqual(record['selection_split'], 'valid')
        test = split([[1], [3]], self.valid.targets, 'test')
        with self.assertRaises(ValueError):
            select_knn(self.train, test, [KNNConfig(neighbors=1)])
        with self.assertRaises(ValueError):
            fit_linear(self.train, test)
        with self.assertRaisesRegex(ValueError, 'opt-in'):
            best.predict(test)
        np.testing.assert_allclose(best.predict(test, allow_test=True), best.predict(self.valid))
        with self.assertRaises(ValueError):
            KNNProbe(self.valid)

    def test_known_linear_relationship_and_single_layer(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(24, 3))
        vx = rng.normal(size=(8, 3))
        weight = np.array([[1., 2.], [-2., .5], [.25, -1.]])
        train = split(x, x @ weight + [2, -3])
        valid = split(vx, vx @ weight + [2, -3], 'valid')
        cfg = LinearConfig(epochs=350, batch_size=24, lr=.05, weight_decay=0,
                           warmup_epochs=0, scheduler='none', seed=7)
        state = torch.random.get_rng_state().clone()
        probe = fit_linear(train, valid, cfg)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertIsInstance(probe.layer, torch.nn.Linear)
        self.assertEqual(len(list(probe.layer.modules())), 1)
        self.assertFalse(any(p.requires_grad for p in probe.layer.parameters()))
        metrics = mse_metrics(probe.predict(valid), valid, probe.normalizer)
        self.assertLess(metrics['mean_standardized_mse'], 1e-9)
        scores = [r['validation_mean_standardized_mse'] for r in probe.history]
        self.assertEqual(probe.selected_epoch, int(np.argmin(scores)))
        repeated = fit_linear(train, valid, cfg)
        np.testing.assert_array_equal(probe.predict(valid), repeated.predict(valid))
        for key, value in probe.layer.state_dict().items():
            torch.testing.assert_close(value, repeated.layer.state_dict()[key], rtol=0, atol=0)

    def test_constant_embeddings_are_finite(self):
        train = split(np.ones((4, 2)), [[0, 0], [1, 2], [2, 4], [3, 6]])
        valid = split(np.ones((2, 2)), [[1, 2], [2, 4]], 'valid')
        cfg = LinearConfig(epochs=4, warmup_epochs=0, batch_size=3)
        linear = fit_linear(train, valid, cfg)
        knn = KNNProbe(train, KNNConfig(neighbors=4))
        self.assertTrue(np.isfinite(linear.predict(valid)).all())
        np.testing.assert_allclose(knn.predict(valid), 0, atol=1e-15)

    def test_invalid_data_configs_and_overlap(self):
        for x, y in [([[float('nan')]], [[1, 2]]), ([[1]], [[float('inf'), 2]])]:
            with self.assertRaises(ValueError):
                split(x, y)
        for cfg in (KNNConfig(neighbors=0), KNNConfig(neighbors=4), KNNConfig(metric='cosine')):
            with self.assertRaises(ValueError):
                KNNProbe(self.train, cfg)
        with self.assertRaises(ValueError):
            fit_linear(self.train, self.valid, LinearConfig(epochs=0))
        overlap = split([[1]], [[1, 2]], 'valid', ids=['train-0'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            KNNProbe(self.train, KNNConfig(neighbors=1)).predict(overlap)
        with self.assertRaisesRegex(ValueError, 'ordered'):
            FeatureSplit(self.train.features, self.train.targets, 'train', self.train.sample_ids, ('zeta', 'alpha'))

    def test_linear_configuration_and_validation_only_search(self):
        cfg = LinearConfig.from_config({'ft': {'num_epochs': 3, 'lr': .02, 'batch_size': 2,
                                               'lr_scheduler': 'none'}}, seed=9)
        self.assertEqual(cfg.lr, .02)
        self.assertEqual(cfg.seed, 9)
        best, selection = select_linear(self.train, self.valid, [cfg])
        self.assertEqual(selection['selection_split'], 'valid')
        self.assertEqual(best.config, cfg)
        test = split([[1]], [[1, 2]], 'test')
        with self.assertRaises(ValueError):
            select_linear(self.train, test, [cfg])
        with self.assertRaises(ValueError):
            best.predict(test)
        with self.assertRaises(ValueError):
            LinearConfig.from_config({'ft': {'head_type': 'mlp'}})

    def test_cache_format_is_explicit(self):
        manifest = {'aggregation': 'flatten', 'dataset': {'split': 'train',
                    'sample_ids': list(self.train.sample_ids), 'label_order': ['alpha', 'zeta'], 'formal_evaluation': True}}
        loaded = FeatureSplit.from_cache(self.train.features, self.train.targets, manifest)
        np.testing.assert_array_equal(loaded.targets, self.train.targets)
        manifest['dataset']['formal_evaluation'] = False
        with self.assertRaisesRegex(ValueError, 'allow_smoke'):
            FeatureSplit.from_cache(self.train.features, self.train.targets, manifest)
        FeatureSplit.from_cache(self.train.features, self.train.targets, manifest, allow_smoke=True)
        manifest['aggregation'] = 'raw'
        with self.assertRaises(ValueError):
            FeatureSplit.from_cache(self.train.features, self.train.targets, manifest)


if __name__ == '__main__':
    unittest.main()
