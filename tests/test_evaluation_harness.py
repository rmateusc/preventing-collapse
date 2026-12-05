"""Synthetic integration only: mock encoders/data; no HPC or real test access."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frozen_eval import evaluate
from frozen_eval.data import EvaluationProtocol, NamedWindowDataset
from frozen_eval.encoder import load_encoder


class TinyEncoder(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.))

    def forward(self, x):
        return x * self.scale


class TinyBase:
    noise_std = 0
    subset_indices = None

    def __init__(self, split):
        self.index = [(f'{split}.h5', obj, start) for obj in range(2) for start in range(3)]

    def __getitem__(self, i):
        _, obj, start = self.index[i]
        return {'context': torch.full((2, 2, 2), float(obj) + start / 10)}


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'weights').mkdir()
        self.checkpoint = self.root / 'weights/encoder.pth'
        torch.save(TinyEncoder().state_dict(), self.checkpoint)
        self.config = {'model': {'objective': 'jepa', 'dims': [2], 'num_res_blocks': [1]},
                       'dataset': {'name': 'active_matter', 'num_frames': 4, 'num_chans': 2},
                       'ft': {'num_epochs': 3, 'batch_size': 3, 'lr': .01,
                              'lr_scheduler': 'none', 'lr_scheduler_warmup_epochs': 0}}
        self.config_path = self.root / 'saved.yaml'
        self.config_path.write_text('synthetic config placeholder; loader is mocked\n')
        self.protocol = self.root / 'protocol.json'
        self.protocol.write_text(json.dumps(asdict(EvaluationProtocol(4, 1, 224, 'flatten'))))
        self.opened, self.encoders = [], []
        self.output = self.root / 'result'
        self.addCleanup(patch.stopall)
        patch.object(evaluate, 'load_config', return_value=self.config).start()
        def load(path, config, device):
            model, provenance = load_encoder(path, config, device, encoder_factory=TinyEncoder)
            self.encoders.append(model)
            return model, provenance
        patch.object(evaluate, 'load_encoder', side_effect=load).start()
        patch.object(evaluate, 'build_dataset', side_effect=self.dataset).start()

    def dataset(self, root, config, protocol, split, *, smoke_limit=None, allow_test=False, smoke_sampling='leading', sampling_seed=42):
        if split == 'test':
            # This must already exist before ANY test dataset is constructed.
            record = json.loads((self.output / 'selection.json').read_text())
            self.assertEqual(record['selection_split'], 'valid')
            self.assertTrue(record['methods'])
        self.opened.append(split)
        return NamedWindowDataset(TinyBase(split), {f'{split}.h5': np.array([[-3., 2.], [1., 8.]])},
                                  [{'file': f'{split}.h5', 'sha256': f'synthetic-{split}'}],
                                  protocol, split, smoke_limit=smoke_limit, allow_test=allow_test,
                                  smoke_sampling=smoke_sampling, sampling_seed=sampling_seed)

    def args(self, mode='both', output=None):
        return evaluate.parser().parse_args([
            '--mode', mode, '--checkpoint', str(self.checkpoint), '--config', str(self.config_path),
            '--dataset-root', str(self.root / 'active_matter'), '--protocol', str(self.protocol),
            '--cache-root', str(self.root / 'caches'), '--output-dir', str(output or self.output),
            '--smoke-limit', '4', '--knn-neighbors', '1', '2', '--linear-warmup-epochs', '0',
        ])

    def test_end_to_end_and_cache_only_reuse_are_deterministic(self):
        first = evaluate.run(self.args())
        self.assertEqual(self.opened, ['train', 'valid'])
        self.assertEqual(first['split_counts'], {'train': 4, 'valid': 4})
        self.assertFalse(first['formal_evaluation'])
        self.assertEqual(first['feature_shape'], [8])
        self.assertEqual(set(first['metrics']), {'linear', 'knn', 'training_mean'})
        self.assertEqual(first['selection']['normalization']['fit_split'], 'train')
        self.assertTrue(all(not p.requires_grad for p in self.encoders[0].parameters()))
        self.assertEqual(self.encoders[0].scale.item(), 2.)
        args = evaluate.parser().parse_args([
            '--cache-index', str(self.output / 'cache_index.json'),
            '--output-dir', str(self.root / 'reuse'), '--smoke-limit', '4',
            '--knn-neighbors', '1', '2', '--linear-warmup-epochs', '0',
        ])
        second = evaluate.run(args)
        self.assertEqual(first['metrics'], second['metrics'])
        self.assertEqual(self.opened, ['train', 'valid'])
        for name in ('linear_probe_metrics.csv', 'knn_metrics.csv'):
            self.assertEqual((self.output / name).read_text(), (self.root / 'reuse' / name).read_text())
            with (self.output / name).open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r['target'] for r in rows], ['alpha', 'zeta', 'mean'])
            self.assertEqual(rows[-1]['original_scale_mse'], '')

    def test_extraction_only_never_fits_a_probe(self):
        with patch.object(evaluate, 'select_linear', side_effect=AssertionError('must not fit')):
            result = evaluate.run(self.args(mode='extract'))
        self.assertEqual(result['metrics'], {})
        self.assertFalse((self.output / 'selection.json').exists())
        self.assertTrue((self.output / 'cache_index.json').exists())

    def test_test_gate_runs_before_data_access(self):
        args = self.args()
        args.split = 'test'
        with self.assertRaisesRegex(ValueError, 'Test requires'):
            evaluate.run(args)
        self.assertEqual(self.opened, [])
        self.assertFalse(self.output.exists())

    def test_selection_saved_before_opted_in_synthetic_test(self):
        self.protocol.write_text(json.dumps(asdict(EvaluationProtocol(
            4, 1, 224, 'flatten', status='approved', reference='synthetic-fixture-only',
            expected_counts={'train': 6, 'valid': 6, 'test': 6}))))
        args = self.args(mode='knn')
        args.smoke_limit, args.split, args.allow_test = None, 'test', True
        result = evaluate.run(args)
        self.assertEqual(self.opened, ['train', 'valid', 'test'])
        self.assertEqual([x['split'] for x in result['metrics']['knn']], ['valid', 'test'])
        self.assertEqual(result['selection']['methods']['knn']['selection']['selection_split'], 'valid')

    def test_unresolved_formal_protocol_fails_without_data(self):
        args = self.args()
        args.smoke_limit = None
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            evaluate.run(args)
        self.assertEqual(self.opened, [])

    def test_corrupt_index_identity_and_overwrite_are_rejected(self):
        evaluate.run(self.args(mode='extract'))
        with self.assertRaises(FileExistsError):
            evaluate.run(self.args(mode='extract'))
        index = json.loads((self.output / 'cache_index.json').read_text())
        index['splits']['valid']['expected_identity']['aggregation'] = 'raw'
        bad = self.root / 'bad_index.json'
        bad.write_text(json.dumps(index))
        args = evaluate.parser().parse_args(['--cache-index', str(bad), '--smoke-limit', '4',
                                            '--output-dir', str(self.root / 'bad_result')])
        with self.assertRaisesRegex(ValueError, 'Incompatible cache'):
            evaluate.run(args)
        self.assertFalse((self.root / 'bad_result/evaluation_manifest.json').exists())

    def test_cross_cache_checkpoint_mismatch(self):
        evaluate.run(self.args(mode='extract'))
        index = json.loads((self.output / 'cache_index.json').read_text())
        entry = index['splits']['valid']
        manifest_path = Path(entry['path']) / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['provenance']['checkpoint_sha256'] = 'different'
        entry['expected_identity']['provenance']['checkpoint_sha256'] = 'different'
        manifest_path.write_text(json.dumps(manifest))
        bad = self.root / 'mismatch.json'
        bad.write_text(json.dumps(index))
        args = evaluate.parser().parse_args(['--cache-index', str(bad), '--smoke-limit', '4',
                                            '--output-dir', str(self.root / 'mismatch_result')])
        with self.assertRaisesRegex(ValueError, 'different checkpoint'):
            evaluate.run(args)

    def test_default_does_not_read_test_index_entry(self):
        evaluate.run(self.args(mode='extract'))
        index = json.loads((self.output / 'cache_index.json').read_text())
        index['splits']['test'] = {'path': '/must/not/be/read', 'expected_identity': {}}
        idx = self.root / 'extra_test.json'
        idx.write_text(json.dumps(index))
        args = evaluate.parser().parse_args(['--mode', 'knn', '--cache-index', str(idx),
                                            '--smoke-limit', '4', '--knn-neighbors', '1',
                                            '--output-dir', str(self.root / 'no_test')])
        result = evaluate.run(args)
        self.assertNotIn('test', result['split_counts'])


if __name__ == '__main__':
    unittest.main()
