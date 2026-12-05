"""Mock extraction → probes → diagnostics → figures → trajectory; no project data."""
from dataclasses import asdict
import importlib.util
import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from frozen_eval import diagnose as harness
from frozen_eval import evaluate
from frozen_eval.data import EvaluationProtocol, NamedWindowDataset
from frozen_eval.encoder import load_encoder
import test_evaluation_harness as fixtures


class DiagnosticHarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.weights = self.root / 'weights'
        self.weights.mkdir()
        for epoch, scale in ((1, 2.), (29, 4.)):
            torch.save({'scale': torch.tensor(scale)}, self.weights / f'ConvEncoder_{epoch}.pth')
        (self.weights / 'ConvEncoder_step256.pth').write_text('not an epoch checkpoint')
        self.config = {'model': {'objective': 'jepa', 'dims': [2], 'num_res_blocks': [1]},
                       'dataset': {'name': 'active_matter', 'num_frames': 4, 'num_chans': 2},
                       'ft': {'num_epochs': 3, 'batch_size': 3, 'lr': .01, 'lr_scheduler': 'none', 'lr_scheduler_warmup_epochs': 0}}
        self.protocol = self.root / 'protocol.json'
        self.protocol.write_text(json.dumps(asdict(EvaluationProtocol(4, 1, 224, 'flatten'))))
        self.config_path = self.root / 'config.yaml'
        self.config_path.write_text('synthetic config; loader mocked')
        self.encoders, self.opened = [], []
        self.addCleanup(patch.stopall)
        patch.object(evaluate, 'load_config', return_value=self.config).start()
        def load(path, config, device):
            model, provenance = load_encoder(path, config, device, encoder_factory=fixtures.TinyEncoder)
            self.encoders.append(model)
            return model, provenance
        def dataset(root, config, protocol, split, *, smoke_limit=None, allow_test=False, smoke_sampling='leading', sampling_seed=42):
            self.assertIn(split, ('train', 'valid'))
            self.opened.append(split)
            return NamedWindowDataset(fixtures.TinyBase(split), {f'{split}.h5': np.array([[-3., 2.], [1., 8.]])},
                                      [{'file': f'{split}.h5', 'sha256': f'synthetic-{split}'}], protocol,
                                      split, smoke_limit=smoke_limit, allow_test=allow_test,
                                  smoke_sampling=smoke_sampling, sampling_seed=sampling_seed)
        patch.object(evaluate, 'load_encoder', side_effect=load).start()
        patch.object(evaluate, 'build_dataset', side_effect=dataset).start()

    def args(self, output='trajectory', trajectory=True, plots=False):
        argv = ['--checkpoint-dir' if trajectory else '--checkpoint',
                str(self.weights if trajectory else self.weights / 'ConvEncoder_1.pth'),
                '--config', str(self.config_path), '--dataset-root', str(self.root / 'active_matter'),
                '--protocol', str(self.protocol), '--cache-root', str(self.root / 'caches'),
                '--output-dir', str(self.root / output), '--smoke-limit', '4',
                '--max-spectral-matrix-dim', '4', '--max-spectral-observations', '4',
                '--pairwise-pairs', '8', '--covariance-pairs', '8', '--plot-samples', '4']
        if trajectory:
            argv += ['--epochs', '29', '1']
        if not plots:
            argv += ['--no-plots']
        return harness.parser().parse_args(argv)

    def test_epoch_discovery_sorting_and_step_exclusion(self):
        found = harness.discover_checkpoints(self.weights, (29, 1))
        self.assertEqual([epoch for epoch, _ in found], [1, 29])
        self.assertEqual([epoch for epoch, _ in harness.discover_checkpoints(self.weights, all_epochs=True)], [1, 29])
        with self.assertRaises(ValueError):
            harness.discover_checkpoints(self.weights, (1, 9))

    def test_trajectory_and_cache_only_reuse(self):
        report = harness.run(self.args())
        self.assertEqual([item['epoch_index'] for item in report['checkpoints']], [1, 29])
        self.assertFalse(report['formal_evaluation'])
        self.assertEqual(len(self.encoders), 2)
        self.assertEqual(self.opened, ['train', 'valid', 'train', 'valid'])
        for item in report['checkpoints']:
            self.assertEqual(item['levels']['sample']['representation']['sample_count'], 4)
            self.assertEqual(item['levels']['channel']['representation']['observation_count'], 16)
        paths = [self.root / 'trajectory' / f'epoch-{epoch}' / 'extraction/cache_index.json' for epoch in (29, 1)]
        args = harness.parser().parse_args(['--cache-index', *map(str, paths), '--output-dir', str(self.root / 'cached'),
                                           '--smoke-limit', '4', '--no-plots'])
        with patch.object(evaluate, 'load_encoder', side_effect=AssertionError('must not reload')):
            cached = harness.run(args)
        self.assertEqual([item['epoch_index'] for item in cached['checkpoints']], [1, 29])
        self.assertEqual(len(self.encoders), 2)
        self.assertTrue((self.root / 'cached/checkpoint_trajectory.csv').is_file())
        self.assertTrue((self.root / 'cached/eigenvalues.csv').is_file())
        self.assertEqual(self.encoders[0].scale.item(), 2.)
        self.assertTrue(all(not p.requires_grad for model in self.encoders for p in model.parameters()))

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Optional plotting dependency unavailable')
    def test_full_synthetic_pipeline_with_probes_and_figures(self):
        args = self.args('complete', trajectory=False, plots=True)
        args.parameter_plots = True
        args.probe_mode, args.probe_epochs, args.probe_warmup_epochs = 'both', 3, 0
        args.probe_knn_neighbors = [1, 2]
        report = harness.run(args)
        checkpoint = report['checkpoints'][0]
        self.assertIn('linear', checkpoint['probe_scores'])
        self.assertIn('knn', checkpoint['probe_scores'])
        self.assertEqual(checkpoint['parameters']['pca']['fit_split'], 'train')
        for level in ('sample', 'channel'):
            folder = self.root / 'complete/epoch-1' / level
            self.assertTrue((folder / 'figure_manifest.json').exists())
            self.assertEqual(len(checkpoint['levels'][level]['figure_files']), 8)
        self.assertTrue((self.root / 'complete/effective_rank_comparison.png').exists())

    def test_changed_sample_order_is_rejected_between_checkpoints(self):
        harness.run(self.args())
        paths = [self.root / 'trajectory' / f'epoch-{epoch}/extraction/cache_index.json' for epoch in (1, 29)]
        index = json.loads(paths[1].read_text())
        entry = index['splits']['valid']
        manifest_path = Path(entry['path']) / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['dataset']['sample_ids'].reverse()
        entry['expected_identity']['dataset']['sample_ids'].reverse()
        manifest_path.write_text(json.dumps(manifest))
        paths[1].write_text(json.dumps(index))
        args = harness.parser().parse_args(['--cache-index', *map(str, paths), '--output-dir', str(self.root / 'bad'),
                                           '--smoke-limit', '4', '--no-plots'])
        with self.assertRaisesRegex(ValueError, 'Trajectory samples'):
            harness.run(args)
        self.assertFalse((self.root / 'bad/diagnostic_manifest.json').exists())

    def test_selection_of_basic_diagnostics_skips_spectral_and_pairwise(self):
        args = self.args(trajectory=False)
        args.diagnostics = ['basic']
        report = harness.run(args)
        self.assertIsNone(report['checkpoints'][0]['levels']['sample']['metrics']['effective_rank'])
        result = json.loads((self.root / 'trajectory/epoch-1/sample/diagnostics.json').read_text())
        self.assertIsNone(result['spectral'])
        self.assertIsNone(result['pairwise'])
        self.assertIsNone(result['off_diagonal'])

    def test_test_split_not_offered_and_output_overwrite_rejected(self):
        with patch('sys.stderr', new=io.StringIO()), self.assertRaises(SystemExit):
            harness.parser().parse_args(['--checkpoint', 'example', '--output-dir', str(self.root / 'result'), '--split', 'test'])
        harness.run(self.args(trajectory=False))
        with self.assertRaises(FileExistsError):
            harness.run(self.args(trajectory=False))
