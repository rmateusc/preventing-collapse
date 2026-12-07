"""CPU-only integration and guard tests. All inputs/reports are synthetic."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf

from physics_jepa.utils.hydra import compose
from preventing_collapse.capacity import (Diagnostics, describe, exclusive_output, feasibility_class,
                                         recovery_choice, trainer_class, validate_controls)
from preventing_collapse.capacity_metrics import covariance_summary, representation_summary, row_summary
from preventing_collapse.capacity_plan import allocation_hours

ROOT = Path(__file__).resolve().parents[1]


def config(name='spectral'):
    return compose(str(ROOT / f'configs/train_activematter_large_{name}.yaml'))


class CapacityRuntimeTests(unittest.TestCase):
    def test_rank_and_magnitude_are_separate(self):
        torch.manual_seed(4)
        x = torch.randn(8, 192, 2, 2)
        full = representation_summary(x)
        small = representation_summary(x * 1e-8)
        self.assertEqual(full['sample']['attainable_rank'], 7)
        self.assertEqual(full['channel']['attainable_rank'], 31)
        self.assertEqual(full['pooled']['attainable_rank'], 7)
        self.assertAlmostEqual(full['sample']['effective_rank'], small['sample']['effective_rank'], places=6)
        self.assertAlmostEqual(small['sample']['covariance_trace'] / full['sample']['covariance_trace'], 1e-16, delta=1e-22)
        zero = representation_summary(torch.zeros_like(x))
        for level in zero.values():
            self.assertEqual(level['effective_rank'], 0)
            self.assertEqual(level['std_mean'], 0)
            self.assertEqual(level['covariance_trace'], 0)
        self.assertTrue(all(v.grad_fn is None for v in (x,)))

    def test_dual_spectrum_matches_explicit_covariance(self):
        torch.manual_seed(6)
        rows = torch.randn(5, 23).double()
        dual = row_summary(rows)
        direct = covariance_summary(torch.cov(rows.T), len(rows))
        for key in ('effective_rank', 'participation_ratio', 'covariance_trace', 'variance_per_dimension',
                    'largest_eigenvalue_share', 'std_mean', 'std_min', 'corr_offdiag_abs'):
            self.assertAlmostEqual(dual[key], direct[key], places=9)
        # Verify the high-dimensional path only diagonalizes the small sample Gram matrix.
        eigvalsh = torch.linalg.eigvalsh
        shapes = []
        def inspect(matrix):
            shapes.append(matrix.shape)
            return eigvalsh(matrix)
        with patch('torch.linalg.eigvalsh', side_effect=inspect):
            row_summary(torch.randn(8, 37632))
        self.assertEqual(shapes, [torch.Size([8, 8])])

    def test_native_selectors_and_larger_checkpoint(self):
        from physics_jepa import train as native
        from physics_jepa.model import vicreg_loss_3d, vicreg_loss_bcs
        from preventing_collapse.spectral import MultilevelSpectralLoss
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for criterion in ('vicreg', 'sigreg', 'unregularized', 'spectral'):
                with self.subTest(criterion=criterion):
                    cfg = config(criterion)
                    validate_controls(cfg)
                    cls = trainer_class()
                    trainer = cls.__new__(cls)
                    trainer.cfg, trainer.train_cfg, trainer.rank, trainer.world_size = cfg, cfg.train, 'cpu', 1
                    with patch.object(native, 'summarize_convs', return_value='synthetic'):
                        components, loss = trainer.get_model_components()
                    if criterion == 'spectral':
                        self.assertIsInstance(loss, MultilevelSpectralLoss)
                    else:
                        self.assertIs(loss.func, vicreg_loss_bcs if criterion == 'sigreg' else vicreg_loss_3d)
                    pred, result = trainer.pred_fn({'context': torch.randn(2, 11, 4, 32, 32),
                                                   'target': torch.randn(2, 11, 4, 32, 32)}, components, loss)
                    result['loss'].backward()
                    self.assertTrue(torch.isfinite(result['loss']))
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for c in components for p in c.parameters()))
                    self.assertEqual(pred.shape, (2, 192, 2, 2))
        finally:
            torch.set_num_threads(old_threads)

    def test_control_guards(self):
        for key, value in [('train.batch_size', 4), ('perf.amp', 'bf16'), ('train.noise_std', 0),
                           ('train.std_coeff', 1), ('train.spectral.variance_coeff', 2), ('seed', 1)]:
            cfg = config('vicreg' if key == 'train.std_coeff' else 'spectral')
            OmegaConf.update(cfg, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_controls(cfg)

    def test_recovery_fresh_restart_mismatch_corruption_complete(self):
        from preventing_collapse.resume import ResumeError, run_name_of
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config()
            cfg.out_path = tmp
            with exclusive_output(tmp):
                self.assertEqual(recovery_choice(cfg, True), (None, False))
                self.assertEqual(recovery_choice(cfg, True), (None, False))
                with self.assertRaises(ResumeError): recovery_choice(cfg, False)
                changed = copy.deepcopy(cfg)
                changed.train.spectral.variance_coeff = 5.
                with self.assertRaises(ResumeError): recovery_choice(changed, True)
                run = Path(tmp) / (run_name_of(cfg) + '_2026-12-07_12-00-00')
                run.mkdir()
                state = {'components': {}, 'config': OmegaConf.to_container(cfg, resolve=True),
                         'epoch': 0, 'step_in_epoch': None}
                torch.save(state, run / 'last.pt')
                selected, done = recovery_choice(cfg, True)
                self.assertEqual(selected, run / 'last.pt')
                self.assertFalse(done)
                (run / 'last.pt').write_bytes(b'broken')
                with self.assertRaises(ResumeError): recovery_choice(cfg, True)
                torch.save(state, run / 'last.prev.pt')
                selected, done = recovery_choice(cfg, True)
                self.assertEqual(selected, run / 'last.pt')  # native loader uses validated previous fallback
                state['epoch'] = 29
                torch.save(state, run / 'last.pt')
                self.assertEqual(recovery_choice(cfg, True), (None, True))

    def test_diagnostics_do_not_change_rng_outputs_or_gradients(self):
        from preventing_collapse.tracking import RunTracker
        with tempfile.TemporaryDirectory() as tmp:
            encoder, predictor = torch.nn.Conv2d(2, 4, 1), torch.nn.Conv2d(4, 4, 1)
            trainer = type('T', (), {'tracker': RunTracker(None)})()
            x, y = torch.randn(3, 2, 2, 2), torch.randn(3, 2, 2, 2)
            reference = predictor(encoder(x))
            reference.sum().backward()
            gradients = [p.grad.clone() for m in (encoder, predictor) for p in m.parameters()]
            for m in (encoder, predictor): m.zero_grad()
            diagnostics = Diagnostics(trainer, [encoder, predictor], Path(tmp) / 'diagnostics.jsonl')
            rng = torch.get_rng_state().clone()
            context = encoder(x)
            encoder(y)  # both JEPA branches
            output = predictor(context)
            output.sum().backward()
            torch.testing.assert_close(output, reference, rtol=0, atol=0)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for before, now in zip(gradients, [p.grad for m in (encoder, predictor) for p in m.parameters()]):
                torch.testing.assert_close(before, now, rtol=0, atol=0)
            encoder.eval(); predictor.eval()
            with torch.no_grad():
                ctx = encoder(x); encoder(y); predictor(ctx)
            diagnostics.finish_validation()
            diagnostics.close()
            records = [json.loads(line) for line in diagnostics.path.read_text().splitlines()]
            self.assertEqual(len(records), 24)  # 9 train, 9 val-batch, 6 val-epoch
            self.assertEqual({r['view'] for r in records}, {'ctx', 'tgt', 'pred'})
            # Exercise actual histogram construction without starting a W&B service.
            active = type('Tracker', (), {'active': True, 'global_step': 37, 'run': Mock()})()
            trainer.tracker = active
            diagnostics = Diagnostics(trainer, [encoder, predictor], Path(tmp) / 'active.jsonl')
            with torch.no_grad():
                ctx = encoder(x); encoder(y); predictor(ctx)
            diagnostics.finish_validation()
            diagnostics.close()
            self.assertEqual(active.run.log.call_count, 15)
            self.assertTrue(all(call.args[0]['trainer/global_step'] == 37 for call in active.run.log.call_args_list))

    def test_allocation_guards(self):
        cfg = config()
        report = dict(source_revision='synthetic', source_dirty=False, parameters=describe(cfg)['parameters'],
                      config=OmegaConf.to_container(cfg, resolve=True), train_batches_measured=34,
                      val_batches_measured=2, peak_allocated_bytes=18 * 1024**3,
                      peak_reserved_bytes=20 * 1024**3, recommended_hours=27,
                      gpu_name='Synthetic A100 report fixture', gpu_total_bytes=40 * 1024**3)
        self.assertEqual(allocation_hours(report, cfg, 30, 'synthetic'), 27)
        for key, value in [('source_revision', 'other'), ('recommended_hours', 40),
                           ('peak_reserved_bytes', 40 * 1024**3), ('source_dirty', True)]:
            bad = {**report, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                allocation_hours(bad, cfg, 30, 'synthetic')

    def test_bounded_completion_never_writes_resume(self):
        from preventing_collapse.spectral_sanity import _FinishedSanity, _BoundedLoader
        cls = feasibility_class()
        trainer = cls.__new__(cls)
        calls = []
        trainer.tracker = type('Tracker', (), {'on_epoch_end': lambda _, e: calls.append(e)})()
        with self.assertRaises(_FinishedSanity): trainer.on_epoch_end(0)
        self.assertEqual(calls, [0])
        loader = _BoundedLoader(list(range(100)), 34)
        self.assertEqual(len(loader), 100)
        self.assertEqual(len(list(loader)), 34)

    def test_native_loop_saves_config_before_diagnostic_directory(self):
        import toy
        from preventing_collapse.tracking import RunTracker
        with tempfile.TemporaryDirectory() as tmp:
            cls = toy.make_toy_trainer_class(trainer_class())
            trainer = cls(toy.toy_cfg(tmp, num_epochs=1))
            trainer._resume_path, trainer._step_offset = None, 0
            trainer.tracker = RunTracker(None)
            with patch('preventing_collapse.capacity.describe', return_value={'parameters': {'synthetic': 1}}):
                toy.run_training(trainer)
            run = next(Path(tmp).glob('toy-*'))
            self.assertTrue((run / 'config.yaml').is_file())
            self.assertTrue((run / 'last.pt').is_file())
            self.assertTrue((run / 'capacity-diagnostics.jsonl').is_file())


if __name__ == '__main__':
    unittest.main()
