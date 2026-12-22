"""Small CPU correctness checks; run directly with unittest (no HPC runtime required).

    python -m unittest discover -s tests -p test_model_capacity_scaling.py -v

Synthetic inputs and component checkpoints are not scientific results. Native trainer,
GPU allocation, full recovery and formal evaluation are separate integration gates.
"""
import io
from functools import partial
from pathlib import Path
import unittest

import torch
from omegaconf import OmegaConf

from physics_jepa.model import get_model_and_loss_cnn, vicreg_loss_bcs
from physics_jepa.utils.hydra import compose
from preventing_collapse.spectral import MultilevelSpectralLoss

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ('vicreg', 'sigreg', 'unregularized', 'spectral')


def config(criterion, overrides=()):
    return compose(str(ROOT / f'configs/train_activematter_large_{criterion}.yaml'), overrides)


def build(cfg):
    return get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans, sim_coeff=cfg.train.sim_coeff,
        std_coeff=cfg.train.std_coeff, cov_coeff=cfg.train.cov_coeff)


class CapacityScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_controls_and_independent_outputs(self):
        base = compose(str(ROOT / 'configs/train_activematter_fall26.yaml'))
        spectral = compose(str(ROOT / 'configs/train_activematter_spectral.yaml'))
        roots = set()
        for criterion in CRITERIA:
            with self.subTest(criterion=criterion):
                cfg = config(criterion)
                self.assertEqual(list(cfg.model.dims), [24, 48, 96, 192, 192])
                self.assertEqual(cfg.model.num_res_blocks, base.model.num_res_blocks)
                for section in ('dataset', 'perf', 'ft'):
                    self.assertEqual(cfg[section], base[section])
                changed = {'run_name'}
                reference = base
                if criterion == 'spectral':
                    reference = spectral
                    self.assertEqual(cfg.train.spectral, spectral.train.spectral)
                if criterion == 'unregularized':
                    changed |= {'std_coeff', 'cov_coeff'}
                    self.assertEqual((cfg.train.std_coeff, cfg.train.cov_coeff), (0, 0))
                self.assertEqual({k: v for k, v in cfg.train.items() if k not in changed},
                                 {k: v for k, v in reference.train.items() if k not in changed})
                self.assertEqual(cfg.seed, 42)
                self.assertEqual(cfg.wandb.mode, 'offline')
                self.assertEqual((cfg.wandb.entity, cfg.wandb.project),
                                 ('preventing-collapse', 'experiment'))
                self.assertNotIn('encoder_path', cfg.train)
                self.assertNotIn('predictor_path', cfg.train)
                roots.add(cfg.out_path)
        self.assertEqual(len(roots), 4)
        strong = config('spectral', ['train.spectral.variance_coeff=5.0'])
        self.assertIn('var5.0', strong.train.run_name)
        self.assertNotEqual(strong.out_path, config('spectral').out_path)

    def test_counts_and_full_resolution_shapes(self):
        for criterion, expected in [('reference', (2056304, 801664)),
                                    ('vicreg', (4468392, 1792320))]:
            cfg = (compose(str(ROOT / 'configs/train_activematter_fall26.yaml'))
                   if criterion == 'reference' else config(criterion))
            # Meta tensors exercise the actual modules at full shape without activation storage.
            with torch.device('meta'):
                encoder, predictor, _ = build(cfg)
                embedding = encoder(torch.empty(8, 11, 4, 224, 224))
                prediction = predictor(embedding)
            counts = tuple(sum(p.numel() for p in m.parameters()) for m in (encoder, predictor))
            self.assertEqual(counts, expected)
            self.assertLess(sum(counts), 100_000_000)
            self.assertEqual(tuple(embedding.shape), (8, cfg.model.dims[-1], 14, 14))
            self.assertEqual(prediction.shape, embedding.shape)
            print(f'{criterion}: encoder={counts[0]:,}, predictor={counts[1]:,}, total={sum(counts):,}')

    def test_synthetic_backward_and_component_checkpoint(self):
        torch.manual_seed(42)
        for criterion in CRITERIA:
            with self.subTest(criterion=criterion):
                cfg = config(criterion)
                encoder, predictor, loss = build(cfg)
                # Use the same supplied loss functions selected by Trainer; no replacement math.
                if criterion == 'sigreg':
                    loss = partial(vicreg_loss_bcs, sim_coeff=cfg.train.sim_coeff,
                                   bcs_coeff=cfg.train.bcs_coeff, num_slices=cfg.train.num_slices)
                elif criterion == 'spectral':
                    loss = MultilevelSpectralLoss(sim_coeff=cfg.train.sim_coeff, **dict(cfg.train.spectral))
                context = torch.randn(2, 11, 4, 32, 32, requires_grad=True)
                target = torch.randn_like(context, requires_grad=True)
                prediction = predictor(encoder(context))
                truth = encoder(target)
                self.assertEqual(prediction.shape, truth.shape)
                result = loss(prediction.unsqueeze(2), truth.unsqueeze(2))
                self.assertTrue(all(torch.isfinite(v).all() for v in result.values()))
                if criterion == 'unregularized':
                    torch.testing.assert_close(result['loss'], 2 * torch.nn.functional.mse_loss(prediction, truth))
                result['loss'].backward()
                for tensor in (context, target):
                    self.assertIsNotNone(tensor.grad)
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                for component in (encoder, predictor):
                    for parameter in component.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                checkpoint = io.BytesIO()
                torch.save({'encoder': encoder.state_dict(), 'predictor': predictor.state_dict()}, checkpoint)
                checkpoint.seek(0)
                restored = torch.load(checkpoint, weights_only=True)
                enc2, pred2, _ = build(cfg)
                enc2.load_state_dict(restored['encoder'], strict=True)
                pred2.load_state_dict(restored['predictor'], strict=True)
                with torch.no_grad():
                    torch.testing.assert_close(pred2(enc2(context)), prediction.detach(), rtol=0, atol=0)
                # Composition must serialize without unresolved interpolations.
                self.assertNotIn('${', OmegaConf.to_yaml(cfg, resolve=True))


if __name__ == '__main__':
    unittest.main()
