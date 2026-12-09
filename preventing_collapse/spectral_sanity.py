"""Bounded native spectral check; same trainer, no resume checkpoint for partial epochs.

Run inside an owner-allocated GPU job in the existing environment. No submission,
installation or dataset download is performed here.
"""
import argparse
import itertools
from pathlib import Path
import time

import torch
from omegaconf import OmegaConf

from .perf import PerfSettings
from .train import (ResumableJepaTrainer, check_dataset, check_wandb_login,
                    check_writable, compose, seed_everything)


class _FinishedSanity(Exception):
    pass


class _BoundedLoader:
    """Bound iteration, retaining the real epoch length for native LR scheduling."""
    def __init__(self, loader, count):
        if not isinstance(count, int) or isinstance(count, bool) or count < 1 or count > len(loader):
            raise ValueError('Sanity batch count must be positive and fit within the loader')
        self.loader, self.count = loader, count

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.count)

    def __getattr__(self, name):
        return getattr(self.loader, name)


def validate_config(cfg):
    if cfg.model.get('loss') != 'multilevel_spectral' or cfg.model.objective != 'jepa':
        raise ValueError('Sanity requires the multilevel_spectral JEPA objective')
    if not PerfSettings.from_cfg(cfg).is_reference:
        raise ValueError('Initial spectral sanity supports perf=reference only')
    if cfg.train.get('start_step', 0) != 0 or cfg.train.get('steps') is not None:
        raise ValueError('Sanity uses explicit batch limits; omit start_step and train.steps')
    if any(cfg.train.get(k) is not None for k in ('encoder_path', 'predictor_path')):
        raise ValueError('Sanity initializes from scratch; omit warm-start weights')
    if cfg.train.num_epochs < 1 or cfg.train.get('save_every_steps') is not None:
        raise ValueError('Sanity needs a positive horizon and no step weight checkpoints')
    if cfg.train.get('val_steps') is not None:
        raise ValueError('Use --val-batches instead of train.val_steps')
    if cfg.train.get('distributed', False):
        raise ValueError('Sanity supports one GPU only')


def require_finite(tensor):
    if not torch.isfinite(tensor).all():
        raise FloatingPointError('Nonfinite native spectral sanity value/gradient')
    return tensor


class SpectralSanityTrainer(ResumableJepaTrainer):
    def __init__(self, cfg, train_batches=34, val_batches=2):
        validate_config(cfg)
        if cfg.train.get('resume_save_every_steps') is not None:
            raise ValueError('Sanity must disable mid-epoch recovery writes')
        super().__init__(cfg)  # Same native model/data/tracker setup; no resume path.
        if self.world_size != 1:
            raise ValueError('Sanity supports one GPU only')
        self.train_loader = _BoundedLoader(self.train_loader, train_batches)
        self.val_loader = _BoundedLoader(self.val_loader, val_batches)
        self.sanity_batches = 0
        self._reported_gradients = False
        self._gradient_hooks = []

    def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        start = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        for component in model_components:
            for parameter in component.parameters():
                if parameter.requires_grad:
                    self._gradient_hooks.append(parameter.register_hook(require_finite))
        return start

    def pred_fn(self, batch, model_components, loss_fn):
        pred, result = super().pred_fn(batch, model_components, loss_fn)
        for value in result.values():
            require_finite(value)
        if pred.requires_grad and not self._reported_gradients:
            reference = torch.autograd.grad(self.train_cfg.sim_coeff * result['prediction'], pred,
                                            retain_graph=True)[0].flatten()
            for name, value in result.items():
                if name != 'prediction' and not name.endswith('_weighted'):
                    continue
                grad = torch.autograd.grad(value, pred, retain_graph=True)[0].flatten()
                require_finite(grad)
                cosine = torch.nn.functional.cosine_similarity(grad, reference, dim=0)
                print(f'sanity prediction-map gradient {name}: norm={grad.norm().item():.6g}, '
                      f'prediction_cosine={cosine.item():.6g}', flush=True)
            self._reported_gradients = True
        return pred, result

    def on_step_end(self, epoch, i):
        super().on_step_end(epoch, i)
        self.sanity_batches += 1

    def on_epoch_end(self, epoch):
        # A truncated epoch must not be written as a completed epoch in last.pt.
        # Native component checkpoints also skip epoch zero by their existing rule.
        self.tracker.on_epoch_end(epoch)
        raise _FinishedSanity()

    def train(self):
        try:
            super().train()
        except _FinishedSanity:
            print(f'Bounded native spectral sanity finished: {self.sanity_batches} training batches; '
                  'no resumable checkpoint written for this partial epoch', flush=True)
        finally:
            for hook in self._gradient_hooks:
                hook.remove()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('overrides', nargs='*')
    parser.add_argument('--train-batches', type=int, default=34)
    parser.add_argument('--val-batches', type=int, default=2)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_intermixed_args(argv)
    cfg = compose(str(args.config), args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    validate_config(cfg)
    # Operational overrides only: retain original architecture and schedule horizon.
    cfg.train.resume_save_every_steps = None
    cfg.train.run_name = str(cfg.train.run_name) + '-sanity'
    check_writable(cfg.out_path)
    check_dataset(cfg)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required; run this check in an allocated GPU job')
    check_wandb_login(cfg)
    if cfg.get('seed') is not None:
        seed_everything(int(cfg.seed))
    trainer = SpectralSanityTrainer(cfg, args.train_batches, args.val_batches)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    print(f'Sanity train+validation seconds={time.perf_counter()-started:.3f}; '
          f'peak CUDA bytes={torch.cuda.max_memory_allocated()}', flush=True)


if __name__ == '__main__':
    main()
