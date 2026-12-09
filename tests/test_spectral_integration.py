"""Real shared-framework integration checks, CPU only in the existing project env."""
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from physics_jepa import train as native
from physics_jepa.model import vicreg_loss_3d, vicreg_loss_bcs
from physics_jepa.utils.hydra import compose
from preventing_collapse.perf import PerfSettings
from preventing_collapse.spectral import MultilevelSpectralLoss
from preventing_collapse.spectral_sanity import (SpectralSanityTrainer, _BoundedLoader,
                                                _FinishedSanity, validate_config)

ROOT = Path(__file__).resolve().parents[1]


def composed(monkeypatch):
    monkeypatch.setenv('USER', 'synthetic')
    return compose(str(ROOT / 'configs/train_activematter_spectral.yaml'))


def test_config_inherits_reference_scientific_settings(monkeypatch):
    cfg = composed(monkeypatch)
    base = compose(str(ROOT / 'configs/train_activematter_fall26.yaml'))
    assert cfg.seed == 42 and cfg.model.loss == 'multilevel_spectral'
    assert PerfSettings.from_cfg(cfg).is_reference
    for section in ('dataset', 'ft', 'wandb', 'perf'):
        assert cfg[section] == base[section]
    for key in ('dims', 'num_res_blocks', 'objective', 'name'):
        assert cfg.model[key] == base.model[key]
    changed = {'run_name', 'resume_save_every_steps', 'spectral'}
    assert {k: v for k, v in cfg.train.items() if k not in changed} == {
        k: v for k, v in base.train.items() if k not in changed}
    assert cfg.train.resume_save_every_steps is None
    validate_config(cfg)


@pytest.mark.parametrize('mode', [None, 'gaussian_matching', 'multilevel_spectral'])
def test_native_selector_retains_default_and_gaussian(monkeypatch, mode):
    cfg = composed(monkeypatch)
    if mode is None:
        del cfg.model.loss
    else:
        cfg.model.loss = mode
    trainer = native.Trainer.__new__(native.Trainer)
    trainer.cfg, trainer.train_cfg = cfg, cfg.train
    trainer.rank, trainer.world_size = 'cpu', 1
    def factory(*a, **k):
        from functools import partial
        return torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), partial(vicreg_loss_3d, **{
            key: k[key] for key in ('sim_coeff', 'std_coeff', 'cov_coeff')})
    monkeypatch.setattr(native, 'get_model_and_loss_cnn', factory)
    monkeypatch.setattr(native, 'summarize_convs', lambda _: 'synthetic')
    _, loss = trainer.get_model_components()
    if mode == 'multilevel_spectral':
        assert isinstance(loss, MultilevelSpectralLoss)
    else:
        assert loss.func is (vicreg_loss_bcs if mode else vicreg_loss_3d)


def test_sanity_bounds_preserve_schedule_and_no_epoch_checkpoint(monkeypatch):
    cfg = composed(monkeypatch)
    trainer = SpectralSanityTrainer.__new__(SpectralSanityTrainer)
    events = []
    trainer.tracker = type('Tracker', (), {'on_epoch_end': lambda _, epoch: events.append(epoch)})()
    with pytest.raises(_FinishedSanity):
        trainer.on_epoch_end(0)
    assert events == [0]
    loader = _BoundedLoader(list(range(10)), 3)
    assert len(loader) == 10 and list(loader) == [0, 1, 2]
    with pytest.raises(ValueError): _BoundedLoader([1], 2)
    cfg.perf.amp = 'bf16'
    with pytest.raises(ValueError, match='reference'): validate_config(cfg)


def test_native_gradient_branches_with_shared_perf_and_sanity(monkeypatch):
    trainer = SpectralSanityTrainer.__new__(SpectralSanityTrainer)
    cfg = composed(monkeypatch)
    trainer.cfg, trainer.train_cfg = cfg, cfg.train
    trainer.perf = PerfSettings()
    trainer._reported_gradients = False
    encoder, predictor = torch.nn.Conv2d(2, 3, 1), torch.nn.Conv2d(3, 3, 1)
    ctx = torch.randn(4, 2, 2, 2, requires_grad=True)
    tgt = torch.randn_like(ctx, requires_grad=True)
    _, result = trainer.pred_fn({'context': ctx, 'target': tgt}, [encoder, predictor], MultilevelSpectralLoss())
    result['loss'].backward()
    for value in (ctx, tgt, encoder.weight, predictor.weight):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    assert trainer._reported_gradients


@pytest.mark.parametrize('change', ['train.steps=2', 'train.start_step=1', 'train.val_steps=2',
                                    'train.encoder_path=weights.pt', 'train.save_every_steps=1'])
def test_sanity_rejects_conflicting_controls(monkeypatch, change):
    cfg = composed(monkeypatch)
    OmegaConf.set_struct(cfg, False)
    key, value = change.split('=')
    OmegaConf.update(cfg, key, int(value) if value.isdigit() else value)
    with pytest.raises(ValueError): validate_config(cfg)
