"""Dependency-light method-body checks alongside full native integration tests.

AST isolation tests actual edited method bodies with lightweight config/tracker
fixtures; it does not certify Hydra composition, native imports or GPU execution.
"""
import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from preventing_collapse.spectral import MultilevelSpectralLoss

ROOT = Path(__file__).resolve().parents[1]


class Config(dict):
    def __getattr__(self, name): return self[name]


def isolated_namespace():
    ns = {'torch': torch, 'itertools': itertools, '__package__': 'physics_jepa'}
    class TrainerStub:
        def on_step_end(self, epoch, i): self.steps.append((epoch, i))
        def on_train_start(self, *a): return 0
    ns['Trainer'] = TrainerStub
    parsed = ast.parse((ROOT / 'physics_jepa/train_jepa.py').read_text())
    node = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == 'JepaTrainer')
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'native_jepa', 'exec'), ns)
    ns['ResumableJepaTrainer'] = ns['JepaTrainer']
    ns['PerfSettings'] = SimpleNamespace(from_cfg=lambda cfg: SimpleNamespace(is_reference=cfg.perf == 'reference'))
    parsed = ast.parse((ROOT / 'preventing_collapse/spectral_sanity.py').read_text())
    selected = [n for n in parsed.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name != 'main']
    exec(compile(ast.Module(body=selected, type_ignores=[]), 'spectral_sanity', 'exec'), ns)
    return ns


def test_bounded_iteration_retains_original_length_and_validates_limits():
    cls = isolated_namespace()['_BoundedLoader']
    loader = cls(list(range(10)), 3)
    assert len(loader) == 10 and list(loader) == [0, 1, 2] and list(loader) == [0, 1, 2]
    for count in (0, -1, 11, True, 1.5):
        with pytest.raises(ValueError): cls(list(range(10)), count)


def test_sanity_native_prediction_gradients_and_parameter_hooks():
    ns = isolated_namespace()
    trainer = ns['SpectralSanityTrainer'].__new__(ns['SpectralSanityTrainer'])
    trainer.train_cfg = Config(sim_coeff=2)
    trainer._reported_gradients = False
    trainer._gradient_hooks = []
    encoder, predictor = torch.nn.Conv2d(2, 3, 1), torch.nn.Conv2d(3, 3, 1)
    trainer.on_train_start([encoder, predictor], None, None, None, 32)
    ctx = torch.randn(4, 2, 2, 2, requires_grad=True)
    tgt = torch.randn_like(ctx, requires_grad=True)
    pred, result = trainer.pred_fn({'context': ctx, 'target': tgt}, [encoder, predictor], MultilevelSpectralLoss())
    assert pred.shape == (4, 3, 2, 2)
    result['loss'].backward()
    for value in (ctx, tgt, encoder.weight, predictor.weight):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    for hook in trainer._gradient_hooks: hook.remove()
    with pytest.raises(FloatingPointError): ns['require_finite'](torch.tensor(float('nan')))


def test_sanity_epoch_termination_does_not_delegate_to_resume_save():
    ns = isolated_namespace()
    trainer = ns['SpectralSanityTrainer'].__new__(ns['SpectralSanityTrainer'])
    events = []
    trainer.tracker = SimpleNamespace(on_epoch_end=lambda epoch: events.append(epoch))
    with pytest.raises(ns['_FinishedSanity']): trainer.on_epoch_end(0)
    assert events == [0]
    trainer.steps, trainer.sanity_batches = [], 0
    trainer.on_step_end(0, 2)
    assert trainer.steps == [(0, 2)] and trainer.sanity_batches == 1


def test_actual_native_selector_body():
    parsed = ast.parse((ROOT / 'physics_jepa/train.py').read_text())
    trainer_node = next(n for n in parsed.body if isinstance(n, ast.ClassDef) and n.name == 'Trainer')
    method = next(n for n in trainer_node.body if isinstance(n, ast.FunctionDef) and n.name == 'get_model_components')
    baseline = object()
    ns = {'__package__': 'physics_jepa', 'distprint': lambda *a, **k: None,
          'summarize_convs': lambda _: 'synthetic',
          'get_model_and_loss_cnn': lambda *a, **k: (torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), baseline)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'native_selector', 'exec'), ns)
    cfg = Config(model=Config(objective='jepa', dims=[2, 2], num_res_blocks=[1, 1]),
                 dataset=Config(num_frames=4, num_chans=2),
                 train=Config(sim_coeff=2, std_coeff=40, cov_coeff=2, spectral=Config(sample_weight=0)))
    trainer = SimpleNamespace(cfg=cfg, train_cfg=cfg.train, rank='cpu', world_size=1)
    assert ns['get_model_components'](trainer)[1] is baseline
    cfg.model['loss'] = 'multilevel_spectral'
    assert isinstance(ns['get_model_components'](trainer)[1], MultilevelSpectralLoss)
