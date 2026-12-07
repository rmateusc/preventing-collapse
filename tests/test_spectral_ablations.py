"""Synthetic ablation math and backward checks, with the full objective pinned to its source."""
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import torch

from preventing_collapse.spectral import MultilevelSpectralLoss

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [dict(sample_weight=0), dict(spectral_coeff=0), dict(variance_coeff=0)]


def tensors(dtype=torch.float64):
    g = torch.Generator().manual_seed(143)
    return [torch.randn(5, 4, 1, 2, 2, generator=g, dtype=dtype, requires_grad=True) for _ in range(2)]


@pytest.mark.parametrize('settings', VARIANTS)
def test_total_and_gradients_equal_only_the_enabled_components(settings):
    loss = MultilevelSpectralLoss(**settings)
    x, y = tensors()
    out = loss(x, y)
    expected = 2*(x-y).square().mean()
    for level, weight in [('channel', loss.channel_weight), ('sample', loss.sample_weight)]:
        for name, coefficient in [('variance', loss.variance_coeff), ('spectral', loss.spectral_coeff)]:
            if weight and coefficient:
                raw = sum(loss.penalties(z, level)[name] for z in (x, y))/2
                expected = expected + coefficient*weight*raw
            else:
                weighted = out[f'{level}_{name}_weighted']
                assert weighted == 0 and not weighted.requires_grad
    torch.testing.assert_close(out['loss'], expected, rtol=0, atol=0)
    actual_grad = torch.autograd.grad(out['loss'], (x, y), retain_graph=True)
    expected_grad = torch.autograd.grad(expected, (x, y))
    for actual, ref in zip(actual_grad, expected_grad):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('component', ['variance', 'spectral'])
@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_disabled_nonfinite_component_is_excluded_from_backward(component, bad):
    loss = MultilevelSpectralLoss(**{component+'_coeff': 0})
    reference = MultilevelSpectralLoss(**{component+'_coeff': 0})
    x, y = tensors()
    original = loss.penalties
    def corrupt(z, level, diagnostics=False):
        result = original(z, level, diagnostics)
        result[component] = z.sum()*bad
        return result
    with patch.object(loss, 'penalties', side_effect=corrupt):
        result = loss(x, y)
    ref = reference(x, y)
    assert torch.isfinite(result['loss'])
    torch.testing.assert_close(result['loss'], ref['loss'])
    grads = torch.autograd.grad(result['loss'], (x, y), retain_graph=True)
    expected = torch.autograd.grad(ref['loss'], (x, y))
    for a, b in zip(grads, expected):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)
    for level in ('sample', 'channel'):
        assert result[f'{level}_{component}_weighted'] == 0
        assert not result[f'{level}_{component}'].requires_grad


def test_channel_only_retains_detached_sample_diagnostics_at_interval():
    x, y = tensors()
    loss = MultilevelSpectralLoss(sample_weight=0, diagnostic_interval=2)
    first = loss(x, y)
    for key in ('trace', 'mean_variance', 'effective_rank', 'variance', 'spectral'):
        value = first['sample_'+key]
        assert torch.isfinite(value) and not value.requires_grad
    assert first['sample_trace'] > 0
    assert first['sample_variance_weighted'] == first['sample_spectral_weighted'] == 0
    original = loss.penalties
    def enabled_only(z, level, diagnostics=False):
        assert level == 'channel'
        return original(z, level, diagnostics)
    with patch.object(loss, 'penalties', side_effect=enabled_only):
        second = loss(x, y)
    assert 'sample_trace' not in second
    assert 'sample_trace' in loss(x, y)


def test_diagnostic_only_eigensolver_failure_does_not_break_objective():
    x, y = tensors()
    loss = MultilevelSpectralLoss(sample_weight=0)
    original = loss.penalties
    def failure(z, level, diagnostics=False):
        if level == 'sample': raise torch.linalg.LinAlgError('synthetic eigensolver failure')
        return original(z, level, diagnostics)
    with patch.object(loss, 'penalties', side_effect=failure):
        result = loss(x, y)
    assert result['sample_diagnostics_unavailable'] == 1
    assert 'sample_trace' not in result
    assert torch.isfinite(result['loss'])
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(result['loss'], (x, y)))


@pytest.mark.parametrize('settings', VARIANTS)
@pytest.mark.parametrize('scale', [0., 1e-10, 1.])
def test_ablation_stability_at_collapse_and_nonconstant_inputs(settings, scale):
    x, y = tensors()
    x, y = [(z.detach()*scale).requires_grad_() for z in (x, y)]
    result = MultilevelSpectralLoss(**settings)(x, y)
    assert all(torch.isfinite(v) for v in result.values())
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(result['loss'], (x, y)))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_full_objective_and_gradients_are_bitwise_unchanged(dtype):
    source = subprocess.check_output(['git', 'show', '8d32fc2:preventing_collapse/spectral.py'], cwd=ROOT, text=True)
    ns = {}
    exec(compile(source, 'spectral_reference_8d32fc2', 'exec'), ns)
    old = ns['MultilevelSpectralLoss']()
    new = MultilevelSpectralLoss()
    for _ in range(2):  # Report and ordinary calls.
        x, y = tensors(dtype)
        original, actual = old(x, y), new(x, y)
        assert original.keys() == actual.keys()
        for key in original:
            torch.testing.assert_close(actual[key], original[key], rtol=0, atol=0)
        a = torch.autograd.grad(actual['loss'], (x, y), retain_graph=True)
        b = torch.autograd.grad(original['loss'], (x, y))
        for x_grad, y_grad in zip(a, b):
            torch.testing.assert_close(x_grad, y_grad, rtol=0, atol=0)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_disabled_level_raw_nonfinite_values_cannot_enter_objective(bad):
    x, y = tensors()
    loss = MultilevelSpectralLoss(sample_weight=0)
    original = loss.penalties
    def corrupt(z, level, diagnostics=False):
        result = original(z, level, diagnostics)
        if level == 'sample':
            result['variance'] = z.sum()*bad
            result['spectral'] = z.sum()*bad
        return result
    with patch.object(loss, 'penalties', side_effect=corrupt):
        result = loss(x, y)
    assert torch.isfinite(result['loss'])
    assert not result['sample_variance'].requires_grad
    assert result['sample_variance_weighted'] == result['sample_spectral_weighted'] == 0
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(result['loss'], (x, y)))


def test_unavailable_disabled_diagnostics_do_not_break_prediction_only():
    x = torch.ones(1, 3, 1, 1, 1, requires_grad=True)
    result = MultilevelSpectralLoss(channel_weight=0, sample_weight=0)(x, x*2)
    assert result['sample_diagnostics_unavailable'] == 1
    assert result['channel_diagnostics_unavailable'] == 1
    torch.testing.assert_close(result['loss'], 2*(x-x*2).square().mean())
    assert torch.isfinite(torch.autograd.grad(result['loss'],x)[0]).all()


def test_all_zero_weights_preserve_prediction_only_for_other_shapes():
    x = torch.randn(3, 4, requires_grad=True)
    y = torch.randn_like(x)
    result = MultilevelSpectralLoss(channel_weight=0, sample_weight=0)(x, y)
    torch.testing.assert_close(result['loss'], 2*(x-y).square().mean())
    assert result['sample_diagnostics_unavailable'] == result['channel_diagnostics_unavailable'] == 1
    assert torch.isfinite(torch.autograd.grad(result['loss'], x)[0]).all()
