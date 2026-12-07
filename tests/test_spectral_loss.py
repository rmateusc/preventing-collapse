"""Synthetic objective checks; no project data or GPU execution."""
import pytest
import torch

from preventing_collapse.spectral import MultilevelSpectralLoss


@pytest.mark.parametrize('scale', [0., 1e-10, 1e-5, 1.])
def test_constant_and_near_constant_gradients(scale):
    torch.manual_seed(91)
    loss = MultilevelSpectralLoss()
    x = (torch.randn(8, 4, 1, 2, 2, dtype=torch.float64) * scale).requires_grad_()
    result = loss(x, x)
    result['loss'].backward()
    assert all(torch.isfinite(v) for v in result.values())
    assert torch.isfinite(x.grad).all()
    if scale == 0:
        assert result['channel_variance'] == 1
        assert x.grad.abs().sum() == 0
        assert result['channel_effective_rank'] == 0


@pytest.mark.parametrize('level', ['sample', 'channel'])
def test_covariance_and_gram_agreement(level):
    torch.manual_seed(92)
    z = torch.randn(5, 3, 1, 2, 2, dtype=torch.float64)
    m, q, rank = MultilevelSpectralLoss.covariance(z, level)
    a = z.flatten(1) if level == 'sample' else z.movedim(1, -1).reshape(-1, 3)
    x = a - a.mean(0)
    covariance = x.T @ x / (len(x)-1)
    torch.testing.assert_close(q, covariance.trace()/a.shape[1])
    expected = torch.linalg.eigvalsh(covariance / a.shape[1] if level == 'sample' else covariance)
    torch.testing.assert_close(torch.linalg.eigvalsh(m)[-rank:], expected[-rank:])


def test_isotropy_rank_one_scaling_and_repeated_eigenvalues():
    loss = MultilevelSpectralLoss()
    a = torch.cat([torch.eye(4), -torch.eye(4)], dim=0).double()
    z = a.reshape(8, 4, 1, 1, 1).requires_grad_()
    isotropic = loss.penalties(z, 'channel')
    assert isotropic['spectral'].item() == pytest.approx(0, abs=1e-12)
    rank_one = z.detach().clone()
    rank_one[:, 1:] = 0
    rank_one.requires_grad_()
    one = loss.penalties(rank_one, 'channel')
    assert one['spectral'] > .99
    one['spectral'].backward()
    assert torch.isfinite(rank_one.grad).all()
    larger = loss.penalties(rank_one*2, 'channel')
    assert one['spectral'].item() == pytest.approx(larger['spectral'].item(), abs=1e-4)
    assert larger['variance'] < one['variance']
    assert loss.penalties(rank_one*1e-10, 'channel')['spectral'] < 1e-20
    (isotropic['variance']+isotropic['spectral']).backward()
    assert torch.isfinite(z.grad).all()


def test_rank_deficient_sample_and_gradcheck():
    torch.manual_seed(93)
    loss = MultilevelSpectralLoss()
    x = torch.randn(3, 2, 1, 1, 1, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: loss(z, z*.9)['loss'], x)
    x = torch.randn(2, 8, 1, 1, 1, requires_grad=True)
    loss(x, x)['loss'].backward()
    assert torch.isfinite(x.grad).all()
    assert loss.penalties(x, 'sample')['spectral'] == 0


@pytest.mark.parametrize('v,s', [(1, 0), (0, 1), (1, 1), (0, 0)])
def test_coefficient_isolation(v, s):
    x, y = torch.randn(4, 3, 1, 2, 2), torch.randn(4, 3, 1, 2, 2)
    result = MultilevelSpectralLoss(variance_coeff=v, spectral_coeff=s, sample_weight=0)(x, y)
    expected = 2*(x-y).square().mean()
    if v or s:
        expected += v*result['channel_variance'] + s*result['channel_spectral']
    torch.testing.assert_close(result['loss'], expected)
    assert not result['sample_variance'].requires_grad
    assert result['sample_variance_weighted'] == 0
    assert result['sample_spectral_weighted'] == 0


def test_disabled_levels_do_not_construct_covariance():
    x = torch.randn(1, 3, 1, 1, 1, requires_grad=True)
    loss = MultilevelSpectralLoss(channel_weight=0, sample_weight=0)
    loss.calls = 1  # Non-reporting calls still skip disabled covariance entirely.
    result = loss(x, x)
    assert set(result) == {'prediction', 'loss'}
    result['loss'].backward()
    assert torch.isfinite(x.grad).all()


def test_autocast_and_original_feature_covariance_trace():
    x = torch.randn(4, 3, 1, 2, 2, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = MultilevelSpectralLoss()(x, x)
    assert result['loss'].dtype == torch.float32
    result['loss'].backward()
    assert torch.isfinite(x.grad).all()
    covariance = torch.cov(x.detach().flatten(1).T)
    torch.testing.assert_close(result['sample_trace'], covariance.trace())
    torch.testing.assert_close(result['sample_mean_variance'], covariance.trace()/12)


@pytest.mark.parametrize('kwargs', [dict(variance_target=0), dict(epsilon_relative=0),
    dict(sample_weight=-1), dict(spectral_coeff=float('nan')), dict(diagnostic_interval=0)])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        MultilevelSpectralLoss(**kwargs)


def test_diagnostics_interval_state_and_insufficient_observations():
    loss = MultilevelSpectralLoss(diagnostic_interval=2)
    x = torch.randn(3, 2, 1, 1, 1)
    assert 'sample_trace' in loss(x, x)
    state = loss.state_dict()
    assert 'sample_trace' not in loss(x, x)
    loss.load_state_dict(state)
    assert 'sample_trace' not in loss(x, x)
    with pytest.raises(ValueError):
        loss(x[:1], x[:1])
