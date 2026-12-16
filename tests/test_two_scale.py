"""Our criterion (physics_jepa/model.py TwoScaleLoss): VICReg on positions + SIGReg on clip vectors."""
import pytest
import torch

from physics_jepa.model import TwoScaleLoss, vicreg_loss_3d

COEFFS = dict(sim_coeff=2.0, std_coeff=40.0, cov_coeff=2.0)
B, C, T, H, W = 16, 8, 1, 6, 6


def maps(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, T, H, W, generator=g), torch.randn(B, C, T, H, W, generator=g)


def test_clip_coeff_zero_is_vicreg_baseline():
    x, y = maps()
    torch.manual_seed(0)
    base = vicreg_loss_3d(x, y, n_chunks=5, **COEFFS)
    torch.manual_seed(0)
    ours = TwoScaleLoss(clip_coeff=0.0, **COEFFS)(x, y)
    assert torch.allclose(ours['loss'], base['loss'])
    assert 'clip_loss' in ours and 'vicreg_loss' in ours


def test_clip_vector_sizes():
    x, _ = maps()
    assert TwoScaleLoss(clip_stats="mean", **COEFFS).clip_vectors(x).shape == (B, C)
    assert TwoScaleLoss(clip_stats="meanstd", **COEFFS).clip_vectors(x).shape == (B, 2 * C)


def test_catches_clip_collapse_that_vicreg_misses():
    """Every clip is the same map: positions still differ (what VICReg checks), clips do not."""
    g = torch.Generator().manual_seed(1)
    one = torch.randn(1, C, T, H, W, generator=g)
    same = one.repeat(B, 1, 1, 1, 1)
    # clip means ~ N(0, 1), what SIGReg asks for
    diverse = torch.randn(B, C, 1, 1, 1, generator=g) + 0.1 * torch.randn(B, C, T, H, W, generator=g)
    loss = TwoScaleLoss(clip_stats="mean", **COEFFS)
    torch.manual_seed(0)
    collapsed = loss(same, same)
    torch.manual_seed(0)
    healthy = loss(diverse, diverse)
    assert collapsed['clip_loss'] > 3 * healthy['clip_loss']


def test_directions_resample_only_in_training():
    x, y = maps()
    loss = TwoScaleLoss(**COEFFS)
    with torch.no_grad():
        a, b = loss(x, y)['clip_loss'], loss(x, y)['clip_loss']
    assert loss.step == 0 and torch.equal(a, b)
    loss(x, y)
    assert loss.step == 1


def test_gradient_reaches_inputs():
    x, y = maps()
    x.requires_grad_(True)
    TwoScaleLoss(**COEFFS)(x, y)['clip_loss'].backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_unknown_clip_stats_raises():
    with pytest.raises(ValueError):
        TwoScaleLoss(clip_stats="max", **COEFFS)
