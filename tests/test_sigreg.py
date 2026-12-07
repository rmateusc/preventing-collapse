"""SIGReg (BCS) projection directions: resampled every training step, fixed during validation."""
import torch

from physics_jepa.model import BCS, vicreg_loss_bcs


def _views(n=64, d=32):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, d, generator=g), torch.randn(n, d, generator=g)


def test_directions_change_between_training_steps():
    x, y = _views()
    bcs = BCS(num_slices=16)
    a, b = bcs(x, y), bcs(x, y)  # same inputs, so a difference can only come from new directions
    assert bcs.step == 2
    assert not torch.allclose(a, b)


def test_validation_does_not_advance_step():
    x, y = _views()
    bcs = BCS(num_slices=16)
    with torch.no_grad():
        a, b = bcs(x, y), bcs(x, y)
    assert bcs.step == 0
    assert torch.allclose(a, b)


def test_same_step_and_seed_reproduce_the_loss():
    x, y = _views()
    a = BCS(num_slices=16, seed=3)
    b = BCS(num_slices=16, seed=3)
    a.step = b.step = 7  # what a resume restores
    assert torch.allclose(a(x, y), b(x, y))
    assert not torch.allclose(BCS(num_slices=16, seed=4)(x, y), BCS(num_slices=16, seed=3)(x, y))


def test_resample_false_keeps_fixed_directions():
    x, y = _views()
    bcs = BCS(num_slices=16, resample=False)
    a, b = bcs(x, y), bcs(x, y)
    assert bcs.step == 0
    assert torch.allclose(a, b)


def test_loss_fn_uses_the_persistent_bcs():
    x, y = (v.reshape(4, 8, 1, 2, 2) for v in _views(n=4, d=32))  # b c t h w
    bcs = BCS(num_slices=16)
    vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, bcs=bcs)
    vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, bcs=bcs)
    assert bcs.step == 2
