"""SIGReg options: pooling before the Gaussian test, and scaling the statistic by the batch size."""
import pytest
import torch

from physics_jepa.model import vicreg_loss_bcs


def _maps(b=8, c=16, t=1, h=3, w=3):
    g = torch.Generator().manual_seed(0)
    return torch.randn(b, c, t, h, w, generator=g), torch.randn(b, c, t, h, w, generator=g)


def test_defaults_match_upstream_flatten():
    x, y = _maps()
    a = vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1)
    b = vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, pool="flatten", scale_by_n=False)
    assert torch.allclose(a["loss"], b["loss"])


def test_mean_pool_ignores_layout_within_a_sample():
    x, y = _maps()
    flipped = lambda m: m.flip(-1).flip(-2)  # same per-sample mean, different map
    a = vicreg_loss_bcs(x, y, sim_coeff=0, bcs_coeff=1, pool="mean")
    b = vicreg_loss_bcs(flipped(x), flipped(y), sim_coeff=0, bcs_coeff=1, pool="mean")
    assert torch.allclose(a["bcs_loss"], b["bcs_loss"], atol=1e-5)


def test_scale_by_n_multiplies_by_batch_size():
    x, y = _maps(b=8)
    a = vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, pool="mean")
    b = vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, pool="mean", scale_by_n=True)
    assert torch.allclose(b["bcs_loss"], 8 * a["bcs_loss"])
    assert torch.allclose(b["sim_loss"], a["sim_loss"])


def test_collapse_costs_more_than_gaussian_with_pooling_and_scaling():
    b = 8
    zero = torch.zeros(b, 16, 1, 3, 3)
    collapsed = vicreg_loss_bcs(zero, zero, sim_coeff=1, bcs_coeff=1, pool="mean", scale_by_n=True)["loss"]
    g = torch.Generator().manual_seed(1)
    gauss = torch.randn(b, 16, 1, 1, 1, generator=g).expand(b, 16, 1, 3, 3)  # per-sample mean ~ N(0, 1)
    healthy = vicreg_loss_bcs(gauss, gauss, sim_coeff=1, bcs_coeff=1, pool="mean", scale_by_n=True)["loss"]
    assert collapsed > healthy + 0.5  # ~3.27 vs ~1.0


def test_unknown_pool_raises():
    x, y = _maps()
    with pytest.raises(ValueError):
        vicreg_loss_bcs(x, y, sim_coeff=1, bcs_coeff=1, pool="max")
