"""Tests for preventing_collapse/lie_aug.py on synthetic periodic fields (no data needed).

The physics checks use exact spectral derivatives on a 2*pi-periodic grid:
  * a divergence-free velocity must stay divergence-free after every symmetry,
  * the strain rate of the transformed velocity must equal the transformed strain rate
    (the tensor rule A T A^T agrees with the vector rule A v and the point map),
and a deliberately wrong transform (rotating the grid without turning the vectors) must fail them.
"""
import itertools

import pytest
import torch

from preventing_collapse.lie_aug import D4, LieSymmetryAugment, Transform, apply, field_layout

N, T = 32, 3
LAYOUT, C = field_layout([(), (2,), (2, 2)])  # concentration, velocity, tensor: 7 channels


def deriv(f, axis):
    """Spectral derivative of a 2*pi-periodic field along spatial axis -2 (x) or -1 (y)."""
    k = torch.fft.fftfreq(f.shape[axis], d=1.0 / f.shape[axis])
    shape = [1] * f.ndim
    shape[axis] = -1
    F = torch.fft.fft(f.to(torch.complex128), dim=axis)
    return torch.fft.ifft(1j * k.reshape(shape) * F, dim=axis).real


def smooth_field(seed, modes=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(N, dtype=torch.float64) * 2 * torch.pi / N
    X, Y = torch.meshgrid(x, x, indexing="ij")
    out = torch.zeros(T, N, N, dtype=torch.float64)
    for t in range(T):
        for a, b in itertools.product(range(modes), repeat=2):
            c1, c2 = torch.randn(2, generator=g, dtype=torch.float64)
            out[t] += c1 * torch.cos(a * X + b * Y) + c2 * torch.sin(a * X - b * Y)
    return out


def sample():
    """(C, T, N, N): scalar, divergence-free velocity from a stream function, its strain rate."""
    psi = smooth_field(0)
    ux, uy = deriv(psi, -1), -deriv(psi, -2)
    E = strain(ux, uy)
    c = smooth_field(1)
    return torch.cat([c[None], ux[None], uy[None], E], 0)


def strain(ux, uy):
    exy = 0.5 * (deriv(ux, -1) + deriv(uy, -2))
    return torch.stack([deriv(ux, -2), exy, exy, deriv(uy, -1)])


def div(x):
    return deriv(x[1], -2) + deriv(x[2], -1)


ALL = [Transform(k, s) for k in range(8) for s in [(0, 0), (5, 11)]]


def test_sample_is_physical():
    x = sample()
    assert div(x).abs().max() < 1e-9
    assert (strain(x[1], x[2]) - x[3:7]).abs().max() < 1e-9


@pytest.mark.parametrize("g", ALL)
def test_divergence_free_is_preserved(g):
    assert div(apply(sample(), g, LAYOUT)).abs().max() < 1e-9


@pytest.mark.parametrize("g", ALL)
def test_tensor_rule_matches_vector_rule(g):
    y = apply(sample(), g, LAYOUT)
    assert (strain(y[1], y[2]) - y[3:7]).abs().max() < 1e-9


def test_wrong_transform_is_caught():
    """Rotating every channel as if it were a scalar breaks the physics, so the checks have teeth."""
    scalar_layout = [(c, ()) for c in range(C)]
    y = apply(sample(), Transform(1), scalar_layout)
    assert div(y).abs().max() > 1e-3


def test_group_structure():
    x = sample()
    r = Transform(1)
    y = x
    for _ in range(4):
        y = apply(y, r, LAYOUT)
    assert torch.allclose(y, x)
    for k in range(4, 8):  # reflections are their own inverse
        assert torch.allclose(apply(apply(x, Transform(k), LAYOUT), Transform(k), LAYOUT), x)


def test_identity_and_shift():
    x = sample()
    assert torch.equal(apply(x, Transform(), LAYOUT), x)
    y = apply(x, Transform(0, (3, 4)), LAYOUT)
    assert torch.equal(y[..., 3, 4], x[..., 0, 0])


def test_concentration_values_are_only_moved():
    x = sample()
    y = apply(x, Transform(6, (2, 7)), LAYOUT)
    assert torch.allclose(y[0].flatten().sort().values, x[0].flatten().sort().values)  # same values, new places


def test_pairing_same_and_independent():
    torch.manual_seed(0)
    x = sample().float()
    same = LieSymmetryAugment([(), (2,), (2, 2)], pairing="same")
    for _ in range(10):
        a, b = same(x, x.clone())
        assert torch.equal(a, b)
    indep = LieSymmetryAugment([(), (2,), (2, 2)], pairing="independent")
    assert any(not torch.equal(*indep(x, x.clone())) for _ in range(10))


def test_p_zero_is_identity_and_shapes_kept():
    x = sample().float()
    aug = LieSymmetryAugment([(), (2,), (2, 2)], p=0.0)
    a, b = aug(x, x)
    assert torch.equal(a, x) and torch.equal(b, x)
    a, _ = LieSymmetryAugment([(), (2,), (2, 2)])(x, x)
    assert a.shape == x.shape and a.dtype == x.dtype


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        field_layout([(3,)])
    with pytest.raises(ValueError):
        LieSymmetryAugment([()], pairing="bogus")
    with pytest.raises(ValueError):
        apply(torch.zeros(1, 1, 4, 5), Transform(1), [(0, ())])
    with pytest.raises(ValueError):
        LieSymmetryAugment([(), (2,)])(torch.zeros(7, 1, 4, 4), torch.zeros(7, 1, 4, 4))


def test_active_matter_layout():
    layout, c = field_layout([(), (2,), (2, 2), (2, 2)])
    assert c == 11 and layout == [(0, ()), (1, (2,)), (3, (2, 2)), (7, (2, 2))]
    assert len(D4) == 8
