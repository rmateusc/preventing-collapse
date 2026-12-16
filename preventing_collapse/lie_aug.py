"""Lie point symmetry augmentation for 2D periodic fields.

Follows "Self-Supervised Learning with Lie Symmetries for Partial Differential Equations"
(Mialon et al., NeurIPS 2023, arXiv 2307.05432): augmentations are exact symmetries of the
governing equations, so every transformed sample is still a valid solution, and none of them
changes the physical parameters (alpha, zeta) the representation is later probed for.

Symmetries implemented, for fields on a square periodic grid:
  * periodic translations in x and y (the paper's space translations, exact on a periodic box)
  * the 8 rotations/reflections of the square (dihedral group D4). These are the rotations that map
    a square periodic box to itself; the paper's continuous small-angle rotations do not.

Fields are transformed according to their type, as a symmetry acts on (x, u) and not only on x:
  scalar s(p)  ->  s(A^-1 p)
  vector v(p)  ->  A v(A^-1 p)
  tensor T(p)  ->  A T(A^-1 p) A^T
A plain rot90 of every channel is NOT a symmetry: it moves the arrows' positions without turning
the arrows.

Not implemented (see the paper's criteria): scaling changes the physical parameters; Galilean
boosts change the mean flow, which the simulations keep at zero.

Data layout: tensors (C, T, X, Y), i.e. channels, frames, then the two spatial axes. Vector
components are ordered (x, y) and 2x2 tensors are flattened row-major (xx, xy, yx, yy), with x the
first spatial axis (The Well's convention). scripts/check_lie_aug_data.py checks this on real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

# The 8 elements of D4 as integer 2x2 matrices (rows), all orthogonal, so A^-1 = A^T.
D4 = (
    ((1, 0), (0, 1)),     # identity
    ((0, -1), (1, 0)),    # rotate 90
    ((-1, 0), (0, -1)),   # rotate 180
    ((0, 1), (-1, 0)),    # rotate 270
    ((-1, 0), (0, 1)),    # mirror x
    ((1, 0), (0, -1)),    # mirror y
    ((0, 1), (1, 0)),     # mirror across the diagonal x = y
    ((0, -1), (-1, 0)),   # mirror across the anti-diagonal
)

PAIRINGS = ("same", "independent")


@dataclass(frozen=True)
class Transform:
    """One group element: first the point map p -> A p (a D4 element), then a shift."""
    d4: int = 0
    shift: tuple[int, int] = (0, 0)


def field_layout(comp_shapes):
    """[(first_channel, comp_shape), ...] from the dataset's per-field component shapes."""
    layout, c = [], 0
    for comp in comp_shapes:
        comp = tuple(int(s) for s in comp)
        if comp not in ((), (2,), (2, 2)):
            raise ValueError(f"Lie augmentation supports scalar, 2-vector and 2x2-tensor fields, got {comp}")
        layout.append((c, comp))
        c += 1 if comp == () else (2 if comp == (2,) else 4)
    return layout, c


def apply(x: torch.Tensor, g: Transform, layout) -> torch.Tensor:
    """Apply one symmetry to x of shape (C, T, X, Y), returning a new tensor."""
    if x.shape[-1] != x.shape[-2]:
        raise ValueError(f"D4 needs a square grid, got {tuple(x.shape[-2:])}")
    n = x.shape[-1]
    A = torch.tensor(D4[g.d4], dtype=torch.long)
    if g.d4 != 0:
        # out(p) = M f(A^T p): gather every grid point from its source, indices mod n (periodic).
        i = torch.arange(n)
        I, J = torch.meshgrid(i, i, indexing="ij")
        At = A.T
        src_i = (At[0, 0] * I + At[0, 1] * J) % n
        src_j = (At[1, 0] * I + At[1, 1] * J) % n
        x = x[..., src_i, src_j]
        Af = A.to(x.dtype)
        out = x.clone()
        for c, comp in layout:
            if comp == (2,):
                out[c:c + 2] = torch.einsum("ab,b...->a...", Af, x[c:c + 2])
            elif comp == (2, 2):
                T = x[c:c + 4].reshape(2, 2, *x.shape[1:])
                out[c:c + 4] = torch.einsum("ak,kl...,bl->ab...", Af, T, Af).reshape(4, *x.shape[1:])
        x = out
    if g.shift != (0, 0):
        x = torch.roll(x, shifts=g.shift, dims=(-2, -1))
    return x


class LieSymmetryAugment:
    """Random symmetry for a (context, target) pair, drawn fresh for every call.

    pairing="same": context and target get the same transform, so the target is still the future
    of the (transformed) context. pairing="independent": each gets its own transform, the paper's
    two independently augmented views.
    """

    def __init__(self, comp_shapes, shifts=True, d4=True, pairing="same", p=1.0):
        if pairing not in PAIRINGS:
            raise ValueError(f"pairing must be one of {PAIRINGS}, got {pairing!r}")
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.layout, self.channels = field_layout(comp_shapes)
        self.shifts, self.d4, self.pairing, self.p = bool(shifts), bool(d4), pairing, float(p)

    def sample(self, n: int) -> Transform:
        if torch.rand(()) >= self.p:
            return Transform()
        k = int(torch.randint(len(D4), ())) if self.d4 else 0
        s = tuple(int(v) for v in torch.randint(n, (2,))) if self.shifts else (0, 0)
        return Transform(k, s)

    def __call__(self, ctx: torch.Tensor, tgt: torch.Tensor):
        if ctx.shape[0] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {ctx.shape[0]}")
        g = self.sample(ctx.shape[-1])
        h = g if self.pairing == "same" else self.sample(tgt.shape[-1])
        return apply(ctx, g, self.layout), apply(tgt, h, self.layout)

    def __repr__(self):
        return (f"LieSymmetryAugment(shifts={self.shifts}, d4={self.d4}, pairing={self.pairing!r}, "
                f"p={self.p}, channels={self.channels})")


def check_periodic(h5_path) -> None:
    """Refuse to augment if a data file says its boundaries are not periodic.

    The Well stores boundary conditions under the HDF5 group "boundary_conditions", one subgroup per
    condition with a "bc_type" attribute. Translations and D4 are only exact symmetries on a
    periodic box.
    """
    import warnings

    import h5py

    with h5py.File(h5_path, "r") as f:
        found = []
        bcs = f.get("boundary_conditions")
        if bcs is not None:
            for name, grp in bcs.items():
                bc = grp.attrs.get("bc_type")
                if bc is not None:
                    found.append((name, bc.decode() if isinstance(bc, bytes) else str(bc)))
    if not found:
        warnings.warn(f"{h5_path}: no boundary-condition metadata found; assuming a periodic box")
        return
    bad = [(n, bc) for n, bc in found if "periodic" not in bc.lower()]
    if bad:
        raise ValueError(f"{h5_path}: non-periodic boundaries {bad}; shifts and D4 are not symmetries here")
