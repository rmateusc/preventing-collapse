"""Check the Lie augmentation against real active_matter data (run on the cluster, CPU is enough).

    THE_WELL_DATA_DIR=/path/to/the_well python scripts/check_lie_aug_data.py [--n 8]

For a few training windows, at the native 256 x 256 resolution, it prints:
  * div: |du_x/dx + du_y/dy| relative to |du_x/dx|. The flow is incompressible, so this is small
    if the velocity components really are ordered (x, y) along the array's (X, Y) axes, and stays
    small after augmentation if vectors are transformed correctly.
  * corr(E, sym grad u): correlation between the strain-rate channels E and the symmetric velocity
    gradient. High before AND after augmentation means the tensor convention (row-major xx, xy,
    yx, yy) matches the data.
If "before" is bad, the data's convention differs from lie_aug.py's assumption: do not train with it.
"""
import argparse

import torch

from physics_jepa.data import WellDatasetForJEPA
from preventing_collapse.lie_aug import D4, Transform, apply, field_layout

import os
from pathlib import Path


def deriv(f, axis):
    n = f.shape[axis]
    k = torch.fft.fftfreq(n, d=1.0 / n)
    shape = [1] * f.ndim
    shape[axis] = -1
    return torch.fft.ifft(1j * k.reshape(shape) * torch.fft.fft(f.double(), dim=axis), dim=axis).real


def stats(x, vel, strain):
    ux, uy = x[vel], x[vel + 1]
    dxux = deriv(ux, -2)
    div = (dxux + deriv(uy, -1)).norm() / dxux.norm()
    exy = 0.5 * (deriv(ux, -1) + deriv(uy, -2))
    s = torch.stack([dxux, exy, exy, deriv(uy, -1)]).flatten()
    e = x[strain:strain + 4].double().flatten()
    corr = torch.corrcoef(torch.stack([s, e]))[0, 1]
    return div.item(), corr.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    ds = WellDatasetForJEPA(Path(os.environ["THE_WELL_DATA_DIR"]) / "active_matter", num_frames=4,
                            split="train", resolution=None)
    layout, _ = field_layout(ds._comp_shapes)
    names = [p.split("/")[-1] for p in ds._field_paths]
    print("fields:", list(zip(names, [c for c, _ in layout], ds._comp_shapes)))
    vel = layout[names.index("velocity")][0]
    strain = layout[names.index("E")][0]
    g = torch.Generator().manual_seed(0)
    for i in torch.randint(len(ds), (args.n,), generator=g).tolist():
        x = ds[i]["context"]
        k = int(torch.randint(1, len(D4), (), generator=g))
        y = apply(x, Transform(k, (17, 101)), layout)
        b, a = stats(x, vel, strain), stats(y, vel, strain)
        print(f"window {i:6d}  D4 #{k}   div {b[0]:.3g} -> {a[0]:.3g}   "
              f"corr(E, sym grad u) {b[1]:.3f} -> {a[1]:.3f}")


if __name__ == "__main__":
    main()
