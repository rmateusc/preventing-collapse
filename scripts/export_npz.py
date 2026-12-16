"""Write the .npz that the course's score.py reads, from the embeddings our probe already saved.

The probe (python -m preventing_collapse.probe) saves each checkpoint's frozen feature maps in
dataset_cache/embeddings/<run>__<encoder>__clean__<hash>/{train,valid,test}.h5. This script pools them
and writes X/y/ids for all three splits in the loader's order. It does not run the encoder, so probe
the checkpoint first.

    python scripts/export_npz.py dataset_cache/embeddings/<run>__ConvEncoder_29__clean__<hash> two-scale.npz
    python scripts/export_npz.py <same folder> two-scale-meanstd.npz --pooling meanstd
    python score.py two-scale.npz two-scale-meanstd.npz           # validation MSE
    python score.py --test two-scale.npz                          # final numbers only

--pooling mean: the spatial mean of each channel (128 numbers for the reference encoder).
--pooling meanstd: the mean and the standard deviation of each channel (256). score.py allows at most 1024.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

SPLITS = (("train", "train"), ("valid", "val"), ("test", "test"))  # (our cache file, score.py name)


def pool(maps, pooling):
    flat = maps.reshape(len(maps), maps.shape[1], -1)  # (N, C, H*W)
    if pooling == "mean":
        return flat.mean(-1)
    return np.concatenate([flat.mean(-1), flat.std(-1)], axis=1)


def sample_ids(traj, t0):
    """Our cache stores "<split>/<file>#<object>" and the first frame; score.py wants "<file>:<object>:<t0>"."""
    out = []
    for name, t in zip(traj, t0):
        file_obj = name.split("/", 1)[1]
        file, obj = file_obj.rsplit("#", 1)
        out.append(f"{file}:{obj}:{int(t)}")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir", type=Path, help="a dataset_cache/embeddings/...__clean__... folder")
    ap.add_argument("out", type=Path, help="the .npz to write")
    ap.add_argument("--pooling", choices=("mean", "meanstd"), default="mean")
    ap.add_argument("--num-frames", type=int, default=4, help="frames per window the encoder was trained with")
    args = ap.parse_args()

    if "__clean__" not in args.cache_dir.name:
        raise SystemExit(f"{args.cache_dir.name}: use the __clean__ cache; score.py scores noise-free inputs")
    out = {"num_frames": np.int64(args.num_frames)}
    for ours, theirs in SPLITS:
        with h5py.File(args.cache_dir / f"{ours}.h5", "r", locking=False) as f:
            maps, params = f["maps"][()], f["params"][()]
            traj, t0 = f["traj"][()].astype(str), f["t0"][()]
        out[f"X_{theirs}"] = pool(maps, args.pooling).astype(np.float32)
        out[f"y_{theirs}"] = params.astype(np.float64)  # raw (alpha, zeta)
        out[f"ids_{theirs}"] = sample_ids(traj, t0)
        print(f"{theirs:5s} {len(maps):6d} samples x {out[f'X_{theirs}'].shape[1]} features")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
