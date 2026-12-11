import os
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from preventing_collapse import probe as P
from preventing_collapse import probe_eval as PE

model, checkpoint, saved_config = sys.argv[1:4]

root = Path(os.environ["PROBE_ROOT"])
out_dir = root / "validation" / model
out_dir.mkdir(parents=True, exist_ok=True)

result_file = out_dir / "probe_results.json"

if result_file.exists():
    print(f"Completed result already exists: {result_file}")
    sys.exit(0)

# Match the architecture of the actual pretrained checkpoint.
saved = yaml.safe_load(Path(saved_config).read_text())

cfg = P.compose(
    "configs/train_activematter_fall26.yaml",
    []
)

OmegaConf.set_struct(cfg, False)

for key in ("dims", "num_res_blocks"):
    cfg.model[key] = saved["model"][key]

for key in ("num_frames", "num_chans", "resolution", "offset"):
    cfg.dataset[key] = saved["dataset"][key]

cfg.seed = 42
cfg.dry_run = True

cfg.ft.task = "regression"
cfg.ft.head_type = "linear"
cfg.ft.use_attentive_pooling = False
cfg.ft.pooling = "mean"
cfg.ft.noise_std = 0.0
cfg.ft.batch_size = 8
cfg.ft.num_train_steps = None
cfg.ft.num_val_steps = None

cfg.out_path = str(out_dir)
cfg.cache_path = str(root / "cache" / model)

Path(cfg.cache_path).mkdir(parents=True, exist_ok=True)

# Restrict Rafael's cache and extraction functions to train/valid.
P.SPLITS = ("train", "valid")

original_fingerprint = P.dataset_fingerprint

def validation_fingerprint(data_dir):
    return original_fingerprint(
        data_dir, splits=("train", "valid")
    )

P.dataset_fingerprint = validation_fingerprint

# Guard against accidental test access through the probe module.
original_get_dataset = P.get_dataset

def guarded_get_dataset(*args, **kwargs):
    if kwargs.get("split") not in ("train", "valid"):
        raise RuntimeError("Only train/valid extraction is permitted")
    return original_get_dataset(*args, **kwargs)

P.get_dataset = guarded_get_dataset

torch.manual_seed(42)
np.random.seed(42)

P.check_checkpoint(cfg, checkpoint)

print(f"MODEL: {model}", flush=True)
print(f"CHECKPOINT: {checkpoint}", flush=True)
print(f"ARCHITECTURE: {list(cfg.model.dims)}", flush=True)

probe = P.ProbeFinetuner(
    cfg,
    trained_model_path=checkpoint,
    noise_conditions=[0.0],
    poolings=["mean", "meanstd"],
    n_boot=2000
)

# Reuse Rafael's frozen encoder extraction and embedding cache.
# Do not invoke probe.train() or P.evaluate_probes().
data = probe.embed_condition(0.0)

assert set(data) == {"train", "valid"}

# Training-only target z-score normalization.
raw_train = torch.as_tensor(
    data["train"]["params"]
).double()

raw_valid = torch.as_tensor(
    data["valid"]["params"]
).double()

y_mean = raw_train.mean(0)
y_std = raw_train.std(0, unbiased=False)

assert torch.all(y_std > 0)

y_train = (raw_train - y_mean) / y_std
y_valid = (raw_valid - y_mean) / y_std

results = {
    "model": model,
    "checkpoint": checkpoint,
    "checkpoint_sha256": P.sha256_file(checkpoint),
    "probe_git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "architecture": list(cfg.model.dims),
    "split": "valid",
    "noise": 0.0,
    "seed": 42,
    "targets": ["alpha", "zeta"],
    "target_mean": y_mean.tolist(),
    "target_std": y_std.tolist(),
    "n_windows": {
        s: len(data[s]["params"]) for s in data
    },
    "n_trajectories": {
        s: len(set(data[s]["traj"].tolist())) for s in data
    },
    "poolings": {},
    "embedding_cache": probe._caches,
}

def summarize(pred, info):
    pred = torch.as_tensor(pred).double()
    mse = ((pred - y_valid) ** 2).mean(0)

    summary = PE.summarize(
        pred,
        y_valid,
        data["valid"]["traj"],
        ("alpha", "zeta"),
        n_boot=2000,
        seed=42
    )

    return {
        "alpha_mse": mse[0].item(),
        "zeta_mse": mse[1].item(),
        "mean_mse": mse.mean().item(),
        "alpha_r2": summary["alpha"]["r2"],
        "zeta_r2": summary["zeta"]["r2"],
        "mean_r2": summary["mean"]["r2"],
        "bootstrap": summary,
        "selection": info,
    }

# Training-label mean predictor.
results["training_mean"] = summarize(
    y_train.mean(0).expand_as(y_valid),
    {}
)

for pooling in ("mean", "meanstd"):
    print(f"Evaluating {pooling}", flush=True)

    x_train = PE.pool_features(
        data["train"]["maps"], pooling
    )

    x_valid = PE.pool_features(
        data["valid"]["maps"], pooling
    )

    standardizer = PE.Standardizer(x_train)

    z_train = standardizer(x_train)
    z_valid = standardizer(x_valid)

    # Fit on train, select on valid, report on valid.
    ridge_pred, ridge_info = PE.ridge_probe(
        z_train, y_train,
        z_valid, y_valid,
        z_valid
    )

    knn_pred, knn_info = PE.knn_probe(
        z_train, y_train,
        z_valid, y_valid,
        z_valid
    )

    results["poolings"][pooling] = {
        "dim": x_train.shape[1],
        "ridge": summarize(ridge_pred, ridge_info),
        "knn": summarize(knn_pred, knn_info),
        "train_features": PE.feature_stats(x_train),
        "valid_features": PE.feature_stats(x_valid),
    }

    for method in ("ridge", "knn"):
        m = results["poolings"][pooling][method]

        print(
            f"{model} | {pooling} | {method} | "
            f"alpha MSE={m['alpha_mse']:.6f} | "
            f"zeta MSE={m['zeta_mse']:.6f} | "
            f"mean MSE={m['mean_mse']:.6f} | "
            f"mean R2={m['mean_r2']:.6f}",
            flush=True
        )

    del x_train, x_valid, z_train, z_valid
    torch.cuda.empty_cache()

tmp = result_file.with_suffix(".tmp")
tmp.write_text(json.dumps(results, indent=2, default=str))
tmp.replace(result_file)

print(f"RESULTS SAVED: {result_file}", flush=True)
