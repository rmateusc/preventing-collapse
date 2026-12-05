# VICReg baseline provenance

## Evidence status

This document separates repository-verifiable configuration from owner-reported HPC observations. HPC logs, W&B artifacts, data, and checkpoints are not available in this local checkout and were not accessed during documentation work. No metrics below have been independently parsed or reproduced locally.

| Evidence class | Status |
|---|---|
| Repository source/configuration | Verified by local Git and file inspection |
| Slurm/log-derived results | Reported by project owner; original logs pending verification |
| Dashboard-derived metrics | Approximate owner-reported values; raw W&B history pending verification |
| Interpretations | Explicit calculations or hypotheses, not additional observations |
| Downstream/diagnostic results | Pending; no results fabricated |

## Source revisions

- Instructor upstream: `helenqu/physical-representation-learning`.
- Instructor reference: `bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.
- Project fork: `furlong-af/physical-representation-learning`.
- Local starting revision for documentation: `00c661f`.
- Configuration addition: `812d238`.
- Historical jobs/artifact exclusions added locally at `00c661f`.
- `physics_jepa/` matches the instructor reference at initial inspection.
- **Exact source HEAD executed by HPC job 57309 is unknown locally.** Do not substitute the documentation starting revision or configuration commit for the run's source revision. The current full-job script prints HEAD; retrieve available historical log evidence later.

## Configuration recorded in the repository

[Fall 2026 configuration](../configs/train_activematter_fall26.yaml) and its defaults specify:

| Setting | Value |
|---|---|
| Objective | JEPA with VICReg |
| Dataset | Active Matter, 11 channels, 224×224, four frames, offset/stride 1 |
| Encoder widths | `[16, 32, 64, 128, 128]` |
| Residual block counts | `[3, 3, 3, 9, 3]` |
| Epochs | 30 |
| Microbatch / target global batch | 8 / 256 |
| Similarity / variance / covariance coefficients | 2 / 40 / 2 |
| Optimizer | AdamW; betas `(0.9, 0.95)` from `train.py:64` |
| Learning rate / weight decay | `1e-3` / `0.05` |
| Scheduler | Cosine, minimum `1e-6`; two-epoch warmup requested but skipped by the existing map-style path |
| Gaussian input noise | Standard deviation 1.0 on context and target; also used for pretraining validation |
| Epoch checkpoint interval | Every two epochs |
| Distributed flag | False; historical allocation requests one GPU |
| Seed | Not recorded; JEPA entry point does not set one |

BCS fields are present but do not activate Gaussian matching. That requires `model.loss=gaussian_matching`, absent here.

The preserved [full job](../jobs/vicreg_full.sbatch) selects this config, adds `train.save_every_steps=256`, sets `train.run_name=vicreg-full`, and redirects output under `$PROJECT/checkpoints/vicreg_full`. It requests four CPUs, 32 GB RAM, one A100, and 14 hours, with offline W&B. Treat this as the current repository record of the historical launch; the saved HPC configuration and log should verify the executed settings.

## Owner-reported run observations

| Field | Reported value | Evidence classification |
|---|---|---|
| Slurm job | `57309` | HPC provenance, not locally verified |
| W&B run | `3e93aaia` | HPC/W&B provenance, not locally verified |
| Completion | All 30 epochs completed successfully | Reported Slurm/log result |
| GPU | One NVIDIA A100 | Reported allocation |
| Successful allocation runtime | 9 h 35 min 22 s | Reported allocation runtime; not total project compute |
| Encoder parameters | 2,056,304 | Reported model count |
| Predictor parameters | 801,664 | Reported model count |
| Total parameters | 2,857,968 | Sum of reported component counts |
| Initial batch training loss | 26.8417 | Reported logged batch loss, not epoch average |
| First epoch validation loss | 6.5999885 | Reported validation-log result |
| Final epoch validation loss | 3.3277469 | Reported validation-log result |
| Final logged training loss | Approximately 2.1277 | Dashboard-derived, approximate |
| Final logged representation loss | Approximately 0.10918 | Dashboard-derived, approximate |
| Final logged standard deviation loss | Approximately 0.00389 | Dashboard-derived, approximate |
| Final logged covariance loss | Approximately 0.87681 | Dashboard-derived, approximate |

The trainer aggregates validation batch losses through `Trainer.val` (`physics_jepa/train.py:253`) and logs training losses over reporting intervals. Do not label dashboard training values as full-epoch averages or assume separately reported approximate values share the same exact logging step.

The supplied first/final validation values imply approximately 49.6% reduction, computed as `(first - final) / first`. This is a calculation from reported values, not downstream evidence. A nonzero covariance term does not prove dimensional collapse. Representation quality and collapse status remain unmeasured by the planned standardized pipeline.

## HPC artifact inventory supplied by owner

Project root:

```text
/scratch/af5338/dl_project
```

Run directory:

```text
/scratch/af5338/dl_project/checkpoints/vicreg_full/active_matter-4frames-cnn-jepa-vicreg-full_2026-12-04_17-24-27/
```

Final components within that directory:

```text
ConvEncoder_29.pth
ConvPredictor_29.pth
```

Additional epoch checkpoints are reported at zero-indexed epochs `1, 3, 5, ..., 29`. Suffix `29` denotes the thirtieth completed epoch. Step-based names are not globally unique because they repeat across epochs; do not use them to infer checkpoint trajectories.

Other reported paths:

```text
/scratch/af5338/dl_project/data/active_matter/
/scratch/af5338/dl_project/env/dl_project.ext3
/scratch/af5338/dl_project/logs/vicreg_full_57309.out
/scratch/af5338/dl_project/logs/vicreg_full_57309.err
```

Reported offline W&B directory, relative to the HPC repository:

```text
wandb/offline-run-20261204_172426-3e93aaia/
```

These are references only; none was verified or copied locally. Checkpoints save weights only, not full optimizer/scheduler/RNG state. The job's requeue setting does not establish complete resume support.

## Pending verification and evaluation

On an explicitly authorized future HPC visit, verify artifact existence, executed Git revision, saved configuration, package versions, checkpoint identities/hashes, completion markers, full validation history, and parameter counts. Preserve duplicate/restarted log segments when importing results. The [log-import utility and conventions](experiment_records.md) and [baseline manifest](../results/vicreg_baseline/manifest.json) are now available. No original log observations have yet been imported; the tracked metrics CSV remains header-only.

The official brief has now been inspected (see [evaluation protocol](evaluation_protocol.md)); stated counts and regression requirements are confirmed. Resolve the counts-to-context mapping and aggregation, and verify actual HDF5 scalar values/order before full evaluation. Then extract frozen deterministic features, fit training-only normalization, select linear/kNN settings using validation, and measure representation statistics with sample-rank limits. No test results, probe scores, eigenspectra, or experimental conclusions are available yet.
