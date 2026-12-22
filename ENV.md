# Environment

How to recreate the software environment of this project. Step-by-step setup (accounts, SSH key,
first run) is in [`docs/setup.md`](docs/setup.md); the cluster scripts are in [`hpc/README.md`](hpc/README.md).

## What the runs used

The locked environment below is the one of 149 of the project's 166 wandb runs: they record `/ext3/venv/bin/python` (the cluster overlay, 117 runs) or a clone's
`.venv/bin/python` (32 runs) as their interpreter. The other 17, all by af5338 between 2026-12-07 and
12-12, record a conda environment, `/ext3/miniforge3/envs/dl_project`; the package lists wandb stored for
the three of them that were checked (`v3ixsd3l`, `g24waz1c`, `valprobe-small-unreg-270971e116a257d8`) show
torch 2.8.0+cu126 and torchvision 0.23.0+cu126 (numpy 2.4.6 and the-well 1.2.0 as in the lock).
Of the five shipped models (`artifacts/README.md`), four used the locked environment and the run without
an anti-collapse term (`af5338-unregularized-full`) used the conda one.

| | |
| --- | --- |
| Python | 3.11 (`.python-version`; `requires-python >= 3.11`) |
| Packages | exactly `uv.lock`: torch 2.15.0 (reports `2.15.0+cu132`, CUDA 13.2 runtime), torchvision 0.29.2, numpy 2.4.6, the-well 1.2.0, wandb 0.31.2; `requirements.txt` holds the same pins |
| Package source | PyPI only: no extra wheel index, no conda. torch's Linux wheel brings its CUDA and cuDNN libraries as `nvidia-*` wheels, so no system CUDA toolkit is needed |
| OS | Linux, x86_64 (clusters) and aarch64 (workstation) |
| GPU | one CUDA GPU per run; there is no CPU or multi-GPU path. NVIDIA driver with CUDA 13 support (R580 or newer) |

Machines, as recorded in the repository:

| machine | GPU | notes |
| --- | --- | --- |
| NYU HPC Cloud Bursting (course cluster) | A100-SXM4-40GB, x86_64 | Slurm + Singularity CE 4.5.0; environment in an ext3 overlay on top of `/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif`, built with uv 0.13.8. The image only supplies the OS; its CUDA version is not used |
| NYU Torch | H200, x86_64 | same `hpc/` scripts and overlay |
| DGX Spark workstation | GB10, aarch64 | driver 580.178.04, Python 3.11.16, `uv sync --frozen` in `.venv` |

The driver versions of the two clusters are not recorded. macOS and Windows resolve from the lock
but cannot train (no CUDA).

## Install

Both routes install the same versions. Use Python 3.11.

**A. uv (the route of the locked environment; see "What the runs used")**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # once per machine
uv sync --frozen                                       # Python 3.11, uv.lock, this repository (editable), pytest
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.15.0+cu132 True
```

Afterwards run everything as `uv run --no-sync <command>` (or `.venv/bin/python`).

**B. pip**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .         # makes physics_jepa and preventing_collapse importable
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`requirements.txt` is exported from `uv.lock` (its header has the command). With this route, drop
the `uv run --no-sync` prefix from the commands in the documentation. `scripts/launch_train.sh`,
`scripts/launch_probe.sh` and `scripts/download_well.sh` expect the uv environment; call
`python -m preventing_collapse.train`, `python -m preventing_collapse.probe` and `hf download` directly instead.

**C. Course cluster (Slurm + Apptainer)**

```bash
hpc/check_cluster.sh                # read-only: account, partitions, image, scratch
hpc/submit_setup.sh --download      # three jobs: build the overlay (route A inside the container), GPU smoke test, dataset
hpc/status.sh
```

Cluster settings (Slurm account, partitions, image, scratch paths) are in `hpc/config.sh`; any of
them can be overridden from the environment. Jobs then run through `hpc/container.sh`, which mounts
the overlay read-only. Details: [`hpc/README.md`](hpc/README.md).

## Data

The only data is the `active_matter` dataset of The Well, from Hugging Face
(`polymathic-ai/active_matter`, 49 GB, 45 / 16 / 21 HDF5 files for train / valid / test, no login
needed). No other dataset and no pretrained weights are used.

```bash
scripts/download_well.sh ~/datasets/active_matter      # = hf download polymathic-ai/active_matter --repo-type dataset --local-dir ...
scripts/setup_local.sh  ~/datasets/active_matter       # symlink data/the_well/active_matter, write .env
```

The code reads `$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5`. On the cluster,
`hpc/submit_setup.sh --download` puts it there.

## Environment variables

`python -m preventing_collapse.train` loads `.env` from the repository root (template:
`.env.example`; variables already set in the shell win). On the cluster `hpc/config.sh` sets them
and no `.env` is needed.

| variable | meaning | value in `.env.example` |
| --- | --- | --- |
| `THE_WELL_DATA_DIR` | parent directory of `active_matter/` | `<repo>/data/the_well` |
| `JEPA_OUT_PATH` | checkpoints and run directories | `<repo>/checkpoints` |
| `JEPA_CACHE_PATH` | probe embedding caches | `<repo>/dataset_cache` |
| `WANDB_MODE`, `WANDB_ENTITY`, `WANDB_PROJECT` | optional overrides of the wandb destination | unset: online, team `preventing-collapse`, project `experiment` |

**wandb.** By default a run logs online to the team `preventing-collapse` and stops at start-up if
you are not logged in or not a member. Outside the team, set `WANDB_MODE=offline` (or `disabled`),
or point `WANDB_ENTITY` / `WANDB_PROJECT` at your own account. To log in:
`wandb login --host https://api.wandb.ai` (the key goes to `~/.netrc`; never into `.env`).

## Check that it works

```bash
uv run --no-sync pytest tests        # CPU only, no dataset needed; Linux (several shell tests need GNU bash >= 4.4 and setsid)
WANDB_MODE=offline uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml --preflight
```

`--preflight` runs the start-up checks alone (dataset found, output path writable, GPU, wandb) and
prints `preflight ok` with the paths it resolved. On the cluster the equivalent is the `pc-smoke`
job submitted by `hpc/submit_setup.sh` (`hpc/smoke_test.py`): every line `[ok  ]`, then
`smoke test passed`.
