# Setup

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (accounts, cluster and workstation walkthroughs, data and local paths). Overview and the commands to reproduce the results: [README](../README.md)._

Step by step from nothing to a first training run. Do "Accounts" once, then "On the course's
cluster" (NYU HPC Cloud Bursting, required for coursework) and/or "On your own machine" (Linux with an
NVIDIA GPU). More on the cluster scripts: [`hpc/README.md`](../hpc/README.md).

| | step | once per | on the cluster | on your own machine |
| --- | --- | --- | --- | --- |
| 0 | accounts: GitHub, wandb, NYU HPC, Hugging Face | person | ✓ | ✓ |
| 1 | a terminal | session | Open OnDemand → Jupyter (A1) | your shell |
| 2 | GitHub SSH key, git identity | machine | A2 | B1 |
| 3 | clone the repository | machine | A3 | B1 |
| 4 | Python environment | machine | Apptainer overlay, batch job (A5) | `uv sync` (B2) |
| 5 | dataset (49 GB) | machine | batch job (A5) | `scripts/download_well.sh` (B3) |
| 6 | wandb login and team check | machine | A6 | B4 |
| 7 | check everything | machine | smoke test (A5) + dry run (A7) | tests + `--preflight` (B5) |
| 8 | push notifications | machine | optional (A8) | not needed |

## Accounts (once per person)

1. **GitHub.** The repository `rmateusc/preventing-collapse` is private. Ask the owner (`rmateusc`) to
   add your GitHub account as a collaborator, then accept the invitation from the e-mail or at
   <https://github.com/rmateusc/preventing-collapse/invitations>. Until then, clone and fetch fail
   with `Repository not found`.
2. **Weights & Biases.** Every run logs to the wandb team **`preventing-collapse`**, project
   `experiment`. Make an account at <https://wandb.ai>, ask an admin of the team to invite it, and
   accept the e-mailed invitation. A run that is online but not in the team stops at its start-up
   checks with `wandb user '<you>' is not a member of entity 'preventing-collapse'`. Your API key is
   at <https://wandb.ai/authorize>. It is the same key on every machine.
3. **NYU HPC Cloud Bursting** (cluster only). Being enrolled in DS-GA 1008 gives your NetID the Slurm
   account `ds_ga_1008_002-2026fa`, with 300 GPU hours per student. Off campus you need the NYU VPN.
4. **Hugging Face** (optional). The dataset `polymathic-ai/active_matter` downloads without logging
   in. Log in (token from <https://huggingface.co/settings/tokens>) only if a download is refused or
   rate-limited.

## On the course's cluster (NYU HPC Cloud Bursting)

### A1. Open a terminal

1. Connect the NYU VPN if you are off campus and open <https://ood.burst.hpc.nyu.edu/> in a browser
   (a private window if it misbehaves). Log in with your NetID. The cluster is reached through this
   page only, not over SSH. The address `ood-burst-001.hpc.nyu.edu` from the project brief does not
   answer (checked 2026-12-06).
2. Interactive Apps → **Jupyter Notebook**, with these values. This session only runs git and
   submits and watches jobs. Training runs as separate GPU batch jobs. A GPU session would spend GPU
   hours and be shut down after 20 idle minutes.

   | field | value |
   | --- | --- |
   | Use JupyterLab | ticked |
   | Number of GPUs | `0` |
   | Slurm Account | `ds_ga_1008_002-2026fa` |
   | Slurm Partition | `interactive` (or the CPU partition `n2c48m24`) |
   | Optional slurm options | empty |
   | Root directory | `home` |
   | Number of hours | a few, e.g. `4` |

3. It shows *Queued* for a few minutes while a cloud node starts, then *Running*. Click **Connect to
   Jupyter**, then File → New → Terminal.

Every later step runs in that terminal. Batch jobs keep running when the session ends. Next time,
start a new session and open a new terminal.

### A2. GitHub SSH key and git identity

GitHub does not accept passwords for git. The cluster has its own home folder, so a key from your
laptop or from Torch does not work here. Make one:

```bash
ssh-keygen -t ed25519 -C "nyu-burst"        # press Enter at every prompt
cat ~/.ssh/id_ed25519.pub                   # copy the whole line
```

Add it at <https://github.com/settings/keys> → **New SSH key**, key type **Authentication Key**. Then:

```bash
ssh -T git@github.com     # first time: answer "yes" to the host-key question; expect "Hi <your GitHub name>!"
git config --global user.name  "Your Name"
git config --global user.email "<the e-mail of your GitHub account>"     # needed to commit from here
```

### A3. Clone

```bash
cd ~                                                         # code in home, data on scratch
git clone git@github.com:rmateusc/preventing-collapse.git    # first time only
cd ~/preventing-collapse
git checkout main && git pull
```

A job runs whatever the clone holds when the job *starts*, and its log and wandb run record the
commit. Don't switch branches while your jobs are queued or running. (`ls ~` also shows `ondemand/`:
Open OnDemand's own files. Leave it alone.)

### A4. Look at the cluster (read-only, seconds)

```bash
hpc/check_cluster.sh
```

It shows the partitions, your GPU hours used, the container runtime and image, `/scratch/$USER`, and
whether the node reaches PyPI, GitHub, Hugging Face and wandb. If `/scratch/$USER` is missing, add
`export PC_SCRATCH=<somewhere large>/preventing-collapse` to `~/.bashrc` and `source ~/.bashrc`.

### A5. Build the environment (Apptainer), smoke-test the GPU, download the data

There is nothing to install. The nodes have Apptainer under its older name, `singularity` (CE 4.5.0),
and `hpc/` finds it. The environment is built once, on a CPU node, into an ext3 *overlay* file
(`/scratch/$USER/preventing-collapse/env/overlay.ext3`: uv, Python 3.11, every package from
`uv.lock`) on top of an Ubuntu image from `/share/apps/images`. Every job then mounts that overlay
read-only, so any number of jobs can share it.

```bash
hpc/submit_setup.sh --download
```

This submits three jobs:

| job | node | takes | success |
| --- | --- | --- | --- |
| `pc-setup`: build the overlay | CPU | ~2 min plus node start | log ends with `[build] python 3.11.x, torch 2.15.0+cu132 ...` and `[setup] done` |
| `pc-smoke`: GPU smoke test | A100 | a few min | every line `[ok  ]`, then `smoke test passed` |
| `pc-download`: `active_matter`, 49 GB | CPU | ~10 min | `45 / 16 / 21` hdf5 files for train / valid / test |

Watch them:

```bash
hpc/status.sh                     # queue, how each job ended, last log lines of failures
squeue --me                       # PD = waiting, CF = cloud node starting, R = running
tail -f /scratch/$USER/preventing-collapse/logs/pc-setup-<id>.out      # Ctrl-C stops watching only
```

If a step fails, run `hpc/submit_setup.sh` again: finished steps are skipped (`--rebuild` starts
from an empty overlay). To change packages later, change `pyproject.toml` / `uv.lock` in git, wait
until none of your jobs runs, and run `hpc/submit_setup.sh --no-smoke`. Never `uv sync` inside a job.

### A6. wandb login and team check

The terminal is itself a job, so the container runs right there (once `pc-setup` has finished):

```bash
hpc/container.sh wandb login --host https://api.wandb.ai     # paste the API key; nothing is echoed
hpc/container.sh python -c "import wandb; v=wandb.Api().viewer; print(v.username, v.teams)"
# must list 'preventing-collapse'
hpc/container.sh hf auth login                                # optional (Accounts, step 4)
```

The key goes to `~/.netrc`, where every job reads it. Keep `--host https://api.wandb.ai`: a plain
`wandb login` with wandb 0.31 logs in to `api.forge.coreweave.com` instead (found 2026-12-06). Run
links of the form `forge.coreweave.com/wandb/...` are fine; that is wandb's web address now.

### A7. Dry run (A100, < 40 min, about 0.7 GPU hours)

The whole chain on real data: container, start-up checks, 200 training steps, a validation pass,
checkpoints, wandb. Long pasted lines can break in the OnDemand terminal, hence the short ones:

```bash
a="train.num_epochs=1 +train.steps=200"
b="train.report_every=20 train.run_name=$USER-dryrun"
hpc/submit_train.sh --time 0:40:00 --name pc-dryrun --fresh $a $b
hpc/status.sh                     # progress bar and GPU utilization while it runs
```

Done when the log's last line reads `[run] ... exit status 0` and the run is in wandb. There, look at
`perf/step_time_s`, `perf/data_frac` and the GPU utilization chart (`gpu.0.gpu`). A GPU that waits on
data for 20 minutes gets its instance shut down. If utilization is low, stop and report the numbers
(hpc/README, step 6).

### A8. Push notifications (optional, recommended)

Job e-mails do not arrive on this cluster. Instead, jobs can post start and end messages to a URL:

```bash
echo "export PC_NOTIFY_URL=https://ntfy.sh/$(openssl rand -hex 12)" >> ~/.bashrc
source ~/.bashrc && echo $PC_NOTIFY_URL     # subscribe to this topic in the ntfy phone app
hpc/notify.sh                               # sends a test message
```

A Slack or Discord webhook URL works too. The URL is a secret: keep it in `~/.bashrc`, never in git.

### A9. Real runs

```bash
hpc/submit_train.sh --time 12:00:00 --chain 1 perf=gb10_safe seed=0 train.run_name=$USER-baseline-seed0
```

Give every experiment its own `train.run_name`, with your NetID in it (`$USER` on the cluster). Submitting the same command
again continues that run from its last checkpoint. Probing, resuming, chains and everyday commands:
[`hpc/README.md`](../hpc/README.md), steps 7-9 and "Everyday commands".

**Rules of the cluster:** 300 GPU hours per student (`hpc/check_cluster.sh` shows what you've used).
GPU instances idle for 20 minutes are shut down. CPU work goes on the CPU partition. Python runs in
jobs, not in the terminal. `/scratch` is not backed up and is shared by everyone: it was 99 % full on
2026-12-06, so `No space left on device` means the shared disk, not your quota.

## On your own machine (Linux, NVIDIA GPU)

Needs an NVIDIA driver with CUDA 13 support (R580 or newer). The upstream trainer needs a CUDA GPU
(it calls `torch.cuda.set_device(0)`); there is no CPU fallback. Verified on a DGX Spark (GB10,
aarch64); see "Portability" below.

### B1. GitHub SSH key, git identity, clone

If this machine has no key on GitHub yet, follow A2 (any comment instead of `nyu-burst`). Then:

```bash
git clone git@github.com:rmateusc/preventing-collapse.git
cd preventing-collapse
```

### B2. Python environment (uv)

Install [uv](https://docs.astral.sh/uv/) and create the environment. Python 3.11 is pinned via
`.python-version`; `uv sync` downloads it if needed, installs every dependency from `uv.lock`, and
installs `physics_jepa` in editable mode.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once per machine
uv sync --frozen        # exactly the versions in uv.lock; plain `uv sync` also works
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: 2.15.0+cu132 True
```

The default PyPI `torch` wheel bundles its own CUDA runtime on Linux x86_64 and on Linux aarch64
(verified on a DGX Spark / NVIDIA GB10: `torch 2.15.0+cu132`, driver 580), so no system CUDA
toolkit is needed, only a recent NVIDIA driver.

**Use `uv run --no-sync` (or `.venv/bin/python`) once the environment exists, and always while a
training run is active.** Plain `uv run` / `uv sync` re-installs `nvidia-cusparselt-cu13` into the
live environment every time: the aarch64 wheel on PyPI declares the platform tag `manylinux2014_sbsa`
in its metadata, which does not match its file name, so uv considers it out of date on each sync
(`uv sync -v` prints "Platform tags mismatch"). The files written are identical, but replacing a
CUDA library under a running job is not something to rely on. uv has no setting to skip that check
and torch pins this exact version, so the fix has to come from the wheel's publisher.

### B3. Data and local paths

```bash
scripts/download_well.sh ~/datasets/active_matter      # 49 GB; resumes if interrupted
scripts/setup_local.sh  ~/datasets/active_matter       # symlink into data/the_well/ and writes .env
```

`.env` (git-ignored) holds this machine's paths: `THE_WELL_DATA_DIR`, and `JEPA_OUT_PATH` /
`JEPA_CACHE_PATH`, which default to `checkpoints/` and `dataset_cache/` in the clone. Edit it to put
checkpoints elsewhere. Details: "Data" and "Local setup" below.

### B4. wandb login and team check

```bash
uv run --no-sync wandb login --host https://api.wandb.ai
uv run --no-sync python -c "import wandb; v=wandb.Api().viewer; print(v.username, v.teams)"   # lists 'preventing-collapse'
uv run --no-sync hf auth login                                                                # optional
```

Never put the key in `.env` or a config. Without a login, use `WANDB_MODE=offline` and later
`uv run --no-sync wandb sync <dir>` (see [tracking.md](tracking.md)).

### B5. Check everything

```bash
uv run --no-sync pytest tests                                                            # CPU only, ~2.5 min
uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml --preflight
```

`--preflight` runs the start-up checks alone: dataset found, output path writable, GPU, wandb login
and team. It prints `preflight ok`, then the data path, output path and wandb destination it resolved.

### B6. First run

On the DGX Spark, which shuts down when it overheats, always go through the launcher. It runs the
training under the thermal guard, in tmux:

```bash
scripts/launch_train.sh train.num_epochs=2 +train.steps=40 train.report_every=10 train.run_name=smoke 'wandb.tags=[smoke]'
tmux attach -t jepa-train        # detach with Ctrl-b d
```

On a machine without the heat problem, run it directly:
`uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml [key=value ...]`.
The full reference run, speed settings, resuming and probing: [training.md](training.md),
[performance.md](performance.md) and [probing.md](probing.md).

## Portability

- Everything is installed by uv from PyPI as pinned in `uv.lock`; no extra wheel index, no conda, no
  system CUDA packages. The lock has wheels for Linux aarch64 and x86_64 (both with the bundled
  CUDA 13 runtime), macOS arm64 and Windows.
- Verified: Linux aarch64, DGX Spark (NVIDIA GB10), driver 580.178.04, Python 3.11.16, including a
  from-scratch replica (fresh copy of the tree, `uv sync --frozen`, the steps above, a short run).
- Partly verified: Linux x86_64 on NYU HPC Cloud Bursting (A100 40 GB): the locked environment
  builds and the GPU smoke test passes (CUDA 13.2 runtime, `torch.compile`), 2026-12-05; a training
  run there is still to come.
- Not verified: multi-GPU `torchrun`, macOS / Windows (no CUDA, so training cannot run).
- Machine-specific pieces are confined to `.env` (paths), `scripts/launch_train.sh` (needs `tmux`)
  and `scripts/thermal_guard.sh` (reads `/sys/class/thermal`; harmless but pointless on a machine
  without the thermal problem). On NYU HPC Cloud Bursting (the course's cluster, via Open OnDemand) use
  `hpc/` instead (environment in an Apptainer overlay, batch jobs that resume on resubmission):
  [`hpc/README.md`](../hpc/README.md).

## Working on the code together

- `main` is the shared branch: `git pull` before you start work and before you submit a run.
- A run records its commit and any uncommitted diff (wandb run
  files: `code_state.patch`), so results can be traced to their code.

## When something fails

| message | cause and fix |
| --- | --- |
| `Repository not found` (clone / fetch) | not yet a collaborator, or the invitation is not accepted (Accounts, step 1) |
| `Permission denied (publickey)` | no SSH key on GitHub for *this* machine (A2) |
| `... is not a member of entity 'preventing-collapse'` | wandb team invitation missing or not accepted, or logged in to another host (A6 / B4) |
| `wandb is set to online but the login check failed` | not logged in on this machine: A6 / B4, or `WANDB_MODE=offline` |
| `error: not inside a Slurm job` (`hpc/container.sh`) | a login node, not the OnDemand Jupyter terminal; use the terminal from A1, or `hpc/shell.sh` |
| `error: no environment in ...` | `pc-setup` has not finished or failed: `hpc/status.sh`, then `hpc/submit_setup.sh` |
| `No space left on device` on the cluster | the shared `/scratch` file system is full; delete old checkpoints or wait |
| OnDemand page does not load | VPN off, or the `ood-burst-001` address; use <https://ood.burst.hpc.nyu.edu/> |

## Data

Download the `active_matter` dataset (49 GB) with:

```bash
scripts/download_well.sh [LOCAL_DIR]
```

`LOCAL_DIR` defaults to `/scratch/$USER/data/active_matter` on Torch and
`~/datasets/active_matter` elsewhere. Extra flags are passed to `hf download`,
e.g. `scripts/download_well.sh ~/datasets/active_matter --include 'data/valid/*'`.

## Local setup (dataset path, output paths)

The code reads `$THE_WELL_DATA_DIR/<dataset_name>/data/<split>/*.hdf5`. If the dataset was downloaded
somewhere else (e.g. `DATASET_ROOT/data/{train,valid,test}` without an `active_matter/` level), do not
move it; run once:

```bash
scripts/setup_local.sh DATASET_ROOT        # e.g. scripts/setup_local.sh ~/rafael/datasets
```

This creates the git-ignored symlink `data/the_well/active_matter -> DATASET_ROOT` and writes `.env`
(from `.env.example`) with `THE_WELL_DATA_DIR`, `JEPA_OUT_PATH` and `JEPA_CACHE_PATH`. Our entry point
loads `.env`; `configs/train_activematter_fall26.yaml` reads the two output paths as
`${oc.env:JEPA_OUT_PATH,<cluster default>}`, so the config still has the `/scratch/$USER/fall26/...`
paths of the project brief when the variables are unset. Edit `.env` to put checkpoints elsewhere
(default: `checkpoints/` in this repository, git-ignored).
