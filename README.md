# preventing-collapse

Final project for Deep Learning (Fall 2026): designing an anti-collapse criterion
for a JEPA trained on The Well `active_matter` dataset. The course's project brief (`project.pdf`) is
not part of this repository; where this README says "project brief" it refers to that document, and
nothing here was checked against it.

**Status and findings of the baseline setup: [`docs/FINDINGS.md`](docs/FINDINGS.md).**

**New to the project? [Setup](#setup) goes step by step from accounts (GitHub, wandb,
NYU HPC) to a first run, on the course's cluster (Apptainer) or on your own GPU machine.**

## Upstream code

`physics_jepa/`, `configs/` (except `train_activematter_fall26.yaml`),
`scripts/` (except the files listed below) and `requirements.txt` are copied from
the baseline repository

- https://github.com/helenqu/physical-representation-learning
- commit `bb77f7b` ("add requirements.txt"), copied 2026-11-25

Its original README is kept at `docs/upstream_README.md`. Our additions:

- `configs/train_activematter_fall26.yaml`, the single-GPU reference config from the project brief
- `scripts/download_well.sh`, dataset download helper
- `pyproject.toml` / `uv.lock`, a pinned environment replacing upstream's loose `requirements.txt`
- `preventing_collapse/`, our own package: shared experiment tracking (`tracking.py`, `repr_metrics.py`,
  `sysmon.py`), resumable checkpoints (`resume.py`), the opt-in speed settings (`perf.py`), the
  training entry point (`train.py`) and the probe entry point (`probe.py`)
- `configs/perf/`, the speed tiers selected with `perf=...` (see Speed)
- `scripts/setup_local.sh`, `scripts/launch_train.sh`, `scripts/launch_probe.sh`, `scripts/thermal_guard.sh`,
  `scripts/inspect_wandb_run.py`, `scripts/compare_runs.py`, `scripts/bench_step.py`, `.env.example`
- `tests/`, a CPU-only test suite (`uv run --no-sync pytest tests`, about 1 minute)
- `hpc/`, scripts for NYU HPC Cloud Bursting, the course's cluster (Slurm + Apptainer); see [`hpc/README.md`](hpc/README.md)

The vendored files are no longer byte-identical to upstream. The local edits are small and marked
`[local]` in the source (`git diff de6ed6c -- physics_jepa/` shows all of them):

- `physics_jepa/train.py`: `wandb.init(...)` replaced by the shared `init_run(...)`; calls to the
  tracker / resume hooks added to the training loop (start of training, start and end of each step,
  report, validation report, end of epoch); the epoch loop starts at the epoch returned by
  `on_train_start` (0 unless resuming). The hooks only read state, so the training computation is
  unchanged; `tests/test_training_equivalence.py` checks this against the vendored upstream loop
  (weights, loss trace, optimizer and RNG state, bit for bit, on a toy model).
- `physics_jepa/finetuner.py`, `physics_jepa/baselines/disco.py`,
  `physics_jepa/baselines/mpp_param_estimation.py`: `wandb.init(...)` replaced by `init_run(...)`.
- `physics_jepa/finetuner.py` also has two bug fixes, without which the linear probe of the fall26
  config cannot run or trains on wrong rows (details in Probing): the head's input size / pooling
  (`ft.pooling`), and the size of the stored training-embedding array.

Behaviour that differs from upstream: all runs go to one wandb project (see Tracking) instead of
`physics-jepa` / `physics-jepa-seeds` / `disco-inference` / `mpp-baseline`; runs whose `out_path`
contains `seed` get the tag `seeds` instead of a separate project. A tracked run also stops at the
start, with a clear error, if `out_path` is not writable (upstream fails at the first checkpoint).

## Multilevel spectral objective

The opt-in `model.loss=multilevel_spectral` objective adds separate absolute variance
and spectral-uniformity penalties at channel and sample levels. It uses the shared
training, tracking, recovery and reference performance framework. See
[objective equations, bounded sanity command and integration limits](docs/spectral_regularizer.md).

## Setup

Step by step from nothing to a first training run. Do "Accounts" once, then "On the course's
cluster" (NYU HPC Cloud Bursting, required for coursework) and/or "On your own machine" (Linux with an
NVIDIA GPU). More on the cluster scripts: [`hpc/README.md`](hpc/README.md).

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

### Accounts (once per person)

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

### On the course's cluster (NYU HPC Cloud Bursting)

#### A1. Open a terminal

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

#### A2. GitHub SSH key and git identity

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

#### A3. Clone

```bash
cd ~                                                         # code in home, data on scratch
git clone git@github.com:rmateusc/preventing-collapse.git    # first time only
cd ~/preventing-collapse
git checkout main && git pull
```

A job runs whatever the clone holds when the job *starts*, and its log and wandb run record the
commit. Don't switch branches while your jobs are queued or running. (`ls ~` also shows `ondemand/`:
Open OnDemand's own files. Leave it alone.)

#### A4. Look at the cluster (read-only, seconds)

```bash
hpc/check_cluster.sh
```

It shows the partitions, your GPU hours used, the container runtime and image, `/scratch/$USER`, and
whether the node reaches PyPI, GitHub, Hugging Face and wandb. If `/scratch/$USER` is missing, add
`export PC_SCRATCH=<somewhere large>/preventing-collapse` to `~/.bashrc` and `source ~/.bashrc`.

#### A5. Build the environment (Apptainer), smoke-test the GPU, download the data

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

#### A6. wandb login and team check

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

#### A7. Dry run (A100, < 40 min, about 0.7 GPU hours)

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

#### A8. Push notifications (optional, recommended)

Job e-mails do not arrive on this cluster. Instead, jobs can post start and end messages to a URL:

```bash
echo "export PC_NOTIFY_URL=https://ntfy.sh/$(openssl rand -hex 12)" >> ~/.bashrc
source ~/.bashrc && echo $PC_NOTIFY_URL     # subscribe to this topic in the ntfy phone app
hpc/notify.sh                               # sends a test message
```

A Slack or Discord webhook URL works too. The URL is a secret: keep it in `~/.bashrc`, never in git.

#### A9. Real runs

```bash
hpc/submit_train.sh --time 12:00:00 --chain 1 perf=gb10_safe seed=0 train.run_name=$USER-baseline-seed0
```

Give every experiment its own `train.run_name`, with your NetID in it (`$USER` on the cluster). Submitting the same command
again continues that run from its last checkpoint. Probing, resuming, chains and everyday commands:
[`hpc/README.md`](hpc/README.md), steps 7-9 and "Everyday commands".

**Rules of the cluster:** 300 GPU hours per student (`hpc/check_cluster.sh` shows what you've used).
GPU instances idle for 20 minutes are shut down. CPU work goes on the CPU partition. Python runs in
jobs, not in the terminal. `/scratch` is not backed up and is shared by everyone: it was 99 % full on
2026-12-06, so `No space left on device` means the shared disk, not your quota.

### On your own machine (Linux, NVIDIA GPU)

Needs an NVIDIA driver with CUDA 13 support (R580 or newer). The upstream trainer needs a CUDA GPU
(it calls `torch.cuda.set_device(0)`); there is no CPU fallback. Verified on a DGX Spark (GB10,
aarch64); see "Portability" below.

#### B1. GitHub SSH key, git identity, clone

If this machine has no key on GitHub yet, follow A2 (any comment instead of `nyu-burst`). Then:

```bash
git clone git@github.com:rmateusc/preventing-collapse.git
cd preventing-collapse
```

#### B2. Python environment (uv)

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

#### B3. Data and local paths

```bash
scripts/download_well.sh ~/datasets/active_matter      # 49 GB; resumes if interrupted
scripts/setup_local.sh  ~/datasets/active_matter       # symlink into data/the_well/ and writes .env
```

`.env` (git-ignored) holds this machine's paths: `THE_WELL_DATA_DIR`, and `JEPA_OUT_PATH` /
`JEPA_CACHE_PATH`, which default to `checkpoints/` and `dataset_cache/` in the clone. Edit it to put
checkpoints elsewhere. Details: "Data" and "Local setup" below.

#### B4. wandb login and team check

```bash
uv run --no-sync wandb login --host https://api.wandb.ai
uv run --no-sync python -c "import wandb; v=wandb.Api().viewer; print(v.username, v.teams)"   # lists 'preventing-collapse'
uv run --no-sync hf auth login                                                                # optional
```

Never put the key in `.env` or a config. Without a login, use `WANDB_MODE=offline` and later
`uv run --no-sync wandb sync <dir>` (see Tracking).

#### B5. Check everything

```bash
uv run --no-sync pytest tests                                                            # CPU only, ~1 min
uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml --preflight
```

`--preflight` runs the start-up checks alone: dataset found, output path writable, GPU, wandb login
and team. It prints `preflight ok`, then the data path, output path and wandb destination it resolved.

#### B6. First run

On the DGX Spark, which shuts down when it overheats, always go through the launcher. It runs the
training under the thermal guard, in tmux:

```bash
scripts/launch_train.sh train.num_epochs=2 +train.steps=40 train.report_every=10 train.run_name=smoke 'wandb.tags=[smoke]'
tmux attach -t jepa-train        # detach with Ctrl-b d
```

On a machine without the heat problem, run it directly:
`uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml [key=value ...]`.
The full reference run, speed settings, resuming and probing: Training, Speed and Probing below.

### Portability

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
  [`hpc/README.md`](hpc/README.md).

### Working on the code together

- `main` is the shared branch: `git pull` before you start work and before you submit a run.
- A run records its commit and any uncommitted diff (wandb run
  files: `code_state.patch`), so results can be traced to their code.

### When something fails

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

Download the `active_matter` dataset (~55 GB) with:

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

## Training

Tracking is online by default, so log in to wandb once first (stored in `~/.netrc`; never put the key
in `.env` or a config), or choose offline mode:

```bash
uv run --no-sync wandb login --host https://api.wandb.ai   # once; or use WANDB_MODE=offline, see Tracking
```

Then one command starts the reference run (30 epochs, `configs/train_activematter_fall26.yaml`) in a
detached tmux session, under the thermal guard:

```bash
scripts/launch_train.sh
tmux attach -t jepa-train            # watch; detach with Ctrl-b d
```

- Before starting anything, the script runs the start-up checks in the foreground and stops with a
  message if one fails: dataset found, `out_path` writable, GPU available, wandb login valid and a
  member of the entity (only when the mode is online; there is no prompt inside tmux), and, with
  `--resume`, a matching checkpoint. `uv run --no-sync python -m preventing_collapse.train <config>
  [overrides] --preflight` runs the same checks alone.
- Config overrides go after the options, e.g. a short smoke test:
  `scripts/launch_train.sh train.num_epochs=2 +train.steps=40 train.report_every=10 train.run_name=smoke 'wandb.tags=[smoke]'`
- Logs: `logs/train_<date>.log`, `logs/guard_<date>.log`. Checkpoints: `$JEPA_OUT_PATH/<run name>_<date>/`.
  The tmux session closes when the run ends; the last line of the train log is `exit status: N`.
- The script refuses to start if its tmux session exists or any `thermal_guard.sh` is running
  (one heavy job at a time). It runs `.venv/bin/python` directly, not `uv run`.
- Stop: `tmux send-keys -t jepa-train C-c` (the guard then terminates the training process group).
- Without tmux and guard (only on machines without the thermal problem):
  `uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml [key=value ...]`.
- Upstream's entry point `python -m physics_jepa.train_jepa <config>` still runs and gets the same
  tracking, but it does not read `.env`: export `THE_WELL_DATA_DIR` and `JEPA_OUT_PATH` yourself (or
  pass `out_path=...`), otherwise the config's `/scratch/$USER/...` default is used and the run stops
  at start-up if that is not writable. It has no start-up checks beyond that, no `seed`, no `last.pt`
  and no `--resume`. Not exercised by us after the local edits beyond importing it.

### Thermal guard

The DGX Spark powers off when a CPU thermal zone reaches about 95 C. `scripts/thermal_guard.sh` starts
the job in its own process group, samples the hottest `/sys/class/thermal` zone every 0.5 s, and

- freezes the whole group with SIGSTOP at 90 C and resumes it with SIGCONT at 86 C (the job keeps its
  state; only wall time is lost);
- treats a failed or implausible sensor reading as unsafe: the job is frozen until a valid reading at
  or below 86 C arrives;
- kills the job if the temperature stays at or above 94 C for 4 consecutive samples (2 s) although the
  job is frozen. This is a backstop one degree below the power-off point; requiring consecutive
  samples avoids losing a long run to one noisy reading.

`GUARD_HOT`, `GUARD_COOL`, `GUARD_KILL` change the thresholds for `launch_train.sh`.

What happens when the guard itself goes away:

- interrupted (Ctrl-C, TERM, closing the tmux session): it terminates the job it started and resumes
  anything frozen, so nothing heavy keeps running unguarded;
- killed with SIGKILL: it can do nothing. A running job notices within about 2 s that the guard is gone
  and stops itself (`preventing_collapse.train` watches the guard's pid). A job that was frozen at that
  moment stays frozen until you act: the guard log's first line has the process group id, then
  `kill -TERM -- -PGID; kill -CONT -- -PGID` stops it, or `kill -CONT -- -PGID` lets it continue
  (unguarded).

The guard only ever signals its own job; other projects' guards that freeze processes by interpreter
path do not see this project's uv interpreter, so do not rely on them for this job.

### Checkpoints and resuming

Upstream writes `ConvEncoder_<epoch>.pth` / `ConvPredictor_<epoch>.pth` every `train.save_every`
epochs (weights only) and cannot resume. In addition, our entry point writes `<run dir>/last.pt`
(weights, optimizer, lr-schedule position, pending accumulated gradients, counters) at the end of every
epoch and every `train.resume_save_every_steps` steps (100 in the reference config, 5-6 minutes; an
epoch takes about 1.5 hours on the DGX Spark). The file is fsynced and renamed into place, and the
previous one is kept as `last.prev.pt`, which is used automatically if `last.pt` is missing or damaged.

To continue after a crash or shutdown, repeat the original command with `--resume`:

```bash
scripts/launch_train.sh --resume [overrides of the original run]     # newest checkpoint of THIS run
scripts/launch_train.sh --resume RUN_DIR [overrides ...]             # or a specific run directory / last.pt
```

- `--resume` without a path only looks at run directories with the same run name as the current
  config (`<dataset>-<frames>frames-<model>-<objective>-<train.run_name>_<date>`), takes the newest,
  and refuses, listing the differences, if its saved config differs in `dataset`, `model`, `seed` or
  `train` (except the cadence keys `report_every`, `save_every`, `save_every_steps`,
  `resume_save_every_steps`). Checkpoints of other runs in the same `out_path` are ignored. A run that
  already finished is not resumed. An explicit path gets the same check;
  `python -m preventing_collapse.train ... --resume PATH --resume-ignore-config` overrides it.
- The `perf:` section is not part of that check: a checkpoint written under one speed tier can be
  resumed under another (a note is printed), and the weight files are interchangeable too.
- An end-of-epoch checkpoint continues at the next epoch. A mid-epoch checkpoint runs the batches that
  were left in that epoch, from a fresh shuffle, with the gradient-accumulation windows re-phased
  (details in `preventing_collapse/resume.py`).
- A resumed run writes to a new run directory and a new wandb run in the same group; its curves
  continue on the `trainer/global_step` axis. Resuming is not bit-exact (the random state is not saved).

### Seeds and determinism

Upstream pretraining sets no random seed (only the finetuner does), so two runs of the same config
differ in initialisation, shuffling, input noise and the row shuffle inside the loss. The config has a
top-level `seed` (default `null` = unseeded, i.e. upstream behaviour). `seed=<int>` seeds python, numpy
and torch at start-up in `preventing_collapse/train.py`; the value is logged with the config. Seeded
runs start identically (same first-batch loss, checked across two environments) but are not guaranteed
bit-identical to the end: CUDA kernels are left non-deterministic, and a resumed run reshuffles.
The seed is not applied by upstream's `physics_jepa.train_jepa` entry point.

## Speed (`perf:` settings)

The reference config trains at 3.32 s per step of 8 samples on the DGX Spark (GB10), about 46 hours
for 30 epochs. Profiling (`scripts/bench_step.py profile`) puts two thirds of the GPU time in PyTorch's
own `conv_depthwise3d` CUDA kernels, the 7x7x7 depthwise `Conv3d` of the nine 3D residual blocks
(58 % in their backward pass, 10 % forward). Data loading (0.4 %), the loss (9 ms), the optimizer step (3 ms)
and the tracking hooks (not measurable per step, 0.35 s per report) do not matter.

Speed options live in the `perf:` section of the config. They are **off by default**
(`configs/perf/reference.yaml`): the default config trains bit-identically to upstream's loop, and
`tests/test_perf.py` checks that. Two tiers are provided, selected by one override:

```bash
scripts/launch_train.sh perf=gb10_safe [other overrides]     # class b: fp32, round-off equivalent
scripts/launch_train.sh perf=gb10_fast [other overrides]     # class c: + fp16 autocast (GradScaler) + torch.compile
scripts/launch_train.sh perf.cudnn_benchmark=true            # any single flag
```

The `perf` section and the derived `perf_numerics_class` are part of the run config in wandb.
Checkpoints (`ConvEncoder_*.pth`, `last.pt`) are interchangeable between all settings, and a run
can be resumed under another tier. A seeded run sees the same data order and input noise under
every tier. The section is applied by `preventing_collapse.train` (what the launcher runs);
upstream's `physics_jepa.train_jepa` entry point and the probe ignore it (probe embeddings are
always computed on the reference path).

| flag | what it does | numerics |
| --- | --- | --- |
| `depthwise3d: conv2d` | evaluates the 7x7x7 depthwise `Conv3d` as a grouped cuDNN `conv2d` over (channel, frame) pairs (`DepthwiseConv3dAs2d`); same parameters, same `state_dict` | **b** with `depthwise3d_group_width: 1` |
| `depthwise3d_group_width: n` | merges n channels per cuDNN group, zero-filled cross weights; lets cuDNN use the tensor cores | **c** in fp32 (the conv then runs in TF32); under `amp` it is covered by the autocast change |
| `amp: fp16` / `bf16` | autocast for encoder and predictor; the loss is computed in fp32. fp16 uses a `GradScaler` (state in `last.pt`; `amp_init_scale`, `amp_growth_interval`), installed by the trainer mixin without editing upstream's loop | **c**; bf16 is not for collapse experiments, see "Mixed precision" |
| `compile: true` | `torch.compile` of the encoder / predictor forward (works on aarch64; 50-110 s compile time at start-up, again for the first validation pass) | **c** (measured, see below) |
| `cudnn_benchmark`, `channels_last` | cuDNN autotuning; channels-last memory format | b; no gain here |
| `cudnn_tf32`, `matmul_precision` | TF32 switches of torch | c |

Numerics classes: **a** bit-identical to the reference path; **b** the same arithmetic up to fp32
round-off; **c** a different arithmetic.

**Which tier for what.** `gb10_safe` is the default for experiments: it is the reference computation.
`gb10_fast` (fp16) is 3.5x faster than safe; its evidence and limits are in "Mixed precision" below.
Read that section before using it for a run whose point is the behaviour near collapse.

### First 150 batches from initialisation (real pipeline)

Seeded runs through `scripts/launch_train.sh` on real data (seed 0, 150 batches of 8, then a full
validation pass of 222 batches; `WANDB_MODE=offline`, 2026-11-26), compared with
`scripts/compare_runs.py` at identical steps (`docs/perf/pipeline_compare_2026-11-26.txt`).
Deviations are the largest relative difference to the reference run over all report rows (steps 0,
25, ..., 125) and the validation row.

**What this check covers, and what it does not.** It measures speed, and it shows that the tiers run
the same experiment (same batches, same first-batch loss). As evidence for the *numerics* of the
class-c tiers it is weak: the run starts from initialisation, where the residual branches are scaled
by 1e-6 and contribute almost nothing, and it makes only 5 optimizer updates, so agreement with the
reference is close to automatic. The evidence that matters for mixed precision is in the next
section.

| | reference | `gb10_safe` | `gb10_fast` (fp16) | `gb10_fast perf.amp=bf16` | bf16, `perf.compile=false` |
| --- | --- | --- | --- | --- | --- |
| numerics class | a | b | c | c | c |
| s / step (8 samples) | 3.327 | 2.218 | 0.627 | 0.624 | 1.121 |
| samples / s | 2.41 | 3.61 | 12.76 | 12.82 | 7.14 |
| speed-up | 1.00 | 1.50 | 5.31 | 5.33 | 2.97 |
| validation pass (with `compile`: includes compiling the eval graph once) | 164 s | 169 s | 91 s | 68 s | 98 s |
| peak CUDA memory | 12.3 GB | 12.3 GB | 6.0 GB | 6.0 GB | 7.4 GB |
| GPU clock / power (median) | 611 MHz / 11.7 W | 611 MHz / 11.5 W | 611 MHz / 8.8 W | 611 MHz / 9.4 W | 611 MHz / 10.9 W |
| peak CPU zone, guard freezes | 60.8 C, 0 | 62.7 C, 0 | 61.7 C, 0 | 63.7 C, 0 | 64.7 C, 0 |
| `train/loss` deviation | - | 3.4e-7 | 6.2e-6 | 5.0e-5 | 4.3e-5 |
| `train/{repr,std,cov}_loss` | - | 4.3e-7, 2.5e-7, 5.0e-6 | 3.8e-5, 2.4e-5, 2.4e-4 | 3.8e-4, 2.0e-4, 2.6e-3 | 4.0e-4, 1.9e-4, 3.3e-3 |
| `train/grad_norm` | - | 7.9e-6 | 7.2e-4 | 3.5e-3 | 2.7e-3 |
| `repr/train/{ctx,pred}/erank` | - | 1.3e-6, 8.2e-6 | 7.7e-5, 2.3e-4 | 4.1e-4, 1.4e-3 | 3.5e-4, 2.3e-3 |
| `val/loss`, `val/cov_loss` | - | 1.7e-7, 9.1e-7 | 3.5e-7, 3.0e-5 | 5.6e-5, 2.1e-3 | 2.0e-5, 2.3e-3 |
| `repr/val_pooled/{ctx,pred}/erank` | - | 1.1e-6, 4.7e-6 | 1.0e-4, 1.8e-4 | 7.0e-4, 4.7e-3 | 6.3e-4, 5.3e-3 |
| per epoch (1618 steps + validation) | 1.54 h | 1.04 h | 0.31 h | 0.30 h | 0.53 h |
| **30 epochs (projected)** | **46.2 h** | **31.3 h** | **9.2 h** | 9.0 h | 15.9 h |

The projections are `1618 * s/step + validation`, from these 150-step runs; no full epoch was run
under a tier. With `compile` add roughly 2 minutes once per run for compilation (the first step
took 50-110 s in the benchmark, depending on batch size). All runs started from the same weights and
saw the same batches (first-batch loss equal to all printed digits between reference and safe).
(The two bf16 runs predate the fix that upcasts hooked activations before pooling, so their
`repr/val_pooled` values were averaged in bf16.)

Cross-tier checkpoints were exercised on the real pipeline too: a `gb10_safe` run stopped after
10 batches was resumed with `--resume perf=gb10_fast` (then bf16), stopped again after 10 more, and
finished under the reference settings (`logs/train_2026-11-26_11-0{6,7,8}-*.log`). A resume under
another tier is recorded in the run config (`resume.perf_changed`, `perf_at_save`, `perf_now`), and
`last.pt` carries the GradScaler state and the scale of its pending gradients, so fp16 runs can be
resumed as fp16 or as any other tier (unit-tested, and one fp16 run resumed on the real pipeline, see
the next section).

### Mixed precision: where it is safe

`scripts/grad_bias_check.py` compares, at fixed weights, the full gradient of 8 real batches under
a mixed-precision tier with the gradient under `gb10_safe` (same batches, same row shuffle in the
loss; rows in `docs/perf/grad_bias_check_2026-11-26.jsonl`). Both fast variants use conv2d with
group width 4 and no `compile`. Three states:

- **healthy**: the 4-epoch baseline checkpoint (token std 1.0, effective rank 127 of 128);
- **collapsed**: that checkpoint trained 300 further steps with `std_coeff=0 cov_coeff=0` (one
  update per step, lr 1e-3; `gb10_safe`). Collapse confirmed before measuring: token std 1.01 ->
  0.004, token effective rank 122 -> 6, prediction loss 1.95 -> 1e-4, `std_loss` 0.008 -> 0.989;
- **collapsed, full loss**: the same weights with the normal coefficients (2 / 40 / 2), i.e. the
  gradient that has to pull the model out of collapse.

| state | dtype | gradient rel. deviation (mean / max over batches) | cosine to safe gradient (min) | bias statistic (1 = noise, 2.83 = one systematic vector) | error cosine between batches | loss terms: largest deviation | pooled repr metrics: largest deviation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| healthy | bf16 | 8.9e-2 / 1.2e-1 | 0.9930 | 1.04 | 0.012 | 2.9e-3 (`std_loss_x`) | 2.0e-3 |
| healthy | fp16 | 2.0e-2 / 6.2e-2 | 0.9981 | 1.02 | 0.136 | 3.5e-4 (`std_loss_y`) | 2.0e-4 |
| collapsed, sim only | bf16 | 1.37e-1 / 1.38e-1 | 0.9912 | 2.83 | 0.998 | **4.8e-2** (`repr_loss`, signed +4.6e-2) | **1.2** (pooled std 4.8e-5 read as 1.0e-4; participation ratio 26.5 as 6.9) |
| collapsed, sim only | fp16 | 8.5e-3 / 8.6e-3 | 0.99996 | 2.82 | 0.994 | 1.7e-3 (`cov_loss_x`), `repr_loss` 6.7e-4 | 1.1e-2 |
| collapsed, full loss | bf16 | 5.9e-2 / 6.1e-2 | 0.9981 | 2.81 | 0.988 | 4.8e-2 (`repr_loss`), total loss 7.6e-5 | 1.2 |
| collapsed, full loss | fp16 | 3.5e-3 / 3.6e-3 | 0.999994 | 2.75 | 0.935 | 1.7e-3 (`cov_loss_x`), total loss 1.1e-6 | 1.1e-2 |

For scale: in the healthy state the gradients of two batches are uncorrelated (cosine -0.005,
`|g_i - mean| / |mean|` = 2.7), so an error of 2-9 % with independent direction per batch
disappears in the minibatch noise. In the collapsed state all batches give the same gradient
(cosine 1.000, spread 0.3-0.7 %), and the mixed-precision error is the same vector for every batch:
it does not average out. There bf16 changes the gradient by 6-14 % and the prediction loss by 5 %
in one direction, and the pooled statistics computed from bf16 activations are wrong by a factor
of two. fp16 has the same kind of systematic error, 16x smaller (0.35-0.85 %).

**The GradScaler's scale: headroom, not accuracy.** Upstream's loop divides the loss by the 32
accumulation steps before `backward()`, so with torch's default scale (65536) a micro-batch's
half-precision backward pass effectively runs at 2048 and many activation gradients underflow to
exactly zero. The table repeats the measurement with the loss divided by 32, as in training, for
four starting scales (`docs/perf/grad_bias_check_fp16-scales_2026-11-26.jsonl`); "zeros" is the
largest fraction of exactly-zero entries of an activation gradient in any layer.

| state | 65536 (torch default; before) | **65536 x 32 / 4 (default now)** | 65536 x 32 | 65536 x 32 x 16 |
| --- | --- | --- | --- | --- |
| initialisation: zeros / deviation / bias statistic | 100 % / 5.2e-4 / 2.35 | 98.7 % / 5.2e-4 / 2.34 | 74 % / **non-finite gradients** | 17 % / non-finite |
| healthy: zeros / deviation / bias statistic | 1.5 % / 2.02e-2 / 1.02 | 0.25 % / 2.02e-2 / 1.02 | 0.07 % / 2.02e-2 / 1.02 | 0.005 % / **non-finite** |
| collapsed, sim only | 100 % / 8.55e-3 / 2.82 | 100 % / 8.54e-3 / 2.82 | 99.9 % / 8.54e-3 / 2.82 | 48 % / 8.54e-3 / 2.82 |
| collapsed, full loss | 73 % / 3.49e-3 / 2.75 | 19.6 % / 3.48e-3 / 2.75 | 7.7 % / 3.49e-3 / 2.75 | 0.8 % / **non-finite** |

Two findings. (1) A larger scale removes the underflow, but the gradient error does **not** change:
its size, its cosine and its bias statistic are the same to three digits at every finite scale, in
every state. The exactly-zero entries are entries too small to matter for the total, and the
systematic fp16 error in the collapsed state is **not** caused by gradient underflow; what remains
is the half-precision rounding of the forward activations (the prediction loss itself, a forward
quantity, is off by +5.5e-4 on average and at most 6.7e-4 over the batches in the collapsed state). The scaler cannot remove it.
(2) The overflow limit is close: making up for the whole division (65536 x 32) gives non-finite
parameter gradients at initialisation, and a further factor 16 does so in the healthy and the
recovering state. `make_grad_scaler` therefore starts at 65536 x accumulation steps / 4 (finite in
all four states, eight times torch's default; `perf.amp_init_scale` overrides it) and keeps
torch's growth interval of 2000 clean updates. That is longer than a 30-epoch run (about 1500
updates), so the scale stays at its start value unless an overflow halves it. The measurements
above show a larger scale buys no gradient accuracy, so letting it climb would only cost skipped
updates; `perf.amp_growth_interval` changes this, and `perf/grad_scale` and
`perf/grad_scaler_skipped_steps` show what happened in a run.

An fp16 run was also interrupted and resumed on the real pipeline (`gb10_fast`, 2 accumulation
steps and a growth interval of 10 updates to make the scale move within 80 batches; logs
`logs/train_2026-11-26_17-5{3,4}-*.log`): the scale went 131072 -> 65536 (one skipped update in
the first 10, at the start-of-training gradient peak; this run used the earlier default 65536 x
accumulation steps) -> 131072 at the step-39 checkpoint; `--resume` restored scale 131072, growth
counter and the skipped-update count (1), the loss continued (18.7 at batch 20, 11.5 at 40, 9.7 at
70), the scale grew to 262144 with one more skipped update, and the run ended with exit status 0.

**Tier against seed, from trained weights.** Four continuations of the 4-epoch checkpoint
(encoder and predictor weights loaded, fresh optimizer, constant lr 3e-4, 809 batches = half an
epoch = 25 optimizer updates, then a full validation pass): `gb10_safe` and `gb10_fast` (fp16), each
with seeds 1 and 2 (the seed fixes data order and input noise; the same seed gives both tiers the
same batches). "Seed spread" is |seed 1 - seed 2| within a tier, "tier difference" is
|safe - fp16| at the same seed.

| metric (after the 809 batches) | safe s1 | safe s2 | fp16 s1 | fp16 s2 | seed spread (safe / fp16) | tier difference (s1 / s2) |
| --- | --- | --- | --- | --- | --- | --- |
| `val/loss` | 6.1899 | 6.1985 | 6.1899 | 6.1989 | 8.6e-3 / 9.0e-3 | 5.3e-5 / 4.0e-4 |
| `val/repr_loss` | 1.9085 | 1.9067 | 1.9081 | 1.9064 | 1.8e-3 / 1.7e-3 | 3.7e-4 / 2.6e-4 |
| `val/std_loss` | 0.011863 | 0.011758 | 0.011889 | 0.011768 | 1.1e-4 / 1.2e-4 | 2.6e-5 / 9.3e-6 |
| `val/cov_loss` | 0.94921 | 0.95740 | 0.94908 | 0.95767 | 8.2e-3 / 8.6e-3 | 1.3e-4 / 2.7e-4 |
| `repr/val_pooled/ctx/std_mean` | 0.078219 | 0.077824 | 0.078231 | 0.077829 | 4.0e-4 / 4.0e-4 | 1.2e-5 / 5.0e-6 |
| `repr/val_pooled/ctx/std_min` | 0.069583 | 0.067416 | 0.069549 | 0.067432 | 2.2e-3 / 2.1e-3 | 3.4e-5 / 1.6e-5 |
| `repr/val_pooled/ctx/erank` | 82.11 | 83.39 | 82.00 | 83.36 | 1.28 / 1.35 | 0.10 / 0.03 |
| `repr/val_pooled/ctx/pr` | 32.95 | 34.40 | 32.82 | 34.38 | 1.45 / 1.55 | 0.13 / 0.03 |
| `repr/val_pooled/pred/erank` | 39.58 | 39.94 | 39.56 | 39.94 | 0.36 / 0.38 | 0.02 / 0.002 |
| probe, ridge (mean): alpha / zeta R2 | 0.8655 / 0.4825 | 0.8627 / 0.4857 | 0.8654 / 0.4830 | 0.8630 / 0.4860 | 2.8e-3 / 3.2e-3 (safe) | 3.1e-4 / 5.1e-4 (largest) |
| probe, ridge (mean): mean R2 | 0.67396 | 0.67416 | 0.67420 | 0.67446 | 2.0e-4 / 2.6e-4 | 2.4e-4 / 3.0e-4 |
| probe, kNN (mean): mean R2 | 0.5849 | 0.5877 | 0.5841 | 0.5869 | 2.8e-3 / 2.8e-3 | 7.7e-4 / 8.1e-4 |
| probe, ridge (meanstd): zeta / mean R2 | 0.7437 / 0.8413 | 0.7544 / 0.8461 | 0.7438 / 0.8413 | 0.7549 / 0.8465 | 1.1e-2 / 4.8e-3 (safe) | 5.8e-4 / 3.7e-4 (largest) |
| probe, held-out combinations, ridge (mean): mean R2 | 0.4020 | 0.3983 | 0.4023 | 0.3981 | 3.7e-3 / 4.2e-3 | 3.3e-4 / 1.4e-4 |
| probe features: effective rank | 3.749 | 3.667 | 3.749 | 3.669 | 0.082 / 0.080 | 2.8e-4 / 2.8e-3 |

(Probes: clean inputs, `ft.num_epochs=5` for the upstream head, which is not used here; full table
in `docs/perf/tier_vs_seed_2026-11-26.txt`. The paired bootstrap of safe against fp16 at the same
seed gives differences of at most 0.001 in every R2.)

On every validation loss and pooled collapse statistic the tier difference is 4 to 200 times
smaller than the seed spread, and so it is on the probe, with one exception that is a tie: the
mean R2 of the mean-pooling ridge probe, where seed spread and tier difference are both 2-3e-4,
two orders of magnitude below what the probe resolves. Speed in these runs: 2.22 / 2.33 s/step (safe) against 0.62 s/step
(fp16), validation 170 s against 62-87 s; GradScaler scale 65536 throughout, no skipped update;
peak CPU zone 70.5 C, no guard freeze.

**What this supports.** `gb10_fast` is fp16. In the healthy regime its error is noise far below
minibatch noise and its training outcome is indistinguishable from the safe tier's at the level
of seed-to-seed variation (those four runs used the scaler's earlier start, torch's 65536; by the
table above the gradient error is the same at the current one). In a collapsed state its error is
systematic, below 1 % of the gradient, comes from the forward pass and is not removed by the
scaler; **no collapse or recovery trajectory was trained under fp16**, so for an experiment whose
result is *whether or when* a model collapses, fp16 is supported by the one-step measurements
above and not by an end-to-end comparison: run such experiments under `gb10_safe`, or confirm one
of them under both tiers first. `perf.amp=bf16` remains selectable but should not be used for this
project: 6-14 % systematic gradient error and wrong pooled diagnostics in the collapsed state.
The comparison above covers 25 optimizer updates at one learning rate, two seeds.


### What each option does (benchmark)

`scripts/bench_step.py time`: the real model and loss, synthetic inputs of the real shape, batch
8, forward + backward + optimizer step, 6 timed steps after 3 warm-up steps, `cuda.synchronize()`
around the timed region; 2026-11-26, torch 2.15.0+cu132, cuDNN 9.26. "Gradient deviation" is from
`bench_step.py onestep`: relative L2 difference of the full gradient to the reference path for one
real batch with the weights of the 4-epoch baseline checkpoint (the reference repeated: exactly 0).
In every row the GPU reported 611 MHz (median and maximum) and 8-14 W, as in the reference: no
variant made the clock or the power rise.

| variant | s/step | samples/s | speed-up | class | gradient deviation |
| --- | --- | --- | --- | --- | --- |
| reference | 3.312 | 2.42 | 1.00 | a | 0 |
| `cudnn_benchmark` | 3.308 | 2.42 | 1.00 | b | 0 (same algorithms chosen) |
| `channels_last` | 23.3 | 0.34 | 0.14 | b | not measured |
| `matmul_precision=high` (TF32 matmul) | 3.172 | 2.52 | 1.04 | c | 4.3e-4 |
| `cudnn_tf32=false` | 3.389 | 2.36 | 0.98 | c | 1.4e-3 |
| `amp=bf16` | 3.162 | 2.53 | 1.05 | c | not measured alone |
| `amp=fp16` (GradScaler) | 3.166 | 2.53 | 1.05 | c | not measured alone |
| `compile` | 2.959 | 2.70 | 1.12 | c | 3.1e-4 |
| **`depthwise3d=conv2d` (= gb10_safe)** | 2.285 | 3.50 | 1.45 | **b** | **2.4e-6** |
| ... + `cudnn_benchmark` | 2.178 | 3.67 | 1.52 | b | not measured |
| ... + `channels_last` | 2.341 | 3.42 | 1.41 | b | not measured |
| ... + `matmul_precision=high` | 2.002 | 4.00 | 1.65 | c | not measured |
| ... + `compile` | 1.675 | 4.78 | 1.98 | c | 3.1e-4 |
| ... group width 2 / 4 / all (fp32, TF32 conv) | 2.168 / 2.073 / 1.560 | 3.69 / 3.86 / 5.13 | 1.53 / 1.60 / 2.12 | c | - / 3.4e-4 / 3.7e-4 |
| ... + `amp=bf16` | 1.618 | 4.94 | 2.05 | c | 6.4e-2 |
| ... + `amp=fp16` | 1.530 | 5.23 | 2.17 | c | not measured |
| conv2d, group width 2 / 4 / 8 / all + `amp=bf16` | 1.365 / 1.089 / 1.219 / 1.101 | 5.86 / 7.35 / 6.56 / 7.26 | 2.43 / 3.04 / 2.72 / 3.01 | c | - / 6.5e-2 / - / - |
| conv2d, group width 4 + `amp=fp16` | 1.089 | 7.34 | 3.04 | c | 5.5e-3 |
| conv2d, width 4, bf16 + `channels_last` / + `matmul_precision=high` | 1.064 / 1.087 | 7.52 / 7.36 | 3.11 / 3.05 | c | not measured |
| **conv2d, width 4, bf16 + `compile` (= gb10_fast with `perf.amp=bf16`; fp16 has the same speed on the pipeline)** | 0.603 | 13.26 | 5.49 | **c** | **5.8e-2** |
| ... + `cudnn_benchmark` | 0.631 | 12.68 | 5.25 | c | not measured |
| conv2d, all channels in one group + `matmul_precision=high` (fp32 with TF32 everywhere) | 1.422 | 5.63 | 2.33 | c | not measured |

(That row was measured alone in its process, 8 timed steps. In the first sweep, in a process that had
already compiled two other variants and hit torch's recompilation limit, the same settings took
0.719 s/step. The `compile` (2.959) and conv2d + `compile` (1.675) rows come from that sweep and may be
pessimistic for the same reason.)

Reading the numbers:

- **The reference path is itself a TF32 computation.** PyTorch enables TF32 in cuDNN by default,
  and the ordinary convolutions of the model (stem, downsampling) use it: switching it off changes
  the gradient by 1.4e-3. Class b therefore means "the same arithmetic as the reference to fp32
  round-off", which is a tighter statement than the reference's own distance from exact fp32.
  `DepthwiseConv3dAs2d` runs its cuDNN calls with TF32 off in forward and backward (a custom
  autograd function; the flag is read when a kernel runs, and the backward kernels run later),
  because the native kernel it replaces is plain fp32. Without that the replacement would be a
  TF32 one (3e-4).
- **`compile` is class c by measurement**, not by construction: its gradient differs from eager mode
  by 3.1e-4, the size of a TF32 change (with `cudnn_tf32=false` the compiled and the eager path
  agreed to the three digits printed, which points at cuDNN choosing other algorithms for the
  compiled graph; not investigated further).
- **bf16 vs fp16**: equally fast in the fast configuration (0.624 vs 0.627 s/step on the pipeline);
  fp16 is 4-16x closer to the fp32 gradient depending on the state (table above). fp16 needs a
  GradScaler and can overflow where bf16 cannot; a skipped update halves the scale, which is logged
  per epoch (`perf/grad_scale`, `perf/grad_scaler_skipped_steps`).
- **Chaotic growth.** A one-step difference at round-off level does not stay there:
  `bench_step.py trace` trains 60 optimizer steps (batch 8, an update every step, real batches,
  from the seeded initialisation). The reference repeated is bit-identical (loss trace and final
  weights). gb10_safe: loss trace within 3.0e-4 relative (mean 4.5e-5), final weights differ by
  2.2 % of the distance the weights moved. The bf16 fast variant without / with compile: loss within 2.8e-3 /
  3.5e-3 (mean 6.6e-4 / 1.2e-3), final weights 7.8 % / 7.9 % of the update.
  For scale: the reference itself, started from initial weights multiplied by `1 + 1e-7 * N(0,1)`,
  drifts just as far as gb10_safe (loss within 5.7e-4, mean 6.4e-5; final weights 2.6 % of the
  update), so the safe tier's drift is the amplification of round-off, not a different computation.
  In the real pipeline (one update per 32 batches) the drift over 150 batches is far smaller, see the
  table above.

### Batch size, accumulation, loss, hooks, validation

- **Physical batch size is not a free speed-up, and it buys almost nothing here.** The VICReg
  variance / covariance terms are computed per physical batch (5 chunks of its 196 * B tokens), so
  `train.batch_size` changes the objective, not only the speed. Measured samples/s at batch
  8 / 16 / 32 / 64: reference 2.42 / 2.42 / 2.39 / not run (the 64 would need about 100 GB of the
  121 GB unified memory), gb10_safe 3.50 / 3.85 / 3.90 / not run, the bf16 fast variant without compile 7.35 /
  7.65 / 7.29 / 7.36, with compile 12.8 (pipeline) / 14.0 / 13.0 / 13.3 (benchmarked in bf16; fp16 not
  repeated at other batch sizes). Peak CUDA memory scales with
  the batch: 12.7 GB (fp32) and 6.0-7.7 GB (bf16) at 8, 50.6 / 25-31 GB at 32, 51-61 GB at 64 (bf16).
  The GPU is saturated at batch 8; keeping batch 8 x 32 accumulation costs nothing measurable (the
  optimizer step is 3 ms).
- **Loss**: 9 ms forward + backward for the VICReg loss on the (8, 128, 14, 14) embeddings, 0.3 % of
  the reference step. **Hooks**: a step with the tracker's forward hooks and gradient-norm hook
  took 3.306 s vs 3.317 s without (noise); the collapse diagnostics cost 0.35 s once per report.
- **Validation** (164 s per pass, 3 % of a reference epoch) is model forward time: 0.72 s per batch
  in the benchmark, 0.74 s in the run. `gb10_safe` does not speed it up (the native forward kernel
  is not the slow part: 0.75 s); bf16 does (0.42 s), bf16 + compile more (0.22 s; 98 s and 68 s per
  pass in the runs above). A larger validation batch would change the reported `val/*` losses for
  the same reason as above, so it is not offered.

### Tried, not useful

- `channels_last` (3D): sends the depthwise Conv3d to cuDNN's depthwise path, 7x slower than the
  native kernel (23.3 s/step); with the conv2d form it changes nothing.
- cuDNN autotuning (`cudnn_benchmark`): no effect on the reference, 5 % with the conv2d form, at the
  price of run-to-run reproducibility (the seeded reference is bit-reproducible on this machine).
- autocast alone (bf16 / fp16): 5 %; the native depthwise kernel does not get faster in half precision.
- A hand-written or batch-norm-based LayerNorm, FFT-based weight gradients for the depthwise conv,
  a hybrid of native forward and cuDNN backward: measured in isolation, slower or not worth a
  second replaced layer.
- `torch.compile` with `gb10_safe`: 1.675 s/step in the benchmark, but class c (see above) and the
  strict convolution has to stay outside the compiled graph, which splits it into many small ones.

The low GPU clock (611 of 3003 MHz, about 11 W, no throttle reason) is a machine-level condition
outside this repository; these settings multiply with whatever fixing it gains.

Reproduce: `scripts/thermal_guard.sh --log logs/guard_bench.log -- .venv/bin/python scripts/bench_step.py time|onestep|trace|profile|parts ...`
(`--help` lists the variants); raw rows are appended to `logs/bench_step.jsonl`. The measurements quoted
in this README are kept in `docs/perf/`: all benchmark rows of 2026-11-26 (the first sweep includes
three failed `channels_last` rows, a bug in the benchmark's model preparation that was fixed before the
later rows), the profiler tables, the `compare_runs.py` output for the pipeline runs, the gradient-bias
rows, the tier-vs-seed table, and the `probe_results.json` files behind the Probing section.

## Probing (evaluation of a frozen encoder)

Representation quality is judged by regressing the simulation parameters of `active_matter`
(alpha, zeta) from the frozen encoder's features. One command computes everything for one encoder:

```bash
scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/ConvEncoder_<epoch>.pth 'wandb.tags=[probe]'
scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/last.pt        # a resume checkpoint works too
scripts/launch_probe.sh --seed 43 --noise 0,1.0 'wandb.tags=[probe]'         # random encoder (null reference)
scripts/launch_probe.sh --checkpoint CKPT --shuffle-labels                   # control: permuted training labels
tmux attach -t jepa-probe                                                    # logs/probe_<date>.log, logs/guard_<date>.log
uv run --no-sync python scripts/compare_probes.py A/probe_results.json B/probe_results.json [--null]
```

`launch_probe.sh` is `launch_train.sh --entry preventing_collapse.probe`: the same start-up checks
in the foreground (dataset, paths, checkpoint fits the model, wandb login), thermal guard, tmux and
`.env` handling, one heavy job at a time. It writes `<head dir>/probe_results.json` (paths relative
to the repository), fills the wandb run summary (`headline/...`, `heldout/...`, `features/...`,
`upstream_head/...`) and logs the table below as `probe/results_table`. A full run takes 36
minutes for two input conditions and 20 for one, almost all of it the encoder pass (14 minutes per
condition for the 16650 windows); with cached embeddings 4 minutes.

### What is computed

The frozen encoder's (128, 14, 14) feature map of every 4-frame window (stride 1) of the train,
valid and test files is stored once per input-noise condition, together with the trajectory each
window comes from and its parameters. Everything else is computed from that cache:

- **Headline: closed-form ridge and kNN regression** on features standardised with the training
  statistics (fit on train; penalty / k chosen per target on valid; reported on test). R2 per
  target and their mean, each with a **95 % interval from a bootstrap over the 26 test
  trajectories** (the 74 windows of a trajectory overlap and share one label, so windows are not
  independent samples and resampling windows would understate the uncertainty).
- **Poolings**: `mean` (128 features; the headline), `meanstd` (mean and standard deviation over
  positions, 256), `grid2` (2 x 2 regional means, 512), `grid7` (7 x 7, 6272); `--poolings mean,flatten`
  would add the whole map (25088, dual-form ridge; implemented and unit-tested, not run on real data).
- **Held-out parameter combinations**: all trajectories of all three splits are regrouped with a
  fixed seed (`--heldout-seed`, default 0) so that 9 of the 45 (alpha, zeta) combinations are never
  seen by the fit (`heldout_combination_split`: whole combinations to test, 15 % of the remaining
  trajectories to model selection, no trajectory in two folds). In the official splits every
  valid / test combination also occurs in training, so the standard number measures recognition
  of seen parameter values on new trajectories; this one measures interpolation between them.
- **Input-noise conditions** (`--noise`): by default clean inputs (`ft.noise_std`, upstream's
  choice) and, for a checkpoint, the noise level it was pretrained with (`train.noise_std` of its
  run): clean inputs are a distribution shift for an encoder trained on noisy ones.
- **Collapse diagnostics of the probe features** (`features/<condition>/<split>/...`): effective
  rank, participation ratio, RankMe (`rankme`, `rankme_centered`), per-dimension std (mean, min) and the
  median `|mean| / std`, from
  `preventing_collapse/repr_metrics.py`, so the probe score and the state of the representation
  sit in one run.
- **No-encoder floor** (`raw_statistics`): the same ridge / kNN on the per-channel mean and standard
  deviation of the *raw input clips* (plus their log magnitude and squares, 66 features). Computed
  once per dataset and noise condition and cached in `<cache_path>/raw_statistics/`;
  `--raw-baseline-only` computes just this.
- **SGD head on raw and on standardised features**: upstream's head optimisation (below)
  re-implemented on tensors (`probe_eval.sgd_linear_head`).
- **Upstream trained head** (first condition): `JepaFinetuner`'s own head, trained by upstream's
  loop, with per-epoch `probe/upstream_head/{train,val}/...` curves. Kept for fidelity with the
  upstream protocol and labelled as such: **it is scale-confounded** (see the reference numbers)
  and must not be used to rank methods.

Embedding caches live in `<cache_path>/embeddings/<run dir>__<file>__<condition>__<key>/`. `key`
hashes the encoder weights actually loaded, the dataset files (names and sizes), the input noise
and the dataset / model settings (`key.json`); a directory without its `COMPLETE` marker is
discarded. Not covered by the key: the code that computes the embeddings beyond `CACHE_FORMAT`,
and dataset content changed in place without a change of file size. The wandb run
(`job_type="probe"`, group of the pretraining run) records the checkpoint path and hash, the
pretraining run's wandb id and git commit, and whether the checkpoint equals the encoder in `last.pt`.

### Reference numbers and what this probe can resolve (2026-11-26)

**Headline metric: ridge on mean-pooled features, clean inputs, test split, reported as R2 with its
trajectory-bootstrap interval, and for a comparison of two encoders as the paired
trajectory-bootstrap interval of the difference.** Beside it, always: ridge on mean+std pooling, the
held-out-combination numbers, the random-encoder band and the raw-statistics floor. The paired
interval covers the sampling of test trajectories only; it says nothing about how much an encoder
would change with another pretraining seed.

Encoders: the 4-epoch baseline checkpoint (`...baseline-4ep-setup-check_2026-11-26_00-47-11/ConvEncoder_3.pth`,
pretraining run phf3sgc2, trained with input noise 1.0) and three randomly initialised encoders
(seeds 42, 43, 44) as a null band. 12950 / 1776 / 1924 windows from 175 / 24 / 26 trajectories.
R2 on the test split with the 95 % trajectory-bootstrap interval; "random" is the mean over the
three seeds with their range; "difference" is trained minus the mean random encoder with its
paired-bootstrap interval. Code: commit 3a314ff plus the working tree recorded in each run's
`code_state.patch`; raw results in `docs/perf/probe_*.json`, table by `scripts/compare_probes.py`.

**Clean inputs (upstream's condition)**

| probe (pooling) | | alpha R2 | zeta R2 | mean R2 |
| --- | --- | --- | --- | --- |
| **ridge (mean)**, headline | trained | 0.853 [0.76, 0.89] | 0.495 [0.31, 0.57] | 0.674 [0.57, 0.70] |
| | random | 0.870 (0.844..0.890) | 0.497 (0.453..0.550) | 0.683 (0.665..0.697) |
| | difference | -0.017 [-0.07, +0.02] | -0.001 [-0.08, +0.08] | -0.009 [-0.05, +0.03] |
| **kNN (mean)**, headline | trained | 0.867 [0.76, 0.92] | 0.324 [0.07, 0.44] | 0.596 [0.46, 0.65] |
| | random | 0.891 (0.878..0.903) | 0.396 (0.374..0.411) | 0.643 (0.639..0.647) |
| | difference | -0.024 [-0.06, -0.00] | -0.072 [-0.15, +0.00] | -0.048 [-0.09, -0.01] |
| ridge (meanstd) | trained | 0.937 [0.87, 0.97] | 0.766 [0.65, 0.82] | 0.852 [0.79, 0.88] |
| | random | 0.942 (0.941..0.942) | 0.793 (0.777..0.805) | 0.867 (0.859..0.874) |
| | difference | -0.005 [-0.01, -0.00] | -0.026 [-0.06, +0.00] | -0.016 [-0.03, -0.00] |
| kNN (meanstd) | trained | 0.930 [0.86, 0.97] | 0.693 [0.51, 0.77] | 0.812 [0.71, 0.85] |
| | random | 0.945 (0.933..0.955) | 0.625 (0.587..0.685) | 0.785 (0.767..0.820) |
| ridge (grid2) | trained / random | 0.868 / 0.880 | 0.536 / 0.522 | 0.702 / 0.701 |
| ridge (grid7) | trained / random | 0.805 / 0.833 | 0.422 / 0.443 | 0.613 / 0.638 |
| SGD head, standardised features (mean) | trained | 0.813 [0.72, 0.85] | 0.453 [0.25, 0.55] | 0.633 [0.52, 0.67] |
| | random | 0.857 (0.827..0.875) | 0.452 (0.382..0.523) | 0.654 (0.625..0.675) |
| upstream trained head = SGD head on raw features (mean), **scale-confounded** | trained | 0.637 [0.47, 0.71] | 0.315 [0.11, 0.41] | 0.476 [0.34, 0.53] |
| | random | 0.766 (0.752..0.775) | 0.169 (0.123..0.209) | 0.468 (0.447..0.492) |
| | difference | -0.129 [-0.24, -0.06] | +0.146 [+0.02, +0.31] | +0.008 [-0.04, +0.06] |
| held-out combinations: ridge (mean) | trained / random | 0.542 / 0.488 (0.415..0.537) | 0.203 / 0.245 (0.105..0.327) | 0.373 [0.08, 0.50] / 0.366 (0.321..0.419) |
| held-out combinations: kNN (mean) | trained / random | 0.689 / 0.687 | 0.113 / 0.133 | 0.401 [0.16, 0.50] / 0.410 (0.369..0.450) |
| held-out combinations: ridge (meanstd) | trained / random | 0.826 / 0.831 | 0.769 / 0.778 | 0.798 [0.70, 0.84] / 0.804 (0.787..0.823) |
| **no encoder: ridge on raw input statistics** (floor) | - | 0.978 [0.96, 0.99] | 0.831 [0.74, 0.87] | 0.905 [0.86, 0.92] |
| no encoder: kNN on raw input statistics | - | 0.935 [0.87, 0.97] | 0.831 [0.73, 0.87] | 0.883 [0.84, 0.90] |
| no encoder, held-out combinations: ridge / kNN | - | 0.915 / 0.805 | 0.833 / 0.760 | 0.874 [0.82, 0.90] / 0.782 [0.70, 0.82] |
| predict the training-label mean | either | -0.002 | -0.004 | mse_norm 0.894 |
| control: ridge / kNN (mean), permuted training labels | trained | 0.006 / 0.008 | 0.001 / -0.023 | 0.003 / -0.008 |

**Input noise 1.0 (the trained encoder's pretraining condition; random: seed 42 only)**

| probe (pooling) | | alpha R2 | zeta R2 | mean R2 |
| --- | --- | --- | --- | --- |
| ridge (mean) | trained | 0.314 [0.07, 0.41] | 0.014 [-0.21, 0.03] | 0.164 [-0.01, 0.20] |
| | random 42 | 0.506 | -0.005 | 0.251 |
| | difference | -0.192 [-0.30, -0.12] | +0.019 [-0.01, +0.05] | -0.087 [-0.15, -0.04] |
| kNN (mean) | trained / random 42 | 0.069 / 0.308 | 0.011 / 0.015 | 0.040 / 0.162 |
| ridge (meanstd) | trained | 0.569 [0.35, 0.65] | 0.178 [-0.08, 0.24] | 0.374 [0.19, 0.42] |
| | random 42 | 0.702 | 0.140 | 0.421 |
| | difference | -0.133 [-0.22, -0.09] | +0.038 [-0.07, +0.14] | -0.048 [-0.11, -0.00] |
| held-out combinations: ridge (mean) / (meanstd) | trained | -0.635 / 0.134 | -0.474 / -0.013 | -0.555 / 0.060 |
| | random 42 | -0.115 / 0.232 | -0.426 / 0.040 | -0.270 / 0.136 |
| **no encoder: ridge on raw input statistics** (floor) | - | 0.930 [0.84, 0.99] | 0.748 [0.60, 0.81] | 0.839 [0.76, 0.88] |
| no encoder: kNN on raw input statistics | - | 0.896 [0.79, 0.95] | 0.443 [0.13, 0.57] | 0.670 [0.50, 0.73] |
| no encoder, held-out combinations: ridge | - | 0.780 | 0.733 | 0.756 [0.64, 0.81] |

(The no-encoder rows come from `--raw-baseline-only`, run after the probe runs listed below; those
runs' own files and wandb tables predate the row. `docs/perf/probe_raw-statistics-baseline_2026-11-26.json`.)

Probe features (mean pooling, train split): clean, trained: effective rank 3.8 of 128,
participation ratio 2.3, std mean 0.14, median |mean|/std 1.9; clean, random: effective rank
2.5 / 3.2 / 4.0, median |mean|/std 4.9 / 3.5 / 4.9. With noise 1.0: effective rank 94.7 (trained)
and 94.2 (random 42).

Online runs (tags `probe`, `setup-check`; https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/<id>):
trained `dnkfscuc`, random 42 `w3ue1wf0`, random 43 `ca67i03t`, random 44 `9emofsr3`. (The runs
`i9ig8wth` and `lca4gq8g` are the first version of the probe, upstream head and an unstandardised
least-squares fit only.)

What these numbers say:

- **The 4-epoch encoder is not better than a random one** on any headline metric: clean
  differences are inside or at the edge of their intervals and slightly negative; with the input
  noise it was trained on, it is clearly *worse* than the random encoder for alpha (-0.19).
  The pretraining run's prediction loss was still at chance level, so this is the expected null
  result; it also means no positive result has been produced with this probe yet.
- **The parameters can be read off the raw inputs without any encoder.** A ridge fit on the
  per-channel mean and standard deviation of the input clip gives 0.98 / 0.83 (alpha / zeta), above
  every encoder probe here, including mean+std pooling (0.94 / 0.77 trained, 0.94 / 0.79 random),
  and it keeps that on unseen parameter combinations (0.92 / 0.83). alpha and zeta set the
  amplitude of the field fluctuations, and amplitudes are enough. Consequences: (i) the mean+std
  probe largely reads fluctuation amplitude that any convolutional stack passes through, so on that
  probe a method shows learning only **above the random-encoder band** (0.859-0.874 mean R2), and
  even the band is below the floor; (ii) a high probe score is not by itself evidence of a learned
  representation on this dataset; (iii) the encoders, trained or random, currently *lose*
  information the input statistics carry.
- **Mean pooling throws away most of what is known about zeta.** Adding the per-channel standard
  deviation over positions raises zeta from 0.50 to 0.77 (0.94 for alpha), for the random encoder
  as well, and holds up on unseen parameter combinations (0.77), where mean pooling drops to 0.20.
  Finer spatial grids do not help (grid2 +0.03, grid7 worse; 2 x 2 or 7 x 7 kNN is poor). The
  information is in the spread of the activations, not in their layout, and since a random
  encoder has it too, it is a property of the input statistics the architecture passes through.
- **The upstream trained head is scale-confounded.** Its optimisation is reproduced exactly by
  `sgd_linear_head` on raw features (0.637 / 0.315 both ways); it stops far from the optimum of
  the same linear model (0.853 / 0.495), and standardising the features closes most of that gap
  (0.813 / 0.453). On the raw features it reports a "significant" zeta advantage of the trained
  encoder (+0.146 [+0.02, +0.31]) and an alpha disadvantage (-0.129) that both disappear with
  standardisation or a closed-form fit: they reflect the scale and offset of the features (median
  |mean|/std 1.9 against 3.5-4.9), which is exactly what an anti-collapse term changes.
- **Noise.** Probing with input noise 1.0 lowers everything (alpha 0.85 -> 0.31, zeta to zero under
  mean pooling) for both encoders. The noise is as large as or larger than the signal: the
  per-channel standard deviation of a clean input clip is 0.002 for the concentration channel and
  0.31-0.50 for the other ten, and 1.00 / 1.05-1.15 once noise of std 1.0 is added. That the
  encoders' features carry little under noise is therefore likely a property of the noise level;
  the raw statistics still give 0.93 / 0.75, because a per-channel variance averages the noise out
  over 200 000 values. The clean condition remains the headline; the noisy one shows whether an
  encoder has become robust to the noise it was trained with (this one has not).
- **Controls.** With permuted training labels every probe is at zero; the mean predictor is at zero.

**Resolution.** Two things limit what difference between two methods this probe can call real.
(1) The test set has 26 trajectories: the paired trajectory bootstrap of a difference between two
encoders has a 95 % half-width of about 0.04-0.07 in mean R2 for the mean-pooling ridge probe
(0.04 for alpha, 0.08-0.14 for zeta) and about 0.015 for the meanstd ridge probe (0.01 alpha,
0.03 zeta). (2) Encoders that differ only in their random seed differ by up to 0.03 in mean R2
(0.05 alpha, 0.10 zeta) with mean pooling and 0.014 (0.001 alpha, 0.03 zeta) with meanstd; this
is the spread among untrained encoders, the spread among trained runs of one method is not
measured yet. A difference between two methods should therefore exceed roughly **0.07 in mean R2
(0.15 in zeta) on the mean-pooling ridge probe, or 0.03 (0.05 in zeta) on the meanstd probe**,
before it is read as an effect, and should be confirmed by the paired interval from
`compare_probes.py` and, for anything near those sizes, by a second pretraining seed. The kNN
probe is less precise for zeta (interval half-width about 0.2 on its own) and is best used as a
check that a ridge difference is not an artefact of linearity. The held-out-combination numbers
have wider intervals still (45 trajectories, but 9 label values).

### What upstream's finetuner does (the "upstream trained head" row)

- **Encoder.** `--trained_model_path` is a file holding the encoder `state_dict` (the
  `ConvEncoder_<epoch>.pth` files; not `last.pt`). It is loaded strictly into a `ConvEncoder` built
  from `model.*` (a `module.` prefix is stripped). Without a path the encoder keeps its random
  initialisation. The encoder is **frozen**: `eval()`, `requires_grad=False`, `torch.no_grad()`.
  Nothing called "finetuning" updates it, also not with `ft.not_from_embeddings=true` (which only
  recomputes the embeddings in every step instead of storing them).
- **Embeddings.** The `context` clip (4 frames, 11 channels, 224 x 224; windows with stride
  `dataset.offset` = 1; `ft.noise_std` = 0, i.e. clean inputs although pretraining used noise 1.0)
  of every example of the **train** and **valid** splits is encoded once, in batches of
  `ft.batch_size`, and written as float32 HDF5 to `ft.embeddings_dir`; the files are then read back
  into memory. Upstream stores the raw feature map `(128, 14, 14)`: there is no pooling in the
  non-attentive path. The training loader shuffles and drops the last partial batch (12928 of the
  12950 windows are embedded); valid has 1776 windows, test 1924.
- **Labels.** `physical_params` are the HDF5 `scalars` in sorted key order without `L`, i.e.
  `[alpha, zeta]` (checked against the files: alpha in {-1..-5}, zeta in {1,3,..,17}; `stats.yaml`
  of the dataset only has field statistics). They are standardised with constants hard-coded in
  `BaseFinetuner`: means `[-3, 9]`, stds `[1.41, 5.16]`, the population statistics of that grid.
- **Head and loss.** `ft.task=regression`: `nn.MSELoss` over both standardised targets
  (`classification` / `binary_classification` use cross-entropy / BCE with accuracy and macro-F1).
  `ft.use_attentive_pooling=true` selects an `AttentiveClassifier` (one cross-attention query over
  the 196 tokens, then a linear layer); otherwise `ft.head_type` is `linear` (`RegressionHead`, one
  `nn.Linear`) or `mlp` (`RegressionMLP`, one hidden layer of 32).
- **Optimisation.** `Trainer.training_loop` on the stored embeddings: AdamW (`ft.lr` = 1e-3 in the
  fall26 config, which overrides the 1e-5 of `configs/ft/linear.yaml`; weight decay 0.01), cosine
  schedule to `min_lr` 0, `ft.num_epochs` = 100, batch 32 with gradient accumulation over 8 batches
  (`target_global_batch_size` defaults to 256), seed 42 (`finetune.py --seed`).
  `lr_scheduler_warmup_epochs: 2` has **no effect**: `train.py` multiplies it by the epoch length
  only for iterable datasets, so the warm-up is 0 steps. The same holds for pretraining.
- **Reported.** `train/loss` every `report_every` batches and `val/loss` after every epoch, both the
  MSE in standardised units averaged over the two targets. Nothing per target, no R2, no test split,
  no model selection: the result is the head after the last epoch.

### Deviations from upstream (decisions to confirm)

1. **Head input (bug fix, needed to run at all).** Upstream builds the linear / MLP head with
   `in_dim = embed_dim` (128) and feeds it the flattened map (128 * 14 * 14 = 25088 values): a shape
   error for every CNN config without attentive pooling, including the fall26 one. New key
   `ft.pooling`: `mean` (default) averages the map over its 14 x 14 positions, so the head has the 128
   inputs upstream constructs it with; `flatten` keeps the map and sizes the head to 25088 inputs.
2. **Zero rows (bug fix, upstream entry point).** Upstream sized the training-embedding file for
   all 12950 windows while its loader delivers 12928; the remaining 22 rows stayed all-zero
   embeddings with all-zero labels and were trained on. `physics_jepa.finetune` now writes exactly
   the rows it has. The probe entry point does not use that code path: it embeds every window in
   dataset order (12950 / 1776 / 1924), because the bootstrap and the held-out split need to know
   which trajectory a row belongs to.
3. **Everything under "What is computed" except the last item** is ours, not upstream's.
4. **Seeding.** The random-initialisation encoder is built right after seeding and the generators
   are re-seeded once the embeddings are available, so a run does not depend on a cache hit.

## Tracking (wandb)

Every entry point (pretraining, finetuning, the DISCO and MPP baselines) starts its run through one
function, `preventing_collapse.tracking.init_run(cfg, job_type=..., name=..., group=...)`. A new
experiment script should call it too instead of `wandb.init`; it then gets the same destination,
config and metrics.

Where runs go, highest precedence first:

1. environment variables `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_MODE`, `WANDB_RUN_GROUP`, `WANDB_NAME`
   (`WANDB_TAGS` adds tags). Set them in the shell or in `.env`; `launch_train.sh` passes them on.
2. the `wandb:` section of the config (`entity`, `project`, `mode`, `group`, `name`, `tags`),
   e.g. the override `wandb.mode=offline` or `'wandb.tags=[ablation]'`
3. defaults: entity `preventing-collapse`, project `experiment`, mode `online`; name and group from
   the entry point.

Online mode needs the login from the Training section. `WANDB_MODE=offline` writes runs to `wandb/`
for a later `uv run --no-sync wandb sync <dir>`;
`WANDB_MODE=disabled` or `--dry_run` turns tracking off.

Runs are organised by `job_type` (`pretrain`, `probe`, `finetune`, `baseline`) and `group`. A pretraining
run's group is its run name (`<dataset>-<frames>frames-<model>-<objective>-<train.run_name>`); a probe
(`preventing_collapse.probe`) or finetune (`physics_jepa.finetune`) run takes the group of the checkpoint
it loads (the checkpoint directory name without the date), so both appear together. Only DDP rank 0
creates a run.

What is logged (x-axis `trainer/global_step` = training batches processed):

| keys | meaning | when |
| --- | --- | --- |
| `train/loss`, `train/repr_loss`, `train/std_loss`, `train/cov_loss`, `train/{std,cov}_loss_{x,y}`, `train/lr`, `train/epoch` | every term of the objective, averaged since the last report (upstream) | every `train.report_every` steps |
| `train/grad_norm`, `train/grad_norm_max` | L2 norm of the accumulated gradient at `optimizer.step()` | same |
| `perf/step_time_s`, `perf/data_time_s`, `perf/compute_time_s`, `perf/data_frac`, `perf/steps_per_s`, `perf/samples_per_s` | wall-clock throughput; time waiting for the data loader vs. the rest of the step | same |
| `repr/train/{ctx,tgt,pred}/{std_mean,std_min,erank,pr,rankme,rankme_centered,corr_offdiag_abs}` | collapse diagnostics of the context / target embeddings and the prediction for the reported batch: per-dimension std, effective rank (exp of the entropy of the covariance spectrum), participation ratio, RankMe (Garrido et al. 2022: exp of the entropy of the singular values of the embedding matrix; `rankme` uncentred as in the paper, `rankme_centered` after removing the mean), mean absolute off-diagonal correlation | same |
| `val/*` losses, `val/time_s` | full validation pass (upstream) | every epoch |
| `repr/val/...`, `repr/val_pooled/...` | the same diagnostics over all tokens of the validation set, and over one spatially averaged vector per sample | every epoch |
| `sys/cpu_zone_max_c`, `sys/cpu_zone_peak_c`, `sys/cpu_zone_peak_run_c`, `sys/cuda_mem_{allocated,reserved}_gb`, `sys/cuda_max_mem_allocated_gb`, `sys/guard_paused_s_total`, `sys/guard_pauses_total` | hottest CPU thermal zone (now / peak since last report / peak of the run), torch CUDA memory, time frozen by the thermal guard | with every report |
| `trainer/global_step`, `trainer/epoch_progress`, `trainer/optimizer_updates` | progress | with every report |

GPU utilisation, power and temperature, CPU and RAM come from wandb's built-in system monitor
(`gpu.0.gpu`, `gpu.0.powerWatts`, `gpu.0.temp`, ...). On the DGX Spark it reports GPU memory as 0, hence
the `sys/cuda_mem_*` keys. `perf/*` is wall-clock time, so it includes time frozen by the guard
(`sys/guard_paused_s_total`). The run config holds the resolved experiment config plus `git`
(commit, branch, `dirty`, changed files), `env` (host, torch/CUDA versions, command line), `run`
(run directory, steps per epoch, accumulation steps, parameter counts), `seed` (`null` when unseeded),
the speed settings (`perf` and the derived `perf_numerics_class`, see Speed) and, for probe runs, `probe`
(checkpoint, pretraining run, embedding cache; see Probing).

Uncommitted code is recorded too: the run's files contain `code_state.patch`, the diff of tracked
files against the commit plus every untracked, non-ignored text file (at most 300 kB per file, 2 MB
in total; `git.code_state` in the config lists what was included, skipped or truncated). Git-ignored
files and `.env*` are never included. `git checkout <commit> && git apply code_state.patch`
restores the source of a run.

How to read the collapse diagnostics:

- `repr/train/*` is computed over the tokens (spatial positions) of one batch of 8 samples, so it is
  noisy and mostly reflects variation within a few samples. Use it for trends.
- `repr/val/*` pools all tokens of the validation set; `repr/val_pooled/*` uses one spatially averaged
  vector per validation sample and is the sample-level collapse signal (do different inputs get
  different embeddings?). A low effective rank or `std_min` near 0 there means collapse even if the
  token-level numbers look healthy.
- Validation uses the same input noise as training (`train.noise_std`), as upstream does, so
  `val/*` and `repr/val*` describe noised inputs.

To see what a run actually recorded, from the local files only:

```bash
uv run --no-sync python scripts/inspect_wandb_run.py [wandb/<run dir>]     # newest run by default
```

## Running the upstream scripts

All upstream launch scripts in `scripts/<dataset>/` source `scripts/env_setup.sh`
first. It still contains upstream's placeholder paths; edit it to point at this
repo and the dataset before using those scripts, e.g.

```bash
source /path/to/preventing-collapse/.venv/bin/activate
cd /path/to/preventing-collapse
export THE_WELL_DATA_DIR=/scratch/$USER/data   # parent dir containing active_matter/
```

The upstream `run_train_jepa.sh` scripts assume 8 GPUs (`torchrun --nproc_per_node=8`).
