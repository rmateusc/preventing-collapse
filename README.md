# preventing-collapse

Final project for Deep Learning (Fall 2026): designing an anti-collapse criterion
for a JEPA trained on The Well `active_matter` dataset. See `project.pdf`.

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
  `sysmon.py`), resumable checkpoints (`resume.py`) and the training entry point (`train.py`)
- `scripts/setup_local.sh`, `scripts/launch_train.sh`, `scripts/thermal_guard.sh`,
  `scripts/inspect_wandb_run.py`, `.env.example`
- `tests/`, a CPU-only test suite (`uv run --no-sync pytest tests`, about 30 s)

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

Behaviour that differs from upstream: all runs go to one wandb project (see Tracking) instead of
`physics-jepa` / `physics-jepa-seeds` / `disco-inference` / `mpp-baseline`; runs whose `out_path`
contains `seed` get the tag `seeds` instead of a separate project. A tracked run also stops at the
start, with a clear error, if `out_path` is not writable (upstream fails at the first checkpoint).

## Setup

Install [uv](https://docs.astral.sh/uv/) and create the environment. Python 3.11
is pinned via `.python-version`; `uv sync` downloads it if needed, installs every
dependency from `uv.lock`, and installs `physics_jepa` in editable mode.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen        # exactly the versions in uv.lock; plain `uv sync` also works
```

The default PyPI `torch` wheel bundles its own CUDA runtime on Linux x86_64 and on Linux aarch64
(verified on a DGX Spark / NVIDIA GB10: `torch 2.15.0+cu132`, driver 580), so no system CUDA
toolkit is needed, only a recent NVIDIA driver. Check with:

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The upstream trainer needs a CUDA GPU (it calls `torch.cuda.set_device(0)`); there is no CPU fallback.

### Portability

- Everything is installed by uv from PyPI as pinned in `uv.lock`; no extra wheel index, no conda, no
  system CUDA packages. The lock has wheels for Linux aarch64 and x86_64 (both with the bundled
  CUDA 13 runtime), macOS arm64 and Windows.
- Verified: Linux aarch64, DGX Spark (NVIDIA GB10), driver 580.178.04, Python 3.11.16, including a
  from-scratch replica (fresh copy of the tree, `uv sync --frozen`, the steps below, a short run).
- Not verified: Linux x86_64 / the course HPC cluster (same lock, but those wheels were not run by
  us; the NVIDIA driver there must support CUDA 13), multi-GPU `torchrun`, macOS / Windows (no CUDA,
  so training cannot run).
- Machine-specific pieces are confined to `.env` (paths), `scripts/launch_train.sh` (needs `tmux`)
  and `scripts/thermal_guard.sh` (reads `/sys/class/thermal`; harmless but pointless on a machine
  without the thermal problem). On a cluster, run the `uv run --no-sync python -m preventing_collapse.train ...`
  command from the Training section inside your batch script instead.

**Use `uv run --no-sync` (or `.venv/bin/python`) once the environment exists, and always while a
training run is active.** Plain `uv run` / `uv sync` re-installs `nvidia-cusparselt-cu13` into the
live environment every time: the aarch64 wheel on PyPI declares the platform tag `manylinux2014_sbsa`
in its metadata, which does not match its file name, so uv considers it out of date on each sync
(`uv sync -v` prints "Platform tags mismatch"). The files written are identical, but replacing a
CUDA library under a running job is not something to rely on. uv has no setting to skip that check
and torch pins this exact version, so the fix has to come from the wheel's publisher.

Log in to Hugging Face (needed to download The Well datasets):

```bash
uv run --no-sync hf auth login
```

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
uv run --no-sync wandb login          # once; or use WANDB_MODE=offline, see Tracking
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

Runs are organised by `job_type` (`pretrain`, `finetune`, `baseline`) and `group`. A pretraining run's
group is its run name (`<dataset>-<frames>frames-<model>-<objective>-<train.run_name>`); a finetune run
takes the group of the checkpoint it loads (the checkpoint directory name without the date), so both
appear together. Only DDP rank 0 creates a run.

What is logged (x-axis `trainer/global_step` = training batches processed):

| keys | meaning | when |
| --- | --- | --- |
| `train/loss`, `train/repr_loss`, `train/std_loss`, `train/cov_loss`, `train/{std,cov}_loss_{x,y}`, `train/lr`, `train/epoch` | every term of the objective, averaged since the last report (upstream) | every `train.report_every` steps |
| `train/grad_norm`, `train/grad_norm_max` | L2 norm of the accumulated gradient at `optimizer.step()` | same |
| `perf/step_time_s`, `perf/data_time_s`, `perf/compute_time_s`, `perf/data_frac`, `perf/steps_per_s`, `perf/samples_per_s` | wall-clock throughput; time waiting for the data loader vs. the rest of the step | same |
| `repr/train/{ctx,tgt,pred}/{std_mean,std_min,erank,pr,corr_offdiag_abs}` | collapse diagnostics of the context / target embeddings and the prediction for the reported batch: per-dimension std, effective rank (exp of the entropy of the covariance spectrum), participation ratio, mean absolute off-diagonal correlation | same |
| `val/*` losses, `val/time_s` | full validation pass (upstream) | every epoch |
| `repr/val/...`, `repr/val_pooled/...` | the same diagnostics over all tokens of the validation set, and over one spatially averaged vector per sample | every epoch |
| `sys/cpu_zone_max_c`, `sys/cpu_zone_peak_c`, `sys/cpu_zone_peak_run_c`, `sys/cuda_mem_{allocated,reserved}_gb`, `sys/cuda_max_mem_allocated_gb`, `sys/guard_paused_s_total`, `sys/guard_pauses_total` | hottest CPU thermal zone (now / peak since last report / peak of the run), torch CUDA memory, time frozen by the thermal guard | with every report |
| `trainer/global_step`, `trainer/epoch_progress`, `trainer/optimizer_updates` | progress | with every report |

GPU utilisation, power and temperature, CPU and RAM come from wandb's built-in system monitor
(`gpu.0.gpu`, `gpu.0.powerWatts`, `gpu.0.temp`, ...). On the DGX Spark it reports GPU memory as 0, hence
the `sys/cuda_mem_*` keys. `perf/*` is wall-clock time, so it includes time frozen by the guard
(`sys/guard_paused_s_total`). The run config holds the resolved experiment config plus `git`
(commit, branch, `dirty`, changed files), `env` (host, torch/CUDA versions, command line), `run`
(run directory, steps per epoch, accumulation steps, parameter counts) and `seed` (`null` when unseeded).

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
