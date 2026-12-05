# Running on NYU Torch (Slurm + Apptainer)

The `hpc/` folder runs this repository on Torch. The Python environment is built once into an
Apptainer overlay on scratch, and every job mounts it read-only. The scripts follow the Torch
getting-started notes from our earlier project: code in `$HOME`, everything heavy in `/scratch/$USER`,
`--account` on every job, never `--partition`, GPUs chosen with `--constraint`.

> **Status (2026-12-05): written but never run on Torch.** Only the scripts' decision logic has been
> tested, with stubs (`tests/test_hpc_scripts.py`), plus `hpc/smoke_test.py` on the workstation.
> Follow "First time" below by hand. Each step says what to check; paste the output back if a step fails.

## Files

| File | Where it runs | What it does |
| --- | --- | --- |
| `config.sh` | everywhere (sourced) | **The one file to edit**: account, e-mail, GPU types, image, paths, caches |
| `tmux.sh` | login node | opens or re-attaches the `preventing-collapse` tmux session |
| `sbatch.sh` | login node | `sbatch` with the account, e-mail and log folder filled in; use it for every job |
| `setup_env.sbatch` (+ `_build_env.sh`) | CPU job | builds the overlay: uv, Python 3.11, `uv sync --frozen` |
| `run.sbatch` | any job | runs any command in the container; continuation logic for chained jobs |
| `container.sh` | compute node | the single `apptainer exec` call (read-only overlay, `--nv` only if the job has a GPU) |
| `smoke_test.py` | any job | imports, paths, git, dataset, CUDA, depthwise Conv3d, optional `torch.compile` |
| `download_data.sh` | CPU job | downloads `active_matter` from Hugging Face to scratch |
| `train.sh` | GPU job | continues this run's newest checkpoint, starts the run if there is none, or exits if it is finished |
| `submit_train.sh` | login node | submits a training job, plus optional continuation jobs |
| `shell.sh` | login node, inside tmux | interactive shell in the container on a compute node (CPU or GPU) |

Layout on Torch (`hpc/config.sh` sets all of it; change `PC_SCRATCH` to move it):

```
~/preventing-collapse/                         the git clone: code only
/scratch/$USER/preventing-collapse/
├── env/          overlay.ext3, sif_path (image the overlay was built in), build_info.txt
├── logs/         every job's log: <job name>-<job id>.out
├── data/the_well/active_matter/data/{train,valid,test}/*.hdf5     THE_WELL_DATA_DIR=.../data/the_well
├── checkpoints/  run directories with ConvEncoder_*.pth and last.pt                JEPA_OUT_PATH
├── dataset_cache/  probe embedding caches                                          JEPA_CACHE_PATH
├── wandb/        local wandb run folders                                           WANDB_DIR
└── cache/        uv, Hugging Face, torch, triton, inductor, matplotlib, apptainer caches
```

`hpc/config.sh` exports `THE_WELL_DATA_DIR`, `JEPA_OUT_PATH` and `JEPA_CACHE_PATH`, which take
precedence over a `.env` in the clone, so no `.env` (and no `scripts/setup_local.sh`) is needed on Torch.
`scripts/launch_train.sh` and the thermal guard are for the workstation only; do not use them on Torch.

## First time, step by step

### 0. Log in and open tmux

```bash
ssh torch                                  # NetID password + Duo (+ NYU VPN off campus)
git clone git@github.com:rmateusc/preventing-collapse.git ~/preventing-collapse   # first time only
cd ~/preventing-collapse && git checkout hpc-torch-apptainer
hpc/tmux.sh                                # every step below runs inside this session
```

`hpc/tmux.sh` prints the name of the login node. If the SSH connection drops, ssh in again, run
`hpc/tmux.sh`, and you are back where you were, including any interactive job. The session lives on
one login node, and `login.torch.hpc.nyu.edu` may send you to another one. If `hostname` differs
from the name the script printed (it is also kept in `/scratch/$USER/preventing-collapse/tmux_host`),
try `ssh <that node>` from the node you landed on. Batch jobs keep running whatever happens to the
connection. tmux protects your shell, interactive jobs and `tail -f`.

The repository must be reachable from Torch: the clone needs a key on Torch (`ssh-keygen -t ed25519`,
then add `~/.ssh/id_ed25519.pub` to GitHub).

### 1. Account and paths

```bash
my_slurm_accounts                          # the project accounts you can use
show_slurm_qos                             # current per-user limits
ls /share/apps/images/ | grep -i cuda      # the image named in hpc/config.sh must be there
ls /share/apps/overlay-fs-ext3/ | head     # and the overlay template
```

Put the account into `hpc/config.sh` (`PC_ACCOUNT`), or add
`export SBATCH_ACCOUNT=<account>` to `~/.bashrc` on Torch. That is the only required edit. Check
the other values in that file too: e-mail (`$USER@nyu.edu`), GPU types, image, overlay size.

### 2. Build the environment, then smoke-test it on a GPU

```bash
setup=$(hpc/sbatch.sh --parsable hpc/setup_env.sbatch)
hpc/sbatch.sh --dependency=afterok:$setup --gres=gpu:1 --constraint=l40s --time=0:15:00 --job-name=pc-smoke \
    hpc/run.sbatch python hpc/smoke_test.py --compile
tail -f /scratch/$USER/preventing-collapse/logs/pc-setup-$setup.out      # Ctrl-C stops watching, not the job
```

The build is a CPU job (8 cores, 32 GB, at most 3 h). Expect 30-90 minutes; most of it is the
~7 GB torch / CUDA wheel set written through `--fakeroot`. It ends with `[build] python 3.11...,
torch 2.15.0+cu132` and the overlay's free space. A failed build can be resubmitted as is: finished
steps are skipped. `--rebuild` starts from an empty overlay.

Check in the smoke-test log (`pc-smoke-<id>.out`): every line `[ok  ]`, apart from the dataset,
which is not there yet. Lines to report back in any case:
- `git`: the tracker records the commit and the diff of every run. Without git in the image those
  are missing (the run still works).
- `C compiler` / `torch.compile`: needed only for `perf=gb10_fast`.
- `depthwise Conv3d fwd+bwd`: time per call. On the workstation (GB10, capped clock) it is 16 ms.
  This is the layer that dominates a training step, so the ratio gives a first speed estimate.

Harmless lines in the build log: `INFO: User not listed in /etc/subuid, trying root-mapped namespace`.

### 3. Data (~52 GB)

Either download it on Torch (CPU job, compute nodes have internet):

```bash
hpc/sbatch.sh --cpus-per-task=4 --mem=16G --time=8:00:00 --job-name=pc-download hpc/run.sbatch hpc/download_data.sh
```

or copy the workstation's copy through the data transfer node (from the workstation; Duo prompts):

```bash
ssh <netid>@dtn.torch.hpc.nyu.edu mkdir -p /scratch/<netid>/preventing-collapse/data/the_well/active_matter
rsync -avP ~/rafael/datasets/data <netid>@dtn.torch.hpc.nyu.edu:/scratch/<netid>/preventing-collapse/data/the_well/active_matter/
```

Expected: 45 / 16 / 21 HDF5 files in train / valid / test, which is what the workstation has. If
the course provides a shared copy, point `THE_WELL_DATA_DIR` at its parent folder in `hpc/config.sh`,
and add that folder to `PC_BIND` if it is outside `/scratch/$USER`.

Scratch files unread for 60 days are purged. Copy whatever must survive somewhere else; re-downloading
the data is the recovery plan.

### 4. Logins (once)

Tracking is online by default (wandb entity `preventing-collapse`, see the main README). Log in from
an interactive CPU job. Login nodes are not for running Python.

```bash
hpc/shell.sh                               # inside tmux; waits for a CPU allocation, then a container shell
hostname                                   # a compute node, not a login node
wandb login                                # writes ~/.netrc on Torch; jobs read it from there
hf auth login                              # optional; token goes to $HF_HOME on scratch
exit
```

Alternatively run with `WANDB_MODE=offline` (export it before submitting, or put it in
`~/.bashrc`), and later sync the run folders in `/scratch/$USER/preventing-collapse/wandb/` with
`wandb sync`.

### 5. Pipeline dry run (GPU, < 40 min)

The whole chain on real data: wrapper, container, start-up checks, 200 training steps, one
validation pass, checkpoints, wandb.

```bash
hpc/submit_train.sh --gpu l40s --time 0:40:00 --name pc-dryrun --fresh \
    train.num_epochs=1 +train.steps=200 train.report_every=20 train.run_name=hpc-dryrun 'wandb.tags=[smoke]'
```

While it runs, and after:

```bash
srun --jobid=<id> --overlap nvidia-smi                                   # GPU utilization (see below)
tail -n 40 /scratch/$USER/preventing-collapse/logs/pc-dryrun-<id>.out    # last line: [run] ... exit status 0
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ReqMem,TotalCPU        # host RAM actually used
```

Check `perf/step_time_s` and `perf/data_frac` in the wandb run. The log only has the tqdm bar and losses; for
an offline run, `scripts/inspect_wandb_run.py <folder in /scratch/$USER/preventing-collapse/wandb/>` in a CPU job
shows what was recorded.
- **s/step** on this GPU type gives the time for the full run: 30 epochs × 1618 steps × s/step,
  plus about 30 validation passes. Set `--time` to that plus 25%, at most 2 days, and add
  `--chain` if it does not fit in one job.
- **`perf/data_frac`** is the fraction of each step spent waiting for data. The upstream data loader
  uses 4 workers (fixed in `physics_jepa/data.py`). On the workstation's slow, clock-capped GPU it
  was 0.4%. On a fast GPU the loader may become the bottleneck, which shows up as a high data fraction
  and low GPU utilization.
- **GPU utilization**: Torch cancels GPU jobs whose average utilization stays low for 2 hours.
  We saw a cancel below 60% and a warning e-mail below 75% on an H200. If the dry run sits well
  below that, do not start the long run: use the GPU type with the highest utilization, or raise the
  number of data-loader workers first (a code change, not made yet).
- **MaxRSS**: the training jobs request 64 GB of host RAM. Lower it if the dry run used much less
  (smaller jobs start sooner); raise it after `OUT_OF_MEMORY`.

### 6. Real runs

```bash
hpc/submit_train.sh --time 1-00:00:00 --chain 1 perf=gb10_safe seed=0 train.run_name=baseline-seed0
```

- Overrides are the same as with `scripts/launch_train.sh` on the workstation (README "Training",
  "Speed"). `perf=gb10_safe` is the reference arithmetic up to fp32 round-off (numerics class b) on
  any GPU. The tiers were measured on the GB10, so their speed-ups on Torch GPUs are unknown.
- **Give every experiment its own `train.run_name`.** The run name is how a resubmission finds
  "its" checkpoint.
- Defaults: GPU `l40s|a100|h100` (whichever is free first; `--gpu h100` to pin one type), 8 CPUs,
  64 GB, 1 day. wandb records the GPU model with each run, and the job log's first lines name it.
  Timings from different GPU types belong in separate columns.

**How resuming works.** `last.pt` is written every 100 steps and at the end of every epoch (main
README, "Checkpoints and resuming"). A job that hits its time limit, is preempted, or loses its node
therefore loses at most 100 steps. Recovery means submitting **the same command again**.
`hpc/train.sh` runs the start-up checks with `--resume auto` and then:

| finds | does |
| --- | --- |
| a checkpoint of this run (same run name, same config) | continues it (`--resume auto`) |
| no checkpoint of this run | starts it |
| the run already finished all epochs | nothing; exit 0 |
| a checkpoint of this run name with a different config (other seed, lr, ...) | stops, listing the differences |
| any other failed check (dataset, GPU, wandb login, out_path) | stops, with the message |

`--fresh` always starts a new run directory. An explicit `--resume PATH` is passed through unchanged.
`--chain N` queues the resubmissions in advance. Each one waits for the previous job to end and
continues only after `TIMEOUT`, `PREEMPTED` or `NODE_FAIL`. After a finished, failed or cancelled
job it exits within seconds, so an unneeded continuation costs one queue slot and an e-mail.

### 7. Probe a checkpoint

```bash
hpc/sbatch.sh --gres=gpu:1 --constraint=l40s --cpus-per-task=8 --mem=64G --time=2:00:00 --job-name=pc-probe \
    hpc/run.sbatch python -m preventing_collapse.probe configs/train_activematter_fall26.yaml \
    --checkpoint /scratch/$USER/preventing-collapse/checkpoints/<run dir>/ConvEncoder_29.pth 'wandb.tags=[probe]'
```

Arguments are the same as for `scripts/launch_probe.sh` (main README, "Probing"). Results go to
`probe_results.json` in the probe's output folder and to wandb.

### 8. Get results off scratch

Scratch is not backed up. From the workstation, copy just the small result files and keep the
folder structure:

```bash
rsync -avm --include='*/' --include='probe_results.json' --include='config*.yaml' --exclude='*' \
    <netid>@dtn.torch.hpc.nyu.edu:/scratch/<netid>/preventing-collapse/checkpoints/ results/torch/
```

## Everyday commands

```bash
hpc/tmux.sh                                # back into the session after a reconnect
squeue --me                                # PD = waiting, R = running; --start for estimated starts
squeue --me -o "%.10i %.20j %.2t %.10M %.12l %.25R"   # with the reason a job waits
tail -f /scratch/$USER/preventing-collapse/logs/<name>-<id>.out
srun --jobid=<id> --overlap nvidia-smi     # GPU use of a running job
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ReqMem,ExitCode
scancel <id>                               # scancel the continuations of a chain too
hpc/shell.sh --gpu l40s --time 1:00:00     # interactive debugging on a GPU; exit as soon as you are done
```

Any one-off command in the container, as a batch job:
`hpc/sbatch.sh --cpus-per-task=4 --mem=16G --time=0:30:00 --job-name=pc-x hpc/run.sbatch <command>`
(e.g. `pytest tests` for the CPU test suite, or `python scripts/compare_probes.py ...`).

## Rules that matter here

- Login nodes: editing, git, `sbatch`, logs. Python and downloads run in jobs
  (`hpc/container.sh` refuses to start outside a job).
- CPU work (environment build, download, analysis) goes in CPU jobs. A GPU job should keep the GPU busy.
- The overlay is read-only in jobs. To change the environment, change `pyproject.toml` / `uv.lock` in
  git, wait until no job of this project is running (a writable open fails while one is), and
  resubmit `hpc/setup_env.sbatch`. Never `uv sync` inside a job; `/ext3/env.sh` sets `UV_NO_SYNC`.
- The editable install points at `~/preventing-collapse`. If the clone moves, rebuild with `--rebuild`.
- Keep jobs at 2 days or less (`gpu48` QoS allows 16 GPUs at once, `gpu168` only 4). Use `--chain` for longer runs.

## Open points, to settle on the first real test

- **Image.** `cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif` was chosen because the earlier project found
  git and other tools in it. torch 2.15's PyPI wheel brings its own CUDA 13.2 runtime and nothing
  here compiles CUDA code, so the image's CUDA version should not matter. The driver must support
  CUDA 13; the earlier project saw driver 610 on the GPU nodes. If the smoke test shows a problem,
  try `PC_SIF=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif` with `--rebuild` (it
  probably has no git).
- **`--fakeroot`** worked for the earlier project's builds; if Torch refuses it for this account,
  the build step fails at the `apptainer exec` line.
- **Data-loader throughput and the GPU-utilization rule** (step 5). This is the most likely real problem.
- **Overlay size**: 15 GB template, one venv of about 7-8 GB. The build log prints the free space.
- `sacct` must work inside jobs for `--chain`. If it does not, a continuation runs anyway, and
  `hpc/train.sh` then still resumes or exits correctly.
