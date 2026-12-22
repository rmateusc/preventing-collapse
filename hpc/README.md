# Running on NYU HPC Cloud Bursting (Slurm + Apptainer)

The course (DS-GA 1008, Fall 2026) requires **HPC Cloud Bursting** for all coursework, reached
through Open OnDemand at <https://ood.burst.hpc.nyu.edu/> (NYU VPN when off campus). Do not use
Torch for coursework. The `hpc/` scripts build the Python environment once into an Apptainer overlay
on scratch, and every job mounts it read-only. Everything per-user comes from `$USER`, so each
student runs the same commands with their own files, jobs and limits.

> **Status (2026-12-06):** steps 1-5 below have run on the cluster: environment build, GPU smoke
> test and data download on 2026-12-05 (see "Checked on the cluster"), logins on 2026-12-06. The dry
> run (step 6) and a full training run are still to come. New to the project? Accounts, GitHub key and
> wandb team come first: [`docs/setup.md`](../docs/setup.md) goes step by step.

## The cluster's rules (from the course page)

| | |
| --- | --- |
| Account | `ds_ga_1008_002-2026fa`, the same for every student. It is the default in `hpc/config.sh`. |
| Budget | **300 GPU hours per student** (18,000 minutes), plenty of CPU time |
| GPU jobs | partition `c12m85-a100-1`: 1 × A100 40 GB, 12 CPUs, 85 GB. (`c24m170-a100-2` has 2 GPUs; this code uses 1, so it would only double the cost.) |
| CPU jobs | partition `n2c48m24`: 24 CPUs, 23.5 GB |
| Interactive | partition `interactive`: 2 CPUs, **1.5 GB** |
| Time limits | none per partition (`sinfo`, 2026-12-05); the GPU-hour budget is the limit |
| **Idle GPU** | **a GCP instance whose GPU utilization was low over the previous 20 minutes is shut down** |

Consequences for these scripts:
- Environment build, data download and analysis run on the CPU partition, never on a GPU node.
- An instance that is shut down looks like a lost node (`NODE_FAIL`). Training writes `last.pt` every
  100 steps, and resubmitting the same command continues the run (see "Real runs").
- Measure GPU utilization in the dry run (step 6) before spending hours.

## Files

| File | Where it runs | What it does |
| --- | --- | --- |
| `config.sh` | everywhere (sourced) | account, partitions, image, paths, caches. Nothing to edit for Cloud Bursting. |
| `check_cluster.sh` | your terminal | read-only look at partitions, limits, GPU-hour use, images, scratch, network |
| `submit_setup.sh` | your terminal | submits the environment build, a GPU smoke test, optionally the data download |
| `sbatch.sh` | your terminal | `sbatch` plus account, log folder, e-mail; `--cpu` / `--gpu` pick the partition |
| `setup_env.sbatch` (+ `_build_env.sh`) | CPU job | builds the overlay: uv, Python 3.11, `uv sync --frozen` |
| `run.sbatch` | any job | runs any command in the container; continuation logic for chained jobs; notifications |
| `container.sh` | compute node | the single `apptainer exec` call (read-only overlay, `--nv` only if the job has a GPU) |
| `smoke_test.py` | any job | imports, paths, git, dataset, CUDA, depthwise Conv3d, optional `torch.compile` |
| `download_data.sh` | CPU job | downloads `active_matter` from Hugging Face to scratch |
| `train.sh` | GPU job | continues this run's newest checkpoint, starts it if there is none, exits if it is finished |
| `submit_train.sh` | your terminal | submits a training job, plus optional continuation jobs |
| `submit_svreg.sh` | your terminal | the SVReg experiments of issue #4: smoke, screens, full runs, probes (see "SVReg experiments") |
| `shell.sh` | your terminal | interactive shell in the container on a new node (CPU, or `--gpu`) |
| `status.sh` | your terminal | everything at once: queue, how recent jobs ended, progress, GPU use now, checkpoints, GPU hours |
| `notify.sh` | your terminal | sends a test push notification (`PC_NOTIFY_URL`) |
| `tmux.sh` | SSH login node only | keeps a shell alive across dropped SSH connections (not needed in OnDemand) |

Layout (`hpc/config.sh`; change `PC_SCRATCH` to move it):

```
~/preventing-collapse/                         the git clone: code only
/scratch/$USER/preventing-collapse/
├── env/            overlay.ext3, sif_path (image the overlay was built in), build_info.txt
├── logs/           every job's log: <job name>-<job id>.out
├── data/the_well/active_matter/data/{train,valid,test}/*.hdf5     THE_WELL_DATA_DIR=.../data/the_well
├── checkpoints/    run directories with ConvEncoder_*.pth and last.pt              JEPA_OUT_PATH
├── dataset_cache/  probe embedding caches                                          JEPA_CACHE_PATH
├── wandb/          local wandb run folders                                         WANDB_DIR
└── cache/          uv, Hugging Face, torch, triton, inductor, matplotlib, apptainer caches
```

`hpc/config.sh` exports `THE_WELL_DATA_DIR`, `JEPA_OUT_PATH` and `JEPA_CACHE_PATH`. These take
precedence over a `.env` in the clone, so no `.env` (and no `scripts/setup_local.sh`) is needed on the
cluster. `scripts/launch_train.sh` and the thermal guard are for the workstation only.

## First time, step by step

### 1. Open a terminal through Open OnDemand

1. Connect the NYU VPN if you are off campus. Open <https://ood.burst.hpc.nyu.edu/> and log in with
   your NetID. If the page misbehaves, try a private / incognito window.
2. Start a Jupyter session (Interactive Apps). Use account `ds_ga_1008_002-2026fa` and partition
   **`interactive`** (or the CPU partition `n2c48m24`), **not a GPU partition**: this session only
   submits and watches jobs. A GPU session would spend GPU hours and be shut down after 20 idle minutes.
   Give it a few hours.
3. Connect to it and open a terminal (JupyterLab: File → New → Terminal).

The terminal lives as long as the Jupyter session, including when the browser tab is closed.
Batch jobs keep running after the session ends. To check on them later, start a new session and
open a new terminal. tmux is not needed here.

### 2. Get the code

The repository is private, and GitHub does not accept passwords for git: give the cluster its own SSH
key first ([`docs/setup.md`](../docs/setup.md), step A2).

```bash
cd ~
git clone git@github.com:rmateusc/preventing-collapse.git     # first time only
cd ~/preventing-collapse
git checkout main && git pull
```

### 3. Look at the cluster (read-only, seconds)

```bash
hpc/check_cluster.sh
```

Paste the output back the first time. It shows the partitions' time limits and memory, your GPU-hour
use, whether the nodes have `apptainer` or `singularity`, which image the build will use, whether
`/scratch/$USER` exists, and whether this node reaches PyPI, GitHub, Hugging Face and wandb. If
`/scratch/$USER` does not exist, set `PC_SCRATCH` (in `~/.bashrc`: `export PC_SCRATCH=<somewhere
large>/preventing-collapse`) before going on.

### 4. Build the environment, smoke-test it, download the data

```bash
hpc/submit_setup.sh --download
```

This submits three jobs and prints their ids and log files:

| job | partition | takes | after |
| --- | --- | --- | --- |
| `pc-setup`: the environment | CPU | ~2 min (measured 2026-12-05) | |
| `pc-smoke`: GPU smoke test | GPU | a few minutes, plus node start | `pc-setup` succeeded |
| `pc-download`: `active_matter`, 49 GB | CPU | ~10 min (measured) | `pc-setup` succeeded |

Leave out `--download` if the course provides the data somewhere on the cluster. In that case set
`THE_WELL_DATA_DIR` to the folder that contains `active_matter/` (in `~/.bashrc`), and add it to
`PC_BIND` if it is outside `/scratch/$USER`.

Watch:

```bash
hpc/status.sh                  # queue, how each job ended, last log lines of failures
tail -f /scratch/$USER/preventing-collapse/logs/pc-setup-<id>.out     # Ctrl-C stops watching, not the job
```

The jobs do not depend on your OnDemand session: if it ends, open a new one and run `hpc/status.sh`.

What success looks like:
- `pc-setup-<id>.out` ends with `[build] python 3.11.x, torch 2.15.0+cu132 (CUDA runtime 13.2)`,
  the overlay's free space, and `[setup] done`. Near the top, `[setup] overlay opened writable ...`
  says whether this cluster needs `--fakeroot` (the script tries both).
- `pc-smoke-<id>.out`: every line `[ok  ]`, then `smoke test passed`. The dataset line is `warn` until
  the download has finished. The `depthwise Conv3d` time is the first speed figure for the A100
  (16 ms on the workstation's capped GB10).
- `pc-download-<id>.out` ends with 45 / 16 / 21 hdf5 files for train / valid / test.

If the build fails, run `hpc/submit_setup.sh` again: finished steps are skipped. `--rebuild` starts
from an empty overlay. Harmless lines in the build log: `INFO: User not listed in /etc/subuid, trying
root-mapped namespace`.

### 5. Logins (once)

Tracking is online by default (wandb entity `preventing-collapse`; you must be a member of it).
The OnDemand terminal is already a job on a compute node, so run the logins in the container right
there, once `pc-setup` has finished:

```bash
hpc/container.sh wandb login --host https://api.wandb.ai   # writes ~/.netrc; jobs read it from there
hpc/container.sh hf auth login     # optional; token goes to $HF_HOME on scratch
```

(`hpc/shell.sh` opens a container shell on a new node instead: `--cpu` for the CPU partition, `--gpu`
for an A100. Without either it uses the `interactive` partition, whose nodes have 1.5 GB of RAM.)

Alternatively run with `export WANDB_MODE=offline` before submitting, and later run `wandb sync`
on the folders in `/scratch/$USER/preventing-collapse/wandb/`.

### 6. Pipeline dry run (GPU, < 40 min, about 0.7 GPU hours)

The whole chain on real data: container, start-up checks, 200 training steps, one validation pass,
checkpoints, wandb.

Pasting long lines into the OnDemand terminal can break them (a line split in the middle of an
override submits a job without it). These lines are short on purpose:

```bash
a="train.num_epochs=1 +train.steps=200"
b="train.report_every=20 train.run_name=hpc-dryrun"
hpc/submit_train.sh --time 0:40:00 --name pc-dryrun --fresh $a $b
```

Once it runs, the log's `[run] command:` line must show all five settings. While it runs, and after:

```bash
hpc/status.sh                                                            # progress bar, GPU utilization now
tail -n 40 /scratch/$USER/preventing-collapse/logs/pc-dryrun-<id>.out    # last line: [run] ... exit status 0
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ReqMem                 # host RAM actually used
```

In the wandb run, check `perf/step_time_s`, `perf/data_frac` and the GPU utilization chart
(`gpu.0.gpu`). The log only has the tqdm bar and losses.
- **s/step** sets the cost of a full run: 30 epochs × 1618 steps × s/step, plus 30 validation
  passes. Compare that with the 300-hour budget before choosing the speed tier ([`docs/performance.md`](../docs/performance.md)).
- **GPU utilization and `perf/data_frac`** (the fraction of each step spent waiting for data).
  The upstream data loader has 4 workers, fixed in `physics_jepa/data.py`. On a fast GPU reading HDF5
  from network storage, it may not keep up. Low utilization gets the instance shut down after 20 minutes.
  If the dry run shows that, stop and send me the numbers: the fixes (more workers, copying the data to
  the node's local disk) are code changes that have not been made.

### 7. Real runs

```bash
hpc/submit_train.sh --time 12:00:00 --chain 1 perf=gb10_safe seed=0 train.run_name=<netid>-baseline-seed0
```

- Overrides are the same as with `scripts/launch_train.sh` on the workstation ([`docs/training.md`](../docs/training.md),
  [`docs/performance.md`](../docs/performance.md)). `perf=gb10_safe` is the reference arithmetic up to fp32 round-off on any GPU.
  The tiers' speed-ups were measured on the GB10 only.
- **Give every experiment its own `train.run_name`**, and include your NetID if you share the wandb
  project: a resubmission finds "its" checkpoint by run name, and wandb groups runs by it.
- Defaults: one A100, 8 CPUs, 64 GB host RAM, `--time 1-00:00:00`. Check the partition's time limit
  in `hpc/check_cluster.sh`. Each job of a chain can use its full `--time` of GPU hours.

**Resuming.** `last.pt` is written every 100 steps and at the end of every epoch ([`docs/training.md`](../docs/training.md),
"Checkpoints and resuming"). A job that hits its time limit, is preempted or shut down, or loses its
node therefore loses at most 100 steps. To recover, submit **the same command again**. `hpc/train.sh`
runs the start-up checks with `--resume auto` and then:

| finds | does |
| --- | --- |
| a checkpoint of this run (same run name, same config) | continues it (`--resume auto`) |
| no checkpoint of this run | starts it |
| the run already finished all epochs | nothing; exit 0 |
| a checkpoint of this run name with a different config (other seed, lr, ...) | stops, listing the differences |
| any other failed check (dataset, GPU, wandb login, out_path) | stops, with the message |

`--fresh` always starts a new run directory. An explicit `--resume PATH` is passed through unchanged.
`--chain N` queues the resubmissions in advance. Each one waits for the previous job to end and
continues only after `TIMEOUT`, `PREEMPTED` or `NODE_FAIL`. After any other end it exits within
seconds (a minute or two of a GPU node).

### 8. Probe a checkpoint

```bash
hpc/sbatch.sh --gpu --cpus-per-task=8 --mem=64G --time=2:00:00 --job-name=pc-probe \
    hpc/run.sbatch python -m preventing_collapse.probe configs/train_activematter_fall26.yaml \
    --checkpoint /scratch/$USER/preventing-collapse/checkpoints/<run dir>/ConvEncoder_29.pth 'wandb.tags=[probe]'
```

Arguments are the same as for `scripts/launch_probe.sh` ([`docs/probing.md`](../docs/probing.md)). Results go to
`probe_results.json` in the probe's output folder and to wandb.

### 9. Keep results

Scratch is not backed up. Download small result files (`probe_results.json`, `config.yaml`) with
OnDemand's Files app, or commit them into the clone. Keep checkpoints on scratch.

## SVReg experiments (issue #4)

`hpc/submit_svreg.sh` fixes the overrides, run names, tags and time limits of every run in the plan.
`--dry-run` before a subcommand prints the commands without submitting; `list` shows the experiment ids.
In an Open OnDemand terminal:

```bash
cd ~/preventing-collapse
git fetch && git checkout svreg && git pull
hpc/submit_svreg.sh --dry-run screen 2a     # look before you submit
```

**1. Smoke** (3 jobs, 200 steps each: SVReg on tokens / pooled / both; 30 min limit each):

```bash
hpc/submit_svreg.sh smoke
hpc/status.sh
```

Go on once all three logs end with `[run] ... exit status 0`.

**2. Screen 2a** (4 jobs, 6 epochs each, about 1.7 h per job: VICReg reference, SVReg tokens / pooled / both at lambda 10):

```bash
hpc/submit_svreg.sh screen 2a
```

**3. Watch.** `hpc/status.sh` for the queue, progress bars and GPU use. In wandb (project
`preventing-collapse/experiment`, filter by tag `svreg`), after each epoch's validation:
`repr/val/ctx/std_mean` (validation token std) and `repr/val_pooled/ctx/pr` (pooled participation
ratio), next to `repr/val_pooled/ctx/rankme`.

**Early kill:** after epoch 2, if `repr/val/ctx/std_mean < 0.05` **or** `repr/val_pooled/ctx/pr < 3`,
cancel the run:

```bash
scancel <job id>          # ids: hpc/status.sh or squeue --me
```

**4. Probe** every screen that finished (validation files only; default: the last saved epoch):

```bash
hpc/submit_svreg.sh probe $USER-svreg-pool-l10-6ep-s0
hpc/submit_svreg.sh probe $USER-vicreg-6ep-s0
hpc/submit_svreg.sh probe $USER-svreg-pool-l10-6ep-s0 1 3 5    # chosen epochs, one job each
```

The run name is the `train.run_name` the screen printed when it was submitted. Encoders are saved
after every second epoch, numbered from 0: a 6-epoch run has `ConvEncoder_{1,3,5}.pth`.

**5. Results table** (any machine with the environment and a wandb login; on the cluster as a CPU job):

```bash
hpc/sbatch.sh --cpu --time=0:10:00 --job-name=pc-table hpc/run.sbatch python scripts/svreg_results.py
```

**6. Screen 2b**, at the level picked from 2a (`2b-tok`, `2b-pool` or `2b-both`: lambda 1, lambda 100,
coordinate-axis directions; `2b-pool` and `2b-both` also `pool-t03-l10` / `both-t03-l10`, lambda 10 with
`train.svreg.target_std=0.3`), then probe as in step 4:

```bash
hpc/submit_svreg.sh screen 2b-pool
```

**7. Full runs** (30 epochs, 11 h limit, two continuation jobs queued behind each):

```bash
hpc/submit_svreg.sh full pool-l10 0 1 2       # one id, then the seeds
hpc/submit_svreg.sh probe $USER-svreg-pool-l10-s0
```

To cancel a full run, `scancel` its continuation jobs too (the submit line lists all ids).

**8. Final table only:** `hpc/submit_svreg.sh final-probe <run name>` evaluates on the **test**
split. Run it once per encoder that goes into the report, after every choice has been made.

Notes:
- Screen and full runs are submitted without `--fresh`: a preempted job is requeued and continues
  from `last.pt`, and typing the same command again continues or, for a finished run, does nothing.
  The smoke runs use `--fresh` (a new run directory each time).
- A 6-epoch screen (`...-6ep-s0`) and a 30-epoch run (`...-s<seed>`) of one id have different run
  names: they are different experiments, each with its own cosine schedule.
- A run that was continued has one run directory per start. `probe` looks for the encoder file in
  all of them, and stops if the same epoch exists twice (then pass the directory instead of the name).
- Jobs requeue themselves when preempted. A job whose script has started more than 1 + `PC_MAX_RESTARTS`
  times (`hpc/config.sh`, default 3) stops with an error. Failed attempts to bring up a spot node while
  the job waits are not counted. Probe jobs are submitted with `--no-requeue`.
- GPU hours: smoke about 0.3, screen 2a about 7, 2b about 5 (`2b-tok`) or 7 (`2b-pool`, `2b-both`), each full run 8-9.5.

## Knowing what your jobs do

Job e-mails did not arrive on Cloud Bursting (2026-12-05). Two replacements:

**`hpc/status.sh`** (read-only, a few seconds plus ~10 s per running GPU job) shows, in one go:
jobs waiting or running; every job of the last 2 days (`--days N`) and how it ended (`ok`, time
limit, node lost, failed, ...); for running jobs the progress bar and the GPU utilization right now
(5 samples); the last log lines of jobs that did not end well; the newest `last.pt` and how old it is
(rewritten every 100 steps: older than ~15 min while a job runs means it is stuck); your GPU and CPU
hours used of the limit.

**Push notifications.** Jobs run through `hpc/run.sbatch` (training, smoke test, download, probes)
post a message when they start and when they end (finished, failed, or stopped by Slurm), with the
log's last lines, to `PC_NOTIFY_URL`. Nodes reach the internet over HTTPS, so this works where e-mail
does not. Set it up once, in the OnDemand terminal:

1. Pick a service:
   - **ntfy** (phone, no account): install the ntfy app, subscribe to a topic with a long random name
     (e.g. from `openssl rand -hex 12`), URL `https://ntfy.sh/<that name>`. Anyone who knows the
     name can read the messages, so keep it unguessable.
   - **Slack** (a channel for the team): an incoming webhook, URL `https://hooks.slack.com/services/...`.
   - **Discord**: a channel webhook, URL `https://discord.com/api/webhooks/...`.
2. `echo 'export PC_NOTIFY_URL=<the URL>' >> ~/.bashrc`, then `source ~/.bashrc`. Not in
   `hpc/config.sh`: the URL is a secret and the file is in git.
3. `hpc/notify.sh` sends a test message. Jobs submitted from then on notify.

A message cannot come from a node that vanished (instance shut down): its job then just never
reports an end. With `--chain`, the continuation job's start message says `continues job <id>, which
ended NODE_FAIL`; otherwise `hpc/status.sh` shows it.

For training runs, wandb shows the run's state and GPU charts from any browser or the wandb app.

## Everyday commands

```bash
hpc/status.sh                                        # what everything is doing; start here
squeue --me                                          # --start for estimated start times
squeue --me -o "%.10i %.20j %.2t %.10M %.12l %.25R"  # with the reason a job waits
tail -f /scratch/$USER/preventing-collapse/logs/<name>-<id>.out
srun --jobid=<id> --overlap nvidia-smi               # GPU use of a running job
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ReqMem,ExitCode
scancel <id>                                         # scancel the continuations of a chain too
hpc/check_cluster.sh                                 # includes GPU hours used so far
hpc/shell.sh --gpu --time 1:00:00                    # interactive GPU debugging; exit as soon as you are done
```

Any one-off command in the container, as a batch job:
`hpc/sbatch.sh --cpu --time=0:30:00 --job-name=pc-x hpc/run.sbatch <command>`
(e.g. `pytest tests` for the CPU test suite, or `python scripts/compare_probes.py ...`).

## Rules that matter here

- The terminal is for git, submitting and reading logs. Python runs in jobs (`hpc/container.sh`
  refuses to start outside a job).
- CPU work goes on the CPU partition. A GPU job must keep its GPU busy from the start.
- The overlay is read-only in jobs. To change the environment, change `pyproject.toml` / `uv.lock` in
  git, wait until no job of this project is running (a writable open fails while one is), and run
  `hpc/submit_setup.sh --no-smoke` again. Never `uv sync` inside a job; `/ext3/env.sh` sets `UV_NO_SYNC`.
- The editable install points at `~/preventing-collapse`. If the clone moves, rebuild with `--rebuild`.

## Checked on the cluster (`hpc/check_cluster.sh`, 2026-12-05)

- Runtime `singularity-ce 4.5.0` (no `apptainer` command); the build image
  `cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif` and the overlay template exist.
- `/scratch/$USER` exists; `/home` and `/scratch` are the same NFS file system (65 TB, 95 % full).
- PyPI, GitHub, astral.sh, Hugging Face and wandb are reachable from a CPU node. `tmux` is not installed.
- Partition sizes and limits: see the table at the top.

First setup (`hpc/submit_setup.sh --download`, 2026-12-05):
- The overlay opens writable **without `--fakeroot`**. The install took under a minute, the whole
  setup job about 2 minutes.
- Smoke test passed on an `NVIDIA A100-SXM4-40GB` (capability 8.0): the driver runs torch's CUDA 13.2
  runtime; depthwise Conv3d fwd+bwd 4.0 ms (16 ms on the workstation's capped GB10); `torch.compile` works.
- Download: 45 / 16 / 21 files, 49 GB, in 9 minutes.
- Job e-mails did not arrive (see "Knowing what your jobs do").

## Open points, to settle on the first real test

- **Data-loader throughput vs. the 20-minute idle-GPU rule** (step 6): the most likely real problem,
  all the more because the data is read over NFS.
- `sacct` must work inside jobs for `--chain`. If it does not, a continuation runs anyway, and
  `hpc/train.sh` still resumes or exits correctly.

## Torch (not for coursework)

The same scripts run on Torch with these settings, e.g. in `~/.bashrc` there:

```bash
export SBATCH_ACCOUNT=<torch_pr_... account>            # my_slurm_accounts
export PC_ACCOUNT=$SBATCH_ACCOUNT                       # needed too: see below
export PC_SBATCH_GPU="--gres=gpu:1 --constraint=h200"   # one GPU type for all runs you compare (l40s, a100, h100, h200)
export PC_SBATCH_CPU=""
export PC_SBATCH_INTERACTIVE=""
```

They must be in `~/.bashrc`, not only typed into one shell: `hpc/tmux.sh` creates its session with the
settings of `hpc/config.sh` already resolved, so a session started without them keeps the Cloud Bursting
account (`PC_ACCOUNT` set explicitly wins everywhere). Check with `hpc/check_cluster.sh | head -8` in
every new shell: account `torch_pr_...`, `CPU jobs` and `interactive` empty.

Keep the clone in `$HOME` (`~/preventing-collapse`), not at `/scratch/$USER/preventing-collapse`: that
is `PC_SCRATCH`, where the environment, data and run outputs go. Slurm sets no GPU-hour limit on Torch:
note the hours yourself (`hpc/status.sh`) for the report's compute accounting.

First set-up there (2026-12-09, H200): `hpc/check_cluster.sh`, `hpc/submit_setup.sh --download` (build
28 min, the node's downloads from GitHub and PyPI are slow), `hpc/tmux.sh`, `hpc/shell.sh --cpu`,
`wandb login`, then the dry run of step 6.

On Torch, work from an SSH login node inside `hpc/tmux.sh`. Never set `--partition` there. GPU jobs
averaging under about 60% utilization for 2 hours are cancelled.
