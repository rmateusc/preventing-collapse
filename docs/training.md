# Training

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (the workstation launcher, thermal guard, checkpoints and resuming, seeds). Overview and the commands to reproduce the results: [README](../README.md)._

Tracking is online by default, so log in to wandb once first (stored in `~/.netrc`; never put the key
in `.env` or a config), or choose offline mode:

```bash
uv run --no-sync wandb login --host https://api.wandb.ai   # once; or use WANDB_MODE=offline, see docs/tracking.md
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

## Thermal guard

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

## Checkpoints and resuming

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

## Seeds and determinism

Upstream pretraining sets no random seed (only the finetuner does), so two runs of the same config
differ in initialisation, shuffling, input noise and the row shuffle inside the loss. The config has a
top-level `seed` (default `null` = unseeded, i.e. upstream behaviour). `seed=<int>` seeds python, numpy
and torch at start-up in `preventing_collapse/train.py`; the value is logged with the config. Seeded
runs start identically (same first-batch loss, checked across two environments) but are not guaranteed
bit-identical to the end: CUDA kernels are left non-deterministic, and a resumed run reshuffles.
The seed is not applied by upstream's `physics_jepa.train_jepa` entry point.

## Training commands: variants and notes

Added 2026-12-21; these notes accompany the commands under "Reproduce" in the [README](../README.md).

- `perf=gb10_safe` is fp32 without autocast and without `torch.compile` (`configs/perf/gb10_safe.yaml`).
  It is what `hpc/submit_final.sh` passes for every run.
- `--preflight` after any `python -m preventing_collapse.train ...` command runs only the start-up
  checks (dataset, output path, GPU, wandb login) and prints what it resolved.
- A run writes `$JEPA_OUT_PATH/<dataset>-<frames>frames-<model>-jepa-<run_name>_<date>/` with
  `config.yaml`, `ConvEncoder_<epoch>.pth` / `ConvPredictor_<epoch>.pth` every `train.save_every`
  epochs, and the resumable `last.pt`.
- Inside the cluster container the interpreter is `python`, not `uv run --no-sync python`.
- SIGReg as in the baseline repository (flattened map, weights `sim_coeff=2`, `bcs_coeff=1`, 1,024
  fixed directions): `+model.loss=gaussian_matching`. New directions every step:
  `+train.bcs_resample=true`. One vector per clip, statistic multiplied by the number of clips:
  `+train.bcs_pool=mean +train.bcs_scale_by_n=true`.
- The conjoint config defaults to 32 clips per micro-batch (`train.batch_size: 32`), which does not fit
  a 40 GB A100 at 1.5x width; `train.batch_size=8` is the setting of every shipped run.
- The Slurm launcher has no id for the SIGReg and no-term baselines. Submit them with the wrapper it
  uses, for example:

  ```bash
  hpc/submit_train.sh --time 6:00:00 --chain 2 --name pc-none-s0 train.std_coeff=0 train.cov_coeff=0 \
      train.num_epochs=30 seed=0 perf=gb10_safe train.save_every=2 train.run_name=$USER-none-s0
  ```
- More ids of `hpc/submit_final.sh`: `full twoscale`, `full conjoint-b8`, `full conjoint-b8-u4 0 1 2`
  (seeds), `screen ID` (6 epochs), `long ID` (60 epochs), `smoke ID` (200 steps); `list` prints them all.

## Workstation pipelines (added 2026-12-21)

Two unattended pipelines written for gb3050's DGX Spark (one job at a time, under the thermal guard);
they came in with the branches `exp-final-f16` and `slow-svreg`:

- `scripts/f16_pipeline.sh`: two-scale + Lie augmentation at 16 frames
  (`configs/train_activematter_two_scale_lieaug.yaml` with `dataset.num_frames=16`): smoke, 6 epochs,
  30 epochs at global batch 64, 60 epochs, each followed by a development-mode probe and `score.py` on
  validation. `--dry-run` prints the plan. With 16 frames the splits have fewer windows, so these
  numbers are not comparable with the 4-frame tables.
- `scripts/slow_svreg_pipeline.sh` and `scripts/svreg_two_sided_run.sh`: Slow SVReg
  (`configs/train_activematter_slow_svreg.yaml`; `svreg.slow_dims`, `svreg.slow_coeff`) and the
  `svreg.two_sided` option, described in `docs/svreg.md`. `svreg_two_sided_run.sh` has the output
  path of that machine written in it. No tracked results document cites these runs.
