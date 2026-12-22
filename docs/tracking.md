# Tracking (wandb)

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (wandb destination, logged keys, how to read them). Overview and the commands to reproduce the results: [README](../README.md)._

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

Online mode needs the login from [training.md](training.md). `WANDB_MODE=offline` writes runs to `wandb/`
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
the speed settings (`perf` and the derived `perf_numerics_class`, see [performance.md](performance.md)) and, for probe runs, `probe`
(checkpoint, pretraining run, embedding cache; see [probing.md](probing.md)).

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
