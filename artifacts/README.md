# Shipped models: logs and weights

Five encoders: the best run of our criterion, the same criterion at reference width, and the three
baselines of the brief (VICReg, SIGReg, no anti-collapse term). The five checkpoints were compared with
the validation-only probes listed below, and no number in this folder comes from the test split. No final
test evaluation has been run. Every other run (166 in total) is in the wandb project
<https://forge.coreweave.com/wandb/preventing-collapse/experiment>.

Earlier probes did report on the test split, before the probe's validation-only mode (commit `ec2ef79`,
2026-12-06) was in the code they ran from: six runs of 2026-11-26 (set-up checks and random encoders) and
six of 2026-12-10 to 12-12 (`db5ifs0v`, `a2bklkox`, `zamiw01d`, `vr1pn2bv`, `5qh12piz`, `tdd4txr9`; branches
that did not contain `ec2ef79`). Their configs have no `report_split` and count 1,924 test windows. They
are not among the files here; see `docs/final_experiments.md` and the compliance checklist of the
repository README.

```
artifacts/
  logs/<run-name>/pretrain/   records of the training run
  logs/<run-name>/probe/      records of the frozen-encoder evaluation of its last checkpoint
  weights/<run-name>/         ConvEncoder_<epoch>.pth + the run's config.yaml (not in the repo yet, see "Weights")
```

## Models

Validation MSE of z-scored (alpha, zeta), mean of the two targets, clean inputs, frozen encoder; lower is
better. `ridge / kNN`. "mean" = spatial mean of each channel (the setting we compare criteria with),
"mean+std" = mean and standard deviation of each channel. All: 4 frames, 30 epochs, seed 0, micro-batch 8,
checkpoint `ConvEncoder_29.pth` (last epoch). One seed each.

| Run name | Criterion | Encoder parameters | Global batch | Probe, mean | Probe, mean+std | `score.py`, mean | `score.py`, mean+std | Owner |
|---|---|---|---|---|---|---|---|---|
| `sav5902-final-conjoint-b8-u4-s0` | two-scale (VICReg on positions + SIGReg on clip vectors), Lie augmentation, 1.5x width | 4,468,392 | 64 | 0.0900 / 0.1266 | 0.0925 / 0.1472 | not run | not run | sav5902 |
| `rm7535-final-twoscale-u4-s0` | two-scale, reference width, no augmentation | 2,056,304 | 64 | 0.1181 / 0.1852 | 0.1091 / 0.1451 | 0.1221 / 0.1798 | 0.1123 / 0.1513 | rm7535 |
| `rm7535-vicreg-s0` | VICReg (reference configuration) | 2,056,304 | 256 | 0.2892 / 0.3144 | 0.2479 / 0.2690 | 0.2950 / 0.3190 | 0.2566 / 0.2341 | rm7535 |
| `gb3050-sigreg-pooled-seed0` | SIGReg on the pooled vector (`bcs_pool=mean`, scaled by n), no VICReg terms | 2,056,304 | 256 | 0.2084 / 0.3860 | 0.2052 / 0.3423 | not run | not run | gb3050 |
| `af5338-unregularized-full` | no anti-collapse term (`std_coeff=0 cov_coeff=0`) | not recorded (reference width) | 256 | 0.4284 / 0.3993 (other protocol) | 0.3876 / 0.3943 (other protocol) | not run | not run | af5338 |
| *reference:* random encoder, seed 42 (probe `fipguxpq`, development mode) | none (untrained, reference width) | 2,056,304 | – | 0.3207 / 0.2970 | 0.1387 / 0.1897 | 0.2865 / 0.3020 | 0.1311 / 0.1782 | rm7535 |
| *reference:* no encoder, ridge / kNN on the per-channel mean and std of the raw input clip | – | – | – | – | 0.1001 / 0.1144 | not run | not run | – |
| *reference:* predict the training mean | – | – | – | 0.8624 | 0.8624 | – | – | – |

The two no-encoder references are on the same validation half as the probe columns and are stored in every
development-mode probe (`headline/clean/raw_statistics/<ridge|knn>/mean_mse_norm` and
`baseline_train_mean/test/mse_norm` in `probe/wandb-summary.json`, identical in the four shipped ones).
Read against them: the first row is below the raw-statistics floor on ridge (0.0900 with mean pooling,
0.0925 with mean+std, against 0.1001) and above it on kNN (0.1266 and 0.1472 against 0.1144); every other
shipped encoder is above the floor on both, with either pooling. With mean pooling the VICReg and SIGReg rows are better than the random encoder on ridge
and worse on kNN; with mean+std pooling the random encoder is better than both on both.

What the numbers are, and where they are not comparable:

- **Probe** columns: `preventing_collapse/probe.py` in development mode (`probe.final: false`,
  `report_split: valid-half`). Ridge and kNN are fitted on train; the penalty and k are chosen on one half
  of the validation trajectories and the MSE is reported on the other half (888 windows). Source:
  `headline/clean/<pooling>/<ridge|knn>/mean_mse_norm` in `probe/wandb-summary.json`. In these files a key
  that contains `/test/` holds this validation half, not the test files (`probe.py`, `development_view`).
- **`score.py`** columns: the course scorer on the full validation split, from `docs/score_py_val.md`
  (rm7535's encoders only).
- **`af5338-unregularized-full`** was scored by a different script (wandb run
  `valprobe-small-unreg-270971e116a257d8`, summary keys `validation/<pooling>/<ridge|knn>/mean_mse`) on the
  full validation split (1,776 windows), so its row is not on the same footing as the four above. For
  scale: af5338's VICReg encoder scored 0.2777 / 0.2643 (mean) with that script and 0.3059 / 0.3095 with
  the development-mode probe. It was trained from af5338's copy of the baseline code
  (`furlong-af/physical-representation-learning` @ `4484432`, `python -m physics_jepa.train_jepa`, as
  recorded in `pretrain/wandb-metadata.json`), in a conda environment with torch 2.8.0+cu126 (the other
  four ran in `/ext3/venv`, the overlay built from `uv.lock`, torch 2.15.0). Its wandb config has no seed, git or parameter-count record.
- The first two rows use global batch 64 (four times the optimizer updates of the other rows); the first
  row also differs from the second in width and augmentation.
- One seed per row. Where two or three seeds of one configuration exist in the project (ablations of the
  first row, `svreg-tok-eig`), ridge differed by 0.00 to 0.04 between seeds and kNN by 0.00 to 0.13.

### Runs, configs and commands to retrain

| Run name | wandb pretrain | wandb probe | Config | Launcher | Code (git) | Cluster |
|---|---|---|---|---|---|---|
| `sav5902-final-conjoint-b8-u4-s0` | [2m59cmdv](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/2m59cmdv) | [oe2tmv3t](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/oe2tmv3t) | `configs/train_activematter_conjoint.yaml` | `hpc/submit_final.sh full conjoint-b8-u4 0` | `6ad0add` + the launcher line for this id (`pretrain/config.yaml`, `git.dirty_files`: `hpc/submit_final.sh`) | Cloud Bursting, A100 |
| `rm7535-final-twoscale-u4-s0` | [08zjw2cq](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/08zjw2cq) | [9c70h60m](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/9c70h60m) | `configs/train_activematter_fall26.yaml` | `hpc/submit_final.sh full twoscale-u4 0` | `6ad0add` | Cloud Bursting, A100 |
| `rm7535-vicreg-s0` | [miluvtza](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/miluvtza) | [j71sts03](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/j71sts03) | `configs/train_activematter_fall26.yaml` | `hpc/submit_svreg.sh full vicreg 0` | `26a79cd` | Torch, H200 |
| `gb3050-sigreg-pooled-seed0` | [s3anykzf](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/s3anykzf) | [azkfuhxd](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/azkfuhxd) | `configs/train_activematter_fall26.yaml` | none | `2d48db8` | Cloud Bursting, A100 |
| `af5338-unregularized-full` | [v3ixsd3l](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/v3ixsd3l) | [valprobe-small-unreg-…](https://forge.coreweave.com/wandb/preventing-collapse/experiment/runs/valprobe-small-unreg-270971e116a257d8) | `configs/train_activematter_fall26.yaml` | none | `4484432`, on branch `probes_tmp` only | Cloud Bursting, A100 |

All listed commits except `4484432` are ancestors of this branch. `4484432` is in this repository only as
the branch `origin/probes_tmp`, which shares no history with this one: it is the baseline repository
(`helenqu/physical-representation-learning` up to `bb77f7b`) with 12 commits by af5338 on top, the same
commit the run recorded for `furlong-af/physical-representation-learning`.

The launchers print what they submit with `--dry-run` (run with `USER` set to the owner's NetID to get the
same run name):

```bash
# sav5902-final-conjoint-b8-u4-s0
hpc/submit_train.sh --time 18:00:00 --chain 2 --name pc-final-conjoint-b8-u4-s0 --config configs/train_activematter_conjoint.yaml train.batch_size=8 train.target_global_batch_size=64 train.num_epochs=30 seed=0 perf=gb10_safe train.save_every=2 train.run_name=sav5902-final-conjoint-b8-u4-s0 'wandb.tags=[final,full,conjoint-b8-u4]'
# rm7535-final-twoscale-u4-s0
hpc/submit_train.sh --time 6:00:00 --chain 2 --name pc-final-twoscale-u4-s0 --config configs/train_activematter_fall26.yaml +model.loss=two_scale train.target_global_batch_size=64 train.num_epochs=30 seed=0 perf=gb10_safe train.save_every=2 train.run_name=rm7535-final-twoscale-u4-s0 'wandb.tags=[final,full,twoscale-u4]'
# rm7535-vicreg-s0
hpc/submit_train.sh --time 11:00:00 --chain 2 --name pc-vicreg-s0 --config configs/train_activematter_fall26.yaml train.num_epochs=30 seed=0 perf=gb10_safe train.save_every=2 train.run_name=rm7535-vicreg-s0 'wandb.tags=[svreg,full]'
```

The two runs without a launcher, as recorded in `pretrain/wandb-metadata.json` (`program`, `args`):

```bash
# gb3050-sigreg-pooled-seed0, as run at commit 2d48db8. At the current commit this line stops with
# "Could not override 'train.bcs_pool'": the two keys are no longer in the config file.
python -m preventing_collapse.train configs/train_activematter_fall26.yaml +model.loss=gaussian_matching perf=gb10_safe seed=0 train.bcs_pool=mean train.bcs_scale_by_n=true train.sim_coeff=1 train.bcs_coeff=1 train.run_name=gb3050-sigreg-pooled-seed0
# the same at the current commit (+ in front of the two keys). It composes to the run's wandb config except
# out_path / cache_path and three train.clip_* keys added since, which only model.loss=two_scale reads.
# Composition checked; not trained again.
python -m preventing_collapse.train configs/train_activematter_fall26.yaml +model.loss=gaussian_matching perf=gb10_safe seed=0 +train.bcs_pool=mean +train.bcs_scale_by_n=true train.sim_coeff=1 train.bcs_coeff=1 train.run_name=gb3050-sigreg-pooled-seed0
# af5338-unregularized-full (at 4484432, branch probes_tmp; not a command of this branch)
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml train.num_epochs=30 train.sim_coeff=2 train.std_coeff=0 train.cov_coeff=0 train.run_name=unregularized-full +train.save_every_steps=256 out_path=<dir>
```

### Compute

From `pretrain/wandb-metadata.json` (GPU), `pretrain/wandb-summary.json` (`_runtime`,
`sys/cuda_max_mem_allocated_gb`) and `pretrain/config.yaml` (`perf.amp`). One GPU per run.

| Run name | GPU | wandb runtime | Peak GPU memory | Precision |
|---|---|---|---|---|
| `sav5902-final-conjoint-b8-u4-s0` | A100-SXM4-40GB | 12.75 h | 18.33 GB | float32 (`perf.amp: none`) |
| `rm7535-final-twoscale-u4-s0` | A100-SXM4-40GB | 7.68 h | 12.30 GB | float32 (`perf.amp: none`) |
| `rm7535-vicreg-s0` | H200 | 4.33 h | 12.32 GB | float32 (`perf.amp: none`) |
| `gb3050-sigreg-pooled-seed0` | A100-SXM4-40GB | 7.84 h | 12.37 GB | float32 (`perf.amp: none`) |
| `af5338-unregularized-full` | A100-SXM4-40GB | 9.70 h | not logged | not recorded |

## Weights

**Not in the repository yet.** Each goes to `artifacts/weights/<run-name>/ConvEncoder_29.pth`, together with
the `config.yaml` of the same run directory: the probe reads the encoder's width and the training noise
from the `config.yaml` next to the checkpoint (`probe.py`, `adopt_encoder_shape`). Without it, the 1.5x-wide
encoder needs `'model.dims=[24,48,96,192,192]'` on the probe's command line. The `config.yaml` files under
`logs/` are wandb's copies in wandb's format and do not serve for this.

| Run name | Where the file is (as recorded by the probe run) | Size | SHA-256 of the file |
|---|---|---|---|
| `sav5902-final-conjoint-b8-u4-s0` | Cloud Bursting `/scratch/sav5902/preventing-collapse/checkpoints/active_matter-4frames-cnn-jepa-sav5902-final-conjoint-b8-u4-s0_2026-12-20_04-18-41/ConvEncoder_29.pth` | about 18 MB (estimate: 4 bytes per parameter) | `6be4dd69aab32d539733c1d7b5b0d8a430c39461cacbcd22bd36e9c9a35632c9` |
| `rm7535-final-twoscale-u4-s0` | Cloud Bursting `/scratch/rm7535/preventing-collapse/checkpoints/active_matter-4frames-cnn-jepa-rm7535-final-twoscale-u4-s0_2026-12-18_14-41-27/ConvEncoder_29.pth` | 8.3 MB | `db5062dd28cc7cfb224897a1d44bca83b5d1f9e2018afb875c0929916c0e5801` |
| `rm7535-vicreg-s0` | Torch `/scratch/rm7535/preventing-collapse/checkpoints/active_matter-4frames-cnn-jepa-rm7535-vicreg-s0_2026-12-13_01-15-04/ConvEncoder_29.pth` | 8.3 MB | `e2bae93088d90bcefed531b923a5d72e1c959741ac036e7d7a5954742122d770` |
| `gb3050-sigreg-pooled-seed0` | Cloud Bursting `/scratch/gb3050/preventing-collapse/checkpoints/active_matter-4frames-cnn-jepa-gb3050-sigreg-pooled-seed0_2026-12-10_03-50-30/ConvEncoder_29.pth` | 8.3 MB | `7a71f4f5e5d8f99e739c74a9293a4f98990925e4d7bc9b0fb9cf312c356ec149` |
| `af5338-unregularized-full` | Cloud Bursting `/scratch/af5338/dl_project/checkpoints/comparative_full/20261206_035456/unregularized/active_matter-4frames-cnn-jepa-unregularized-full_2026-12-05_22-57-16/ConvEncoder_29.pth` | 8.3 MB | `18c9a3092ffad0880404c1e5661f1571114269f74b558afd0dc53c112cb31d28` |

8.3 MB is the size of a reference-width `ConvEncoder_29.pth` stored in wandb (8,300,478 bytes). The first
four hashes are `probe.pretrain.checkpoint_file_sha256` of the probe run; the last is `checkpoint_sha256`
as recorded by af5338's validation script.

What each owner copies, from the run directory in the table (two files per model):

| Owner | Model | Files |
|---|---|---|
| sav5902 | `sav5902-final-conjoint-b8-u4-s0` | `ConvEncoder_29.pth`, `config.yaml` |
| rm7535 | `rm7535-final-twoscale-u4-s0` | `ConvEncoder_29.pth`, `config.yaml` |
| rm7535 | `rm7535-vicreg-s0` | `ConvEncoder_29.pth`, `config.yaml` |
| gb3050 | `gb3050-sigreg-pooled-seed0` | `ConvEncoder_29.pth`, `config.yaml` |
| af5338 | `af5338-unregularized-full` | `ConvEncoder_29.pth`, `config.yaml` |

```
artifacts/weights/<run-name>/ConvEncoder_29.pth
artifacts/weights/<run-name>/config.yaml
```

Check before copying (on the cluster) and after (in the repository); the first field must equal the hash
in the table:

```bash
sha256sum /scratch/<netid>/<...run directory...>/ConvEncoder_29.pth        # Linux
shasum -a 256 artifacts/weights/<run-name>/ConvEncoder_29.pth              # macOS
```

Two encoders of the project are stored in wandb as artifacts (neither is in the table above):

- `preventing-collapse/experiment/small-vicreg-epoch29-handoff:v0`: af5338's VICReg `ConvEncoder_29.pth`.
  Its SHA-256 (`accece25…`) is the one probe run `amqpipvq` recorded; development-mode probe, mean
  pooling: 0.3059 / 0.3095.
- `preventing-collapse/experiment/active_matter-4frames-cnn-jepa-gb3050-sigreg-seed0-weights:v14`:
  `ConvEncoder_29.pth` of the upstream SIGReg run `6iliwzzk` (commit `14fb484`; `v0` to `v13` are the
  earlier epochs). No probe run of it exists.

### Evaluate a weights file

Needs the dataset (`THE_WELL_DATA_DIR`) and one GPU for the embedding pass; see the repository README.

```bash
# 1. tracked probe, development mode (validation only); caches the feature maps under $JEPA_CACHE_PATH/embeddings/
uv run --no-sync python -m preventing_collapse.probe configs/train_activematter_fall26.yaml \
    --checkpoint artifacts/weights/<run-name>/ConvEncoder_29.pth 'wandb.tags=[probe]'      # --dry_run: no wandb

# 2. the course scorer on the cached feature maps (no GPU)
python scripts/export_npz.py $JEPA_CACHE_PATH/embeddings/<cache folder ending in __clean__<hash>> <name>-mean.npz --pooling mean --num-frames 4
python scripts/export_npz.py <same folder> <name>-meanstd.npz --pooling meanstd --num-frames 4
python score.py <name>-mean.npz <name>-meanstd.npz          # validation MSE
# or, for every clean cache whose folder name contains a word:
scripts/score_all.sh <word>
```

`probe.py --final`, `score.py --test` and `scripts/score_all.sh --test <word>` report on the test split.
They are for the final table only and have not been run for any encoder.

## Logs

Written by `scripts/fetch_artifacts.py` (read-only on wandb; `uv run python scripts/fetch_artifacts.py`
rewrites all of it). 2.5 MB in total.

| File | In | Content |
|---|---|---|
| `config.yaml` | both | the resolved config as stored by wandb (git commit, command line, host, run directory, parameter counts; for a probe also the checkpoint path and its SHA-256) |
| `wandb-summary.json` | both | last value of every logged metric; for a probe, all results (`headline/…`, `heldout/…`, `features/…`) |
| `wandb-metadata.json` | both | program, arguments, host, GPU, Slurm job |
| `output.log.gz` | both | the whole console log, gzipped (`.gitignore` excludes `*.log`) |
| `train_curves.csv` | pretrain | one row per logging step: `train/*` loss terms, learning rate, gradient norm, `repr/train/{ctx,tgt,pred}/*` collapse diagnostics (std, effective rank, participation ratio, RankMe where logged) |
| `val_curves.csv` | pretrain | one row per epoch: `val/*` loss terms and `repr/val*/…` diagnostics |
| `results_table.csv` | probe | the probe's results table (pooling x method, R2 with bootstrap interval, normalised MSE) |
| `probe_results.json` | probe of `af5338-unregularized-full` | the result file of that run's validation script |

Removed from the copies: the owners' e-mail addresses (`email`) and the Slurm `job_uid` / `job_gid`.
Nothing else was changed; NetIDs, host names and `/scratch` paths are kept because they locate the weights.
Not copied: checkpoints, embeddings, `.npz` files, wandb's binary history.
