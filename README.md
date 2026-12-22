# preventing-collapse

Final project for Deep Learning (Fall 2026): an anti-collapse criterion for a JEPA trained from
scratch on The Well `active_matter` dataset, compared with VICReg, SIGReg and no anti-collapse term.
A frozen encoder is evaluated by a linear probe and kNN regression of the simulation parameters
(alpha, zeta). The course's project brief (`project.pdf`) is not part of this repository. The commands
are under [Reproduce](#reproduce); the brief's requirements are mapped to files in the
[Compliance checklist](#compliance-checklist).

## Our criterion

**Two-scale criterion** (`TwoScaleLoss` in [`physics_jepa/model.py`](physics_jepa/model.py), selected
with `model.loss=two_scale`). VICReg keeps the per-position feature vectors diverse, but the
clip-level vector that the evaluation reads (the feature map averaged over positions) can still
collapse into a few directions. The criterion keeps VICReg on the positions and adds SIGReg on one
vector per clip. With `p` the predictor output for the context clip and `z` the encoder output for
the target clip (same encoder, no stop-gradient), both of shape (B, C, T, H, W):

```
L = sim * MSE(p, z)
  + std * [ S(p) + S(z) ]            S(x) = 1/2 * mean_c relu(1 - sqrt(Var_c(x) + 1e-4))
  + cov * [ K(p) + K(z) ]            K(x) = 1/C * sum_{i != j} Cov(x)_ij^2
  + clip * B * 1/2 * [ EP(v(p)) + EP(v(z)) ]

v(x)  = [ mean over (t,h,w) of x ,  sqrt(var over (t,h,w) of x + 1e-6) ]      one 2C-vector per clip
EP(V) = mean over 1024 random unit directions u of
        integral over t in [-4, 4] of  exp(-t^2/2) * | ecf_{V u}(t) - exp(-t^2/2) |^2      (17-point trapezoid)
```

- The first three lines are the baseline's VICReg (`vicreg_loss_3d`), unchanged: statistics over the
  B·T·H·W positions of a micro-batch, rows shuffled and split into 5 chunks, averaged over chunks.
- The last line is the Epps-Pulley statistic of SIGReg (LeJEPA, arXiv 2511.08544) on the clip
  vectors, multiplied by the number of clips B (`clip_scale_by_n`), in fp32. The directions are
  redrawn at every training step (seeded by `seed` and the step) and held fixed during validation.
- Coefficients ([`configs/train_activematter_fall26.yaml`](configs/train_activematter_fall26.yaml)):
  `sim_coeff=2`, `std_coeff=40`, `cov_coeff=2` (the baseline's values), `clip_coeff=1.0`,
  `clip_stats=meanstd`, `clip_scale_by_n=true`, `num_slices=1024`. With `clip_coeff=0` the loss equals
  VICReg (`tests/test_two_scale.py`).

**Conjoint configuration** ([`configs/train_activematter_conjoint.yaml`](configs/train_activematter_conjoint.yaml)):
the two-scale criterion, `seed: 0`, and three further settings:

- **Lie point symmetry augmentation** ([`preventing_collapse/lie_aug.py`](preventing_collapse/lie_aug.py),
  `train.lie_aug`), training windows only: a random periodic shift and one of the 8 rotations /
  reflections of the square, applied to each field according to its type (scalar, vector, tensor),
  the same transform for context and target.
- **Encoder width x1.5**: `model.dims` `[16,32,64,128,128]` -> `[24,48,96,192,192]`, same depth
  `[3,3,3,9,3]`. The predictor is built from the encoder's last two widths and widens with it.
  Encoder + predictor: 2,857,968 -> 6,260,712 parameters (encoder alone 2,056,304 -> 4,468,392).
- **32 clips per micro-batch** (`train.batch_size: 32`) is the file's default. Every shipped run
  overrides it with `train.batch_size=8`, the reference value.

Optimisation is the reference config's: AdamW, lr 1e-3, weight decay 0.05, cosine schedule, 30
epochs, input noise std 1.0, 4-frame windows, micro-batches accumulated to a global batch of 256.
The shipped runs of our criterion (`-u4` ids) use a global batch of 64: four times the optimizer
updates in the same number of epochs.

## Repository map and diff against the baseline

| path | origin | content |
| --- | --- | --- |
| `physics_jepa/` | baseline, edited | model, losses, data loader, trainer; local edits are marked `[local]` |
| `configs/dataset/`, `configs/model/`, `configs/ft/`, `configs/train_*_small*.yaml`, `scripts/<dataset>/`, `scripts/run_*.sh`, `scripts/env_setup.sh` | baseline, unchanged | upstream configs and launch scripts |
| `requirements.txt` | baseline file, replaced | pinned export of `uv.lock` (upstream's had lower bounds only) |
| other `configs/train_activematter_*.yaml`, `configs/perf/` | ours | reference config of the brief, our criterion, ablations, speed tiers |
| `preventing_collapse/` | ours | entry points `train.py` (representation learning) and `probe.py` (evaluation), Lie augmentation, other criteria we screened, wandb tracking, resumable checkpoints |
| `hpc/`, top-level files of `scripts/` | ours | Slurm + Apptainer scripts ([`hpc/README.md`](hpc/README.md)), launchers, `export_npz.py`, `score_all.sh` |
| `score.py` | course | the course's scorer, unmodified |
| `tests/` | ours | CPU-only tests: `uv run --no-sync pytest -q` (about 2.5 minutes) |
| `artifacts/`, `ENV.md` | ours | shipped runs, their metrics and logs; environment |

The baseline is https://github.com/helenqu/physical-representation-learning at commit `bb77f7b`. It
was imported unmodified in commit `de6ed6c`: `physics_jepa/`, `configs/`, `scripts/` and
`requirements.txt` there are byte-identical to upstream, except `scripts/download_well.sh`, which we
had added one commit earlier. The diff against the baseline, code and configuration:

```bash
git diff de6ed6c -- physics_jepa configs scripts requirements.txt      # add --stat for the list of files
```

[`docs/baseline_diff.md`](docs/baseline_diff.md) lists the edits in prose and gives the same diff
against a fresh clone of upstream, for a copy of this repository without git history.

## Environment and data

Python 3.11 and PyTorch with its bundled CUDA runtime, pinned in `uv.lock`; details, the cluster
container and the pip route are in [`ENV.md`](ENV.md). Only The Well `active_matter` is used
(`polymathic-ai/active_matter` on Hugging Face; 49 GB on disk, 45 / 16 / 21 HDF5 files for train /
valid / test).

```bash
uv sync --frozen                                      # .venv with the versions of uv.lock
scripts/download_well.sh ~/datasets/active_matter     # hf download polymathic-ai/active_matter --repo-type dataset --local-dir ...
scripts/setup_local.sh  ~/datasets/active_matter      # links it into data/the_well/ and writes .env (paths)
```

The code reads `$THE_WELL_DATA_DIR/active_matter/data/{train,valid,test}/*.hdf5` and writes
checkpoints to `$JEPA_OUT_PATH` and probe caches to `$JEPA_CACHE_PATH`. On the cluster,
`hpc/submit_setup.sh --download` builds the environment and downloads the data; `hpc/config.sh` sets
the paths. Step by step: [`docs/setup.md`](docs/setup.md), [`hpc/README.md`](hpc/README.md).

## Reproduce

Two separate stages: (1) representation learning writes encoder weights; (2) evaluation loads a
frozen encoder and never updates it. They are different entry points, different jobs and different
wandb runs (`job_type` `pretrain` / `probe`). Stage 1 needs one CUDA GPU.

### Stage 1: train the encoder (no labels)

```bash
# bash; in zsh run `setopt shwordsplit` first so that $C, $T and $P split into words
C="train.num_epochs=30 seed=0 perf=gb10_safe train.save_every=2"
T="uv run --no-sync python -m preventing_collapse.train"
F=configs/train_activematter_fall26.yaml
J=configs/train_activematter_conjoint.yaml

$T $F $C train.run_name=vicreg-s0                                             # VICReg: sim 2, std 40, cov 2
$T $F $C +model.loss=gaussian_matching +train.bcs_pool=mean +train.bcs_scale_by_n=true \
      train.sim_coeff=1 train.run_name=sigreg-pooled-s0                       # SIGReg on the clip mean: sim 1, bcs 1, x B
$T $F $C train.std_coeff=0 train.cov_coeff=0 train.run_name=none-s0           # no anti-collapse term: sim 2 only
$T $F $C +model.loss=two_scale train.target_global_batch_size=64 train.run_name=twoscale-u4-s0   # ours, reference width
$T $J $C train.batch_size=8 train.target_global_batch_size=64 train.run_name=conjoint-b8-u4-s0   # ours, conjoint

hpc/submit_final.sh list                       # Slurm: id, config and overrides of every final experiment
hpc/submit_final.sh full conjoint-b8-u4        # submit one (30 epochs, seed 0); --dry-run prints the command
```

`perf=gb10_safe` is fp32 without autocast or `torch.compile`. Output layout, `--preflight`, the Slurm
form of the baselines and other variants: [`docs/training.md`](docs/training.md). The exact command,
commit and wandb run of each shipped run: [`artifacts/README.md`](artifacts/README.md).

**What the baselines are, and are not.**

- All three baselines above are at reference width, without augmentation, global batch 256. No VICReg
  or SIGReg baseline at 1.5x width with Lie augmentation was probed with the protocol below. Runs at
  1.5x width without augmentation exist in wandb (`b6mc7tkn` VICReg, `g24waz1c` no term, seed 42) but
  were not probed in development mode. The closest like-for-like comparison is therefore two-scale at
  reference width (`rm7535-final-twoscale-u4-s0`) against VICReg (`rm7535-vicreg-s0`), and these two
  still differ in global batch (64 against 256). The baseline matched to the conjoint run in width,
  augmentation and global batch, which was not run, is
  `$T $J $C train.batch_size=8 train.target_global_batch_size=64 train.clip_coeff=0 train.run_name=vicreg-wide-lie-u4-s0`.
- SIGReg as in the baseline repository (`+model.loss=gaussian_matching` alone: flattened map, sim 2,
  bcs 1) was trained (`6iliwzzk`, with directions redrawn every step) but never probed. The SIGReg
  number we report is the variant in the command above (`s3anykzf`).
- The shipped no-term run (`v3ixsd3l`) was trained from a teammate's fork of the baseline repository
  and scored by a different script; see the notes in [`artifacts/README.md`](artifacts/README.md).

**Labels.** Training reads only `batch['context']` and `batch['target']` (`JepaTrainer.pred_fn` in
`physics_jepa/train_jepa.py`); `train.include_labels` is `false`. The upstream data loader attaches
the file's (alpha, zeta) to every sample as `physical_params`, but no loss, augmentation or tracking
code in the training path reads that key; only the probe does.

### Stage 2: evaluate a frozen encoder

The encoder is loaded in `eval()` mode with `requires_grad=False`. Both routes fit **a single linear
layer** (ridge regression, closed form) **and kNN regression** on features standardised with
training-set statistics, predict z-scored (alpha, zeta) and report MSE. The ridge penalty and k are
chosen on validation data. No classification, no MLP or attentive head, no fine-tuning.

```bash
P="uv run --no-sync python -m preventing_collapse.probe configs/train_activematter_fall26.yaml"
$P --checkpoint $JEPA_OUT_PATH/<run dir>/ConvEncoder_29.pth 'wandb.tags=[probe]'          # (a) tracked probe, development mode
$P --checkpoint $JEPA_OUT_PATH/<run dir>/ConvEncoder_29.pth --final 'wandb.tags=[probe]'  #     TEST split, final numbers only
hpc/submit_final.sh probe $USER-final-conjoint-b8-u4-s0                                   #     Slurm, development mode
PC_PROBE_TAG=final hpc/submit_svreg.sh final-probe $USER-final-conjoint-b8-u4-s0 29       #     Slurm, TEST split

uv run --no-sync python scripts/export_npz.py $JEPA_CACHE_PATH/embeddings/<run>__ConvEncoder_29__clean__<hash> enc.npz   # (b) course scorer
uv run --no-sync python score.py enc.npz               # validation MSE
uv run --no-sync python score.py --test enc.npz        # test MSE, final numbers only
scripts/score_all.sh [--test] WORD                     # the same for every cached encoder whose name contains WORD
```

- **(a) [`preventing_collapse/probe.py`](preventing_collapse/probe.py)** embeds every window once,
  caches the feature maps, logs to wandb and writes `probe_results.json`. Development mode (the
  default) does not evaluate the test files: the validation trajectories are split in two halves, one
  selects the penalty / k and the other is reported. `--final` selects on the whole validation split
  and reports on the test split. Encoder width, depth and frame count are read from the `config.yaml`
  next to the checkpoint. It also logs R2 and further diagnostics: [`docs/probing.md`](docs/probing.md).
- **(b) [`score.py`](score.py)** is the course's scorer, unmodified; `scripts/export_npz.py` pools the
  cached maps of a probed encoder into the `.npz` it reads (`--pooling mean` or `meanstd`). No GPU.

## Results

The shipped runs, their validation metrics, wandb runs and logs are in
[`artifacts/README.md`](artifacts/README.md); `score.py` validation tables of all probed encoders are
in [`docs/score_py_val.md`](docs/score_py_val.md); wandb project:
https://forge.coreweave.com/wandb/preventing-collapse/experiment. No test-split result is reported
anywhere in this repository as a final number, because no final evaluation has been run.

Development-mode probe, mean pooling, validation half, MSE on z-scored targets, ridge / kNN, one seed
each (wandb probe runs `oe2tmv3t`, `9c70h60m`, `azkfuhxd`, `j71sts03`; full table in `artifacts/README.md`):
conjoint 0.0900 / 0.1266, two-scale 0.1181 / 0.1852, SIGReg on the clip mean 0.2084 / 0.3860, VICReg
0.2892 / 0.3144. Two things a reader needs to interpret this:

- A ridge / kNN fit on per-channel statistics of the raw input clip, with no encoder, scores 0.1001 /
  0.1144 on the same validation half (`headline/clean/raw_statistics/*/mean_mse_norm` in each of those
  probe runs). That is at the level of our best encoder: alpha and zeta can largely be read from the
  amplitude of the raw fields.
- Under mean+std pooling a randomly initialised encoder scores 0.1311 (linear, `docs/score_py_val.md`),
  better than several trained encoders, so that pooling cannot separate learning from no learning;
  criteria are compared with mean pooling.

## Seeds, checkpoints, preemption

- `seed=<int>` seeds python, numpy and torch at start-up (`seed_everything` in
  `preventing_collapse/train.py`) and is saved in the wandb config and the run's `config.yaml`. The
  four shipped runs trained from this repository used `seed=0`; the no-term run has no seed record. No determinism flags are set: cuDNN / CUDA kernels stay
  non-deterministic, so seeded runs start identically but are not bit-identical to the end.
- `last.pt` (weights, optimizer, schedule position, pending gradients, counters) is written
  atomically every 100 steps and at the end of every epoch (`preventing_collapse/resume.py`).
- Training jobs run through [`hpc/run.sbatch`](hpc/run.sbatch), which carries `#SBATCH --requeue`
  (restarts capped by `PC_MAX_RESTARTS`, default 3). A requeued job, a `--chain` continuation or the
  same submit command typed again continues from `last.pt`; a finished run is left alone.
- Deliberately not requeued: probe and smoke-test jobs (`--no-requeue`; they have no checkpoint and
  would start over) and the environment build `hpc/setup_env.sbatch` (a CPU job that is re-run by
  hand; finished steps are skipped). More: [`docs/training.md`](docs/training.md).

## Compute accounting

The five shipped training runs, from `artifacts/logs/<run>/pretrain/wandb-summary.json` (`_runtime`,
`sys/cuda_max_mem_allocated_gb`) and `wandb-metadata.json` (GPU). Each is a single wandb run with no
resume record, so the runtime is the whole 30-epoch training including validation passes. One GPU
each, fp32, no mixed precision.

| run | wandb run | GPU | wall time | peak GPU memory |
| --- | --- | --- | --- | --- |
| `sav5902-final-conjoint-b8-u4-s0` | `2m59cmdv` | A100 40 GB | 12.75 h | 18.33 GB |
| `rm7535-final-twoscale-u4-s0` | `08zjw2cq` | A100 40 GB | 7.68 h | 12.30 GB |
| `rm7535-vicreg-s0` | `miluvtza` | H200 | 4.33 h | 12.32 GB |
| `gb3050-sigreg-pooled-seed0` | `s3anykzf` | A100 40 GB | 7.84 h | 12.37 GB |
| `af5338-unregularized-full` | `v3ixsd3l` | A100 40 GB | 9.70 h | not recorded |

The development-mode probes of the first four took 0.08 to 0.34 h each on one GPU. Project total, from the wandb API
on 2026-12-21 (166 runs; sum of `_runtime`, the wall time of each logged process; a resumed job is a
new wandb run, so every attempt is counted, crashed and failed ones included; every run that records
a GPU count records 1):

| | runs | hours | by GPU |
| --- | --- | --- | --- |
| training (`job_type` `pretrain`) | 84 (73 finished, 7 crashed, 4 failed) | 494.5 | A100 362.3, GB10 workstation 119.3, H200 12.9 |
| training, three runs from the fork without a `job_type` | 3 | 28.7 | A100 |
| probes | 76 (74 finished, 2 crashed) | 24.3 | A100 13.1, GB10 7.8, H200 2.4, L40S 1.0 |
| **total** | 163 | **547.5** | cluster GPUs 420.4, GB10 workstation 127.1 |

13 of the 84 training runs used fp16 autocast (`perf.amp=fp16`); none of them is shipped. Queue time
and jobs that never started a wandb run are not in these numbers.

## Compliance checklist

Rows without a status are satisfied by what they name.

| requirement of the brief | where | status |
| --- | --- | --- |
| Reproducible code for the criterion | `TwoScaleLoss` in `physics_jepa/model.py`, `preventing_collapse/lie_aug.py`; `tests/test_two_scale.py`, `tests/test_lie_aug.py` | |
| Configs | `configs/train_activematter_fall26.yaml`, `configs/train_activematter_conjoint.yaml`, the table in `hpc/submit_final.sh` | |
| Saved backbone weights | `artifacts/weights/`: `ConvEncoder_29.pth` and `config.yaml` of the five models (51 MB); `artifacts/README.md` lists their SHA-256, equal to what the probe runs recorded | |
| Logs | `artifacts/logs/`, wandb project | |
| Script to run evaluation | `preventing_collapse/probe.py`; `scripts/export_npz.py` + `score.py`; `scripts/score_all.sh` | |
| Environment file | [`ENV.md`](ENV.md), `requirements.txt`, `uv.lock` | |
| (1) Seeds, determinism flags, seeds in logs | [Seeds, checkpoints, preemption](#seeds-checkpoints-preemption) | seeds fixed and logged; no determinism flags set |
| (2) Criterion definition and coefficients; encoder / predictor changes | [Our criterion](#our-criterion) | |
| (3) Diff against the baseline incl. configuration; command lines | [Repository map](#repository-map-and-diff-against-the-baseline), [Reproduce](#reproduce) | |
| (4) Compute accounting: GPUs, hours, peak memory, mixed precision | [Compute accounting](#compute-accounting) | peak memory of the no-term run not recorded |
| (5) Representation learning and probing separated | `preventing_collapse/train.py` vs `preventing_collapse/probe.py`; separate jobs and wandb runs | |
| (6) No pretrained weights, no data other than active_matter | Every run builds the encoder from random initialisation and reads only `configs/dataset/active_matter.yaml`; nothing downloads weights; `train.encoder_path` is unset in every config. Kept from upstream and called by nothing here: the MPP and DISCO baseline scripts (`physics_jepa/baselines/`, they would read an external checkpoint / external latents given on the command line), the VideoMAE finetuner, other datasets' configs. Details: [`docs/baseline_diff.md`](docs/baseline_diff.md#unused-upstream-code) | |
| Trained from scratch; labels not used in training | [Stage 1](#stage-1-train-the-encoder-no-labels), "Labels" | |
| Frozen encoder; single linear layer and kNN; z-scored alpha, zeta; MSE | [Stage 2](#stage-2-evaluate-a-frozen-encoder) | |
| Validation for selection, test only for the final evaluation | Probe development mode vs `--final`; `score.py` vs `score.py --test`. What happened: the probe got its validation-only mode in commit `ec2ef79` (2026-12-06). Before it, six set-up-check probes of 2026-11-26 reported on the test split (`docs/probing.md`). After it, six probes of 2026-12-10 to 12-12 (`db5ifs0v`, `a2bklkox`, `zamiw01d`, `vr1pn2bv`, `5qh12piz`, `tdd4txr9`) ran from branches without that commit and also reported on the test split; the criteria table of `docs/final_experiments.md`, from which "two-scale is the best criterion so far" was concluded, uses five of them. Every probe made after 2026-12-12 (and 56 of the 76 in total) is development mode, the shipped encoders were compared with development-mode probes, and no final test evaluation has been run. The report must carry the same disclosure. | **partial — disclosed** |
| Model under 100M parameters | 2.86M and 6.26M (encoder + predictor) | |
| `#SBATCH --requeue`, checkpoint / restart | [Seeds, checkpoints, preemption](#seeds-checkpoints-preemption) | training jobs only, by design |
| Baselines: VICReg, SIGReg, no anti-collapse term | [Stage 1](#stage-1-train-the-encoder-no-labels), "What the baselines are, and are not" | **partial**: reference width only; SIGReg is a pooled variant; no-term run from a fork |
| Experiment tracking (W&B) | `preventing_collapse/tracking.py`, [`docs/tracking.md`](docs/tracking.md) | |

Further documentation is in [`docs/`](docs/): `setup.md`, `training.md`, `probing.md`, `tracking.md`,
`performance.md` (speed tiers, mixed-precision study), `baseline_diff.md`, `final_experiments.md`,
`score_py_val.md`, and the studies of other criteria (`svreg.md`, `spectral_regularizer.md`,
`ablation_studies.md`, `model_capacity_scaling.md`, `FINDINGS.md`).
