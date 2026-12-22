# Upstream code

_Moved here from the README on 2026-12-21, text unchanged apart from cross-references (what is copied from the baseline repository and what was edited). Overview and the commands to reproduce the results: [README](../README.md)._

_The list of additions below dates from the first weeks of the project (2026-11); the current
repository map, and the command that prints the full diff against the baseline, are in the README._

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
- `configs/perf/`, the speed tiers selected with `perf=...` (see [performance.md](performance.md))
- `scripts/setup_local.sh`, `scripts/launch_train.sh`, `scripts/launch_probe.sh`, `scripts/thermal_guard.sh`,
  `scripts/inspect_wandb_run.py`, `scripts/compare_runs.py`, `scripts/bench_step.py`, `.env.example`
- `tests/`, a CPU-only test suite (`uv run --no-sync pytest tests`, about 2.5 minutes on 2026-12-21)
- `hpc/`, scripts for NYU HPC Cloud Bursting, the course's cluster (Slurm + Apptainer); see [`hpc/README.md`](../hpc/README.md)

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
  config cannot run or trains on wrong rows (details in [probing.md](probing.md)): the head's input size / pooling
  (`ft.pooling`), and the size of the stored training-embedding array.

Behaviour that differs from upstream: all runs go to one wandb project (see [tracking.md](tracking.md)) instead of
`physics-jepa` / `physics-jepa-seeds` / `disco-inference` / `mpp-baseline`; runs whose `out_path`
contains `seed` get the tag `seeds` instead of a separate project. A tracked run also stops at the
start, with a clear error, if `out_path` is not writable (upstream fails at the first checkpoint).

## Printing the diff

Added 2026-12-21. Commit `de6ed6c` is the unmodified import of upstream `bb77f7b` (`physics_jepa/`,
`configs/` and `scripts/` there are byte-identical to upstream, except `scripts/download_well.sh`, which we had added one commit earlier, in `96b09ee`;
`configs/train_activematter_fall26.yaml` was added later):

```bash
git diff de6ed6c -- physics_jepa configs scripts requirements.txt
```

Without the git history, against a fresh clone of upstream:

```bash
git clone https://github.com/helenqu/physical-representation-learning /tmp/upstream
git -C /tmp/upstream checkout bb77f7b
git diff --no-index /tmp/upstream/physics_jepa physics_jepa
git diff --no-index /tmp/upstream/configs configs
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

## Unused upstream code

Added 2026-12-21.

Kept from the baseline repository so that the diff against it stays small; no run, launcher or test
of ours calls them (checked by searching `hpc/`, `scripts/`, `preventing_collapse/` and `tests/` for
references to them):

- other datasets and models: `configs/dataset/{shear_flow,rayleigh_benard}.yaml`, `configs/train_{shearflow,rayleighbenard}_*.yaml`,
  `configs/train_*_videomae.yaml`, `configs/train_activematter_small.yaml`, `scripts/<dataset>/`, `scripts/env_setup.sh`;
- `physics_jepa/videomae.py`, `VideoMAEFinetuner`, and `physics_jepa/baselines/` (DISCO, MPP) with `scripts/run_*.sh`.
  The two baselines expect DISCO latents or an externally pretrained MPP checkpoint passed on the
  command line; neither is in this repository, and nothing in our pipeline runs them;
- `physics_jepa/finetune.py`, the MLP head (`configs/ft/mlp.yaml`), the attentive-pooling head, and the
  `ae` / `supervised` objectives of `physics_jepa/train.py`. Our training entry point sets
  `model.objective = "jepa"`; our probe subclasses `JepaFinetuner` with `ft.head_type: linear` and
  `use_attentive_pooling: false`.

Nothing in the repository downloads model weights. The only code that loads weights from a file is
the probe's `--checkpoint` (our own encoder), `--resume` (our own `last.pt`), the benchmark scripts
`scripts/bench_step.py` and `scripts/grad_bias_check.py` (our own `last.pt`), and the unused upstream
options above, including `train.encoder_path` / `train.predictor_path`, which no config sets.
