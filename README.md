# Physical representation learning — NYU Fall 2026

Final project studying representation collapse in physical simulations, using the instructor's convolutional JEPA implementation and Active Matter data from The Well.

This project fork is [furlong-af/physical-representation-learning](https://github.com/furlong-af/physical-representation-learning). The instructor upstream is [helenqu/physical-representation-learning](https://github.com/helenqu/physical-representation-learning); its README identifies the code with *Representation Learning for Spatiotemporal Physical Systems*. The reference instructor revision is `bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.

The full 30-epoch VICReg run is reported complete on NYU Cloud Bursting. Its logs and checkpoints remain on HPC and have not been independently verified from this local checkout. Standardized frozen-encoder evaluation and collapse diagnostics are planned; no downstream results are available here.

- [Project overview, requirements, architecture, and limitations](docs/project_overview.md)
- [VICReg baseline provenance and reported results](docs/baseline_provenance.md)
- [HPC environment setup and portable launcher](docs/hpc_environment.md)
- [Experiment records and log-import conventions](docs/experiment_records.md)
- [Baseline result record](results/vicreg_baseline/README.md)
- [Assignment evidence and frozen extraction protocol](docs/evaluation_protocol.md)
- [Frozen linear and kNN probes](docs/frozen_probes.md)
- [Unified evaluation CLI and HPC launcher](docs/evaluation_harness.md)
- [Representation statistics and spectral diagnostics](docs/representation_diagnostics.md)
- [Diagnostic plots and checkpoint trajectory harness](docs/diagnostic_harness.md)
- [Owner-executed HPC smoke-test command sheet](docs/hpc_smoke_tests.md)
- [Distributed smoke sampling and cache compatibility](docs/smoke_sampling.md)
- [Owner-reported HPC validation findings](docs/hpc_validation_followup.md)
- [Implementation review and remaining validation](docs/implementation_review.md)

## Repository map

| Path | Purpose |
|---|---|
| `configs/` | Dataset/model/probe defaults and training configurations |
| `physics_jepa/` | Original data loading, architecture, training, losses, evaluation, and baseline implementations |
| `frozen_eval/` | Frozen extraction, caches, normalization, probes, evaluation CLI and representation statistics |
| `scripts/` | Original dataset-specific launchers and environment template |
| `jobs/` | Historical NYU SLURM scripts, including the full VICReg run |
| `docs/` | Shared scientific and technical documentation |
| `requirements.txt` | Upstream core requirements; not a lockfile |
| `ENV.md`, `requirements-visualization.txt` | Environment evidence and optional plotting dependency |

## Execution boundaries

Use the local checkout for documentation, development, and small synthetic correctness tests. Run actual project training and GPU evaluation exclusively on NYU Cloud Bursting with explicit authorization. Do not download Active Matter to the Mac. Keep datasets, checkpoints, embedding caches, raw W&B logs, and container environments out of Git.

The existing HPC job uses `jobs/vicreg_full.sbatch` and `configs/train_activematter_fall26.yaml`. It sources `/ext3/env.sh` inside Singularity and sets `THE_WELL_DATA_DIR`. Historical scripts contain personal HPC paths; `scripts/env_setup.sh` is a placeholder template. Portable setup instructions and an explicit-command launcher are available in the HPC guide; they have not yet been validated on the cluster. Do not run these scripts locally as setup instructions.

The upstream source imports dependencies listed in `requirements.txt` and uses CUDA. Run modules from the repository root; the repository currently has no `pyproject.toml` or `setup.py`, so an editable installation is not provided.

## Existing upstream entry points

These describe available source functionality, not additional approved course-project methods:

- JEPA pretraining: `python -m physics_jepa.train_jepa <config> [key=value ...]`; dataset launchers are under `scripts/active_matter/`, `scripts/shear_flow/`, and `scripts/rayleigh_benard/`.
- Frozen JEPA parameter prediction: `python -m physics_jepa.finetune <config> --trained_model_path <encoder>`; the `ft:` configuration controls the head. The current linear path has a feature-shape issue documented in the overview and is not yet the standardized project evaluation pipeline.
- VideoMAE launchers exist in the same dataset directories; DISCO and MPP launchers are `scripts/run_finetune_disco.sh` and `scripts/run_mpp_param_estimation.sh`. Their presence does not establish assignment requirements or authorize external pretrained models.

Configurations are composed by `physics_jepa/utils/hydra.py` and accept Hydra overrides. For a Fall 2026 checkpoint, reconstruct the five-stage architecture from its saved configuration; the older active-matter launcher selects a different, four-stage configuration.

## Development and evidence

Preserve instructor training source and the historical baseline. Work proceeds in reviewed increments on `probes-diagnostics`; changes are manually committed by the project owner. Scientific documentation is shared in Git. Agent instructions and private planning context stay local.

The official project brief has now been inspected: it confirms linear/kNN regression, the stated split counts, required comparisons, parameter limit and deliverables. Evaluation context/window construction and feature aggregation remain unresolved; formal extraction stays gated as documented in the evaluation protocol. Do not infer those requirements from upstream examples or use test performance to guide development.
