# Diagnostic plots, checkpoint trajectories and HPC execution

## Scope

The owner combined the remaining Milestone 3.2 and 3.3 work into one implementation increment after core diagnostics commit `d8649ba`. The revised workflow therefore has **eight implementation commits**, not the original nine, once this final increment is manually committed. No merge or push is performed by the agent.

`python -m frozen_eval.diagnose --help` exposes the diagnostic harness. It reuses `evaluate.run(mode=extract)` for live data/checkpoint acquisition, `open_cache` for file validation, the existing protocol/compatibility checks, and the existing probe harness for optional validation scores. It introduces no competing encoder or dataset implementation. Instructor Python, historical jobs, configurations, checkpoints and baseline results remain unchanged.

Formal window/count and aggregation choices are still unresolved. Nothing in this implementation approves a new scientific protocol or authorizes actual HPC execution. Synthetic figures/tests do not constitute baseline results.

## Inputs and selection

The [distributed sampling follow-up](smoke_sampling.md) adds `--smoke-sampling distributed|leading` to live and cache-only modes. Live omission defaults to leading; cache-only omission respects recorded provenance. Explicit distributed requests require the original seed. Sampling is nonformal only; no protocol gate is relaxed.

Use exactly one input mode:

- `--checkpoint PATH`: one encoder, with `--config`, `--dataset-root`, `--protocol`, `--cache-root` and a fresh `--output-dir`.
- `--checkpoint-dir DIRECTORY`: same extraction arguments, plus `--epochs 1 9 19 29` (default subset) or explicit `--all-epochs`.
- `--cache-index PATH [PATH ...]`: one or more existing evaluation cache indexes, with output/diagnostic options only. No raw data, encoder, GPU or current weight file is required. Recorded identities are validated against cache contents; cache indexes remain trusted caller inputs.

Epoch discovery matches only `ConvEncoder_<integer>.pth`, sorts numerically, and rejects missing/duplicate requested epochs. `ConvEncoder_step*.pth` is excluded. Multiple cache inputs must identify unique epoch checkpoints; anonymous/step-based caches may be analyzed singly but never attributed to a temporal trajectory. A suffix of 29 is zero-based epoch index 29, the thirtieth epoch.

`--split` permits train or valid only. Diagnostic/test visualizations are deliberately not offered. `--levels sample channel` is the default, keeping the [distinct representation axes](representation_diagnostics.md) explicit. Sample analysis requires a flatten cache; raw caches can be analyzed with `--levels channel`. No implicit pooling or flattening changes the evaluation protocol.

`--diagnostics` selects all, basic, spectral, off_diagonal and/or pairwise. Basic full-observation moments are always computed for dimensional/variance context. Unrequested expensive spectrum/pairwise/covariance calculations are skipped and their sections are null. `--no-plots` avoids Matplotlib entirely. `--parameter-plots` is optional and requires compatible flattened train/valid caches; it conflicts with `--no-plots`.

Caps and thresholds are explicit CLI options: spectral observation/matrix limits, statistics/feature block sizes, covariance/pair counts, near-constant std, rank tolerances, seed, plot samples, heatmap features and PCA fit samples. See `--help` and the core diagnostics document for definitions. Use the same settings when comparing checkpoints; do not tune them against test performance.

## Trajectory consistency

Across checkpoints, the harness requires identical ordered sample metadata/IDs, window/protocol, source-file inventory, preprocessing/noise policy, raw/flattened dimensions, saved config identity, extraction source, and target-cache hash. A mismatch fails rather than comparing incompatible runs silently. Shared seeds then select the same spectral observations, feature pairs, distribution pairs and plotting rows when counts/dimensions match.

Whole-file identity does not certify global simulation independence when data are repackaged. The existing identity limitations remain visible. Comparing checkpoints with a different saved configuration or extraction source requires fresh, deliberately compatible extraction; this strict trajectory workflow will reject mixed provenance. It is intended for epochs within the preserved VICReg run, not silently pooling different experiments.

Each epoch has a separate output folder and cache identity includes checkpoint/state/config/source/data hashes. Epoch output, CSV rows and manifests retain the actual checkpoint hash. Step names are never interpreted as global training steps. The root completion manifest is written only after all selected checkpoints succeed; partial directories remain for inspection and cannot be overwritten automatically.

## Headless figures

`plotting.py` uses Matplotlib Agg with writable temporary cache locations if cache environment variables are unset. `requirements-visualization.txt` declares Matplotlib separately from unchanged core requirements. No dependencies were installed locally. On HPC, review any missing dependency installation in an idle/cloned environment rather than modifying the read-only working overlay in use.

A full diagnostic selection generates, per representation level:

| Figure | Scope |
|---|---|
| `eigenspectrum.png`, `eigenspectrum_log.png` | Recorded full/subsampled covariance spectrum; zero eigenvalues omitted from logarithmic axes with an explicit count |
| `cumulative_variance.png` | Cumulative explained variance and 90/95/99% reference lines |
| `std_distribution.png` | All feature standard deviations and configurable near-constant threshold |
| `covariance_heatmap.png`, `correlation_heatmap.png` | At most 32 evenly spaced feature coordinates by default; moments use all observations; undefined correlations masked |
| `pairwise_distributions.png` | The configured deterministic sampled/all distinct pairs; undefined zero-norm cosines excluded and counted |
| `norm_distribution.png` | At most 256 deterministic observations by default; full norm summaries remain in diagnostics JSON |

Titles/labels retain level, n/d, split when available, latent units, sampling context and smoke status from the cache. Heatmap feature indices and observation sample indices are saved, not silently interpreted as full matrices/distributions. Constant features, zero covariance, zero log values and missing optional labels are handled explicitly. Core statistics remain unchanged by plotting. Extra passes for heatmaps/histograms add CPU/I/O work; bounded memory does not imply zero plotting cost.

The root `effective_rank_comparison.png` compares per-level effective rank and participation ratio across epoch labels. A missing spectral selection is labeled rather than plotted as zero. Sample and channel ranks have different feature/observation axes and must be interpreted separately. Exact PNG reproducibility is tested within one environment; fonts/Matplotlib/BLAS versions can change rendering or degenerate eigenspace orientation across platforms.

## Physical-parameter and probe views

`--parameter-plots` fits a two-component unsupervised PCA on training embeddings only, using at most 512 uniformly selected training samples by default. The same training mean/components transform validation. It uses a feature-blocked Gram fit, records training sample IDs/indices and seed, and fixes each component sign by its largest absolute loading. Constant/unsupported components become zero. Alpha/zeta are used only to color plots, not to fit PCA or update the encoder. Color limits come from training labels. Raw feature width remains unchanged for probes; this PCA is a visualization only.

`pca_alpha.png` and `pca_zeta.png` show train/valid side by side, with bounded plotting sample counts and PCA provenance in `physical_parameters.json`. The exact training mean/components are saved in scratch-only `pca_transform.npz`, with its hash in that provenance record. Each checkpoint fits its own training PCA: PC coordinates are not aligned across checkpoints and must not be read as a common coordinate trajectory. Visual separation does not establish prediction quality.

The programmatic `plot_validation_predictions(valid, predictions_standardized, training_normalizer, sample_ids, output_dir)` provides validation prediction-versus-target and error histograms. It requires exact sample-ID alignment, validation only, finite N×2 predictions, and train-fitted normalization. The CLI does not automatically persist per-example predictions; callers with an existing probe object can use this helper without fitting another model. No test-set visualization is allowed.

`--probe-mode linear|knn|both` optionally calls the shared evaluation harness per checkpoint, writing a `probes/` directory and appending validation MSE to trajectory rows. Those scores always describe the flattened sample-feature probe, including when attached to a channel-statistic row; they are not channel-observation probes. Defaults do not refit probes. For cheap functional tests, explicitly use `--probe-epochs 3 --probe-warmup-epochs 0 --probe-knn-neighbors 1 5`. These small-run scores are not scientific estimates. Full probe settings still come from saved config and validation-only selection.

## Outputs and compute accounting

Each checkpoint folder contains `diagnostic_manifest.json`, `representation_metrics.csv`, `eigenvalues.csv`, and a directory per selected level with `diagnostics.json`, optional `plot_data.json`, `figure_manifest.json`, and `figures/`. Live extraction adds `extraction/cache_index.json`; optional probes and PCA add their own subdirectories.

The root exports:

```text
diagnostic_manifest.json
representation_metrics.csv
eigenvalues.csv
checkpoint_trajectory.csv
effective_rank_comparison.png   # unless --no-plots
```

CSV metrics include rank/attainable rank, effective rank/ratio, participation ratio, full and spectral covariance traces, near-constant fraction, leading share, explained-variance component counts, sample/observation dimensions, epoch/hash, and optional validation scores. Eigenvalues are long-format rows. Skipped metrics are blank/null, not zero observations. All files stay outside Git; raw caches stay separate on scratch.

The root manifest records source hashes, diagnostic configuration, protocol, formal/smoke status, checkpoint identities, warnings, run wall/process CPU seconds, process RSS high-water mark, requested device, Slurm job ID and CUDA allocator high-water mark when available. RSS/CUDA peaks are process-lifetime values and may include earlier work in a reused interpreter; they are not isolated kernel or allocation accounting. Use Slurm accounting for billed allocation/GPU hours. No unmeasured full-run throughput, storage or VRAM estimate is asserted.

## Launcher and examples

`jobs/diagnose.sbatch` defaults to course account, CPU partition `n2c48m24`, four CPUs, 16 GB, 15 minutes, and requeue. It calls only the diagnostic module through the existing read-only container runner. GPU extraction requires overriding scheduler partition/GRES and explicitly requesting `--mem=32G`, passing leading wrapper `--gpu`, and passing Python `--device cuda:0`. `--check-only` is a leading wrapper option; it checks runner paths without executing a container. It is not a real environment test.

Cached functional example, for owner execution on HPC after creating CHECK_ROOT and completing extraction in [the runbook](hpc_smoke_tests.md):

```bash
bash "$REPO_ROOT/scripts/hpc/job_control.sh" submit "$CHECK_ROOT/jobs/diagnostic-example" -- \
  --export=ALL --partition=n2c48m24 --gres=none --mem=16G \
  --output="$PROJECT_ROOT/logs/%x_%j.out" --error="$PROJECT_ROOT/logs/%x_%j.err" \
  "$REPO_ROOT/jobs/diagnose.sbatch" \
  --cache-index "$CHECK_ROOT/extraction-29/cache_index.json" \
  --output-dir "$CHECK_ROOT/diagnostic-example" \
  --split valid --levels sample channel --smoke-limit 32 --smoke-sampling distributed --seed 42 \
  --max-spectral-observations 32 --max-spectral-matrix-dim 128 \
  --plot-samples 32 --parameter-plots --pca-fit-samples 32
```

For live checkpoint trajectories, use `--checkpoint-dir "$RUN_DIR" --epochs 1 29` initially, followed by 1/9/19/29 only after measured cost is understood. Provide the same config/protocol/data/cache arguments as the evaluation harness. Live diagnostic extraction reuses evaluation's train+valid extraction even when only one split is diagnosed; cache-only analysis opens only the selected split unless PCA/probes need both. Test index entries are ignored.

The full [staged HPC command sheet](hpc_smoke_tests.md) covers environment verification, extraction, probes, diagnostics and trajectories. No commands in that sheet have been executed by the agent. The 15-minute defaults are request templates, not measured run estimates. Preemption/requeue does not restore partial diagnostic state; choose new output paths and inspect incomplete caches before retrying.

## Tests and interpretation

Synthetic tests cover image creation/reproducibility, zero/constant handling, absence of optional labels, training-only PCA and inverse/test guards, validation prediction alignment, epoch discovery, sorted cache-only/live trajectories, sample-order mismatch, diagnostic selection, complete mock extraction→probe→diagnostic→plot→CSV/JSON integration, and CPU/GPU wrapper argument forwarding.

High rank does not guarantee useful physics, low rank need not be undesirable, residual covariance loss does not prove collapse, PCA separation is not a probe score, and different regularization losses need not share comparable magnitudes. Combine diagnostics with standardized alpha/zeta regression after the formal evaluation protocol is resolved.

Owner-reported validation at b80126a and the accepted-but-not-completed 16G diagnostic submission are recorded in [the HPC findings](hpc_validation_followup.md). Acceptance does not establish actual peak memory or successful execution. Use the new submission/completion helper and fresh output paths; preserve existing leading caches.
