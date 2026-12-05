# Project overview

See [assignment evidence and the current evaluation protocol](evaluation_protocol.md) for confirmed requirements and remaining context/count and aggregation ambiguities.

## Objective and current status

Study whether learned representations of Active Matter retain physical information while avoiding complete or dimensional collapse. Compare standardized frozen linear and kNN regression with representation statistics; high rank alone does not establish physical usefulness.

The project owner reports completion of the original 30-epoch VICReg baseline on NYU Cloud Bursting. [Baseline provenance](baseline_provenance.md) records the supplied results and verification limits. The `frozen_eval/` package provides extraction, provenance-checked caches, [linear/kNN probes](frozen_probes.md), the [evaluation CLI](evaluation_harness.md), and core [representation statistics](representation_diagnostics.md). Formal protocol gates remain in place. Headless plotting and the [diagnostic/trajectory harness](diagnostic_harness.md) are now implemented; the owner reports initial HPC tests/data loading/extraction passed; [distributed smoke validation and resource corrections](hpc_validation_followup.md) plus formal protocol resolution remain pending. No novel training objective is included in this implementation phase.

## Requirements and open protocol decisions

The owner supplied the official 8-page brief during extraction development. The [protocol evidence record](evaluation_protocol.md) identifies the document and relevant pages.

| Topic | Confirmed requirement / remaining action |
|---|---|
| Comparisons and contribution | VICReg, SIGReg and no anti-collapse baseline, plus an original criterion. These objectives are outside the current infrastructure scope. |
| Data and counts | Active Matter only; stated counts 8,750 train, 1,200 validation, 1,300 test. Mapping those counts to the four-frame checkpoint remains unresolved. |
| Context and aggregation | Training frame changes are allowed, while evaluation is fixed; precise evaluation windows and raw-map aggregation are unspecified. Formal extraction stays gated. |
| Parameter budget | Strictly fewer than 100 million total parameters. Historical component counts are owner-reported in provenance. |
| Evaluation | Frozen backbone, single linear layer and kNN regression, continuous alpha/zeta, z-score targets and MSE. No classification, MLP/attentive heads or end-to-end finetuning. |
| Compute | Cloud Bursting, course allocation, 300 GPU hours per student, checkpoint/restart and requeue. Local synthetic correctness tests remain explicitly authorized by the owner. |
| Deliverables | 6–8-page ICML 2026 report with contributions/LLM-use statement and compute accounting; reproducible code, configs, weights, logs, evaluation script and environment files. Due date/presentation details deferred. |

Fit target normalization and any fitted feature preprocessing on training data only. Select hyperparameters and checkpoints on validation only. Keep test data locked during development and require explicit opt-in for final test evaluation. Use no additional datasets or external pretrained models, and never train the backbone on physical parameter labels.

## Existing architecture and objective

The original Python source under `physics_jepa/` matches instructor reference `bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db` at the initial documentation inspection. Verify with:

```bash
git diff bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db -- physics_jepa/
```

Source anchors below refer to that unchanged implementation.

- `JepaTrainer.pred_fn` encodes context and target with the same encoder and predicts the future embedding from context. Both branches receive gradients; there is no detached or EMA target encoder ([train_jepa.py, line 12](../physics_jepa/train_jepa.py#L12)).
- `ConvEncoder` uses a 3D stem and staged temporal/spatial downsampling, then 2D processing after the temporal axis collapses ([model_utils.py, line 90](../physics_jepa/utils/model_utils.py#L90)). Residual blocks use depthwise convolutions, LayerNorm, channel expansion, GELU, layer scaling, and residual connections (line 61).
- `ConvPredictor` uses 2D convolutions and a residual block ([model_utils.py, line 277](../physics_jepa/utils/model_utils.py#L277)).
- `get_model_and_loss_cnn` creates the encoder/predictor and binds VICReg with five chunks ([model.py, line 11](../physics_jepa/model.py#L11)).
- `vicreg_loss_3d` flattens batch/time/spatial positions into observations, shuffles them, and averages chunk losses (line 27). `vicreg_loss` combines prediction MSE, a standard-deviation floor of 1 on both views, and squared off-diagonal covariance penalties (line 77). The variance penalty discourages constant outputs; covariance discourages redundant channels. This is not a guarantee of useful sample-level features.

For four frames and 224×224 inputs, the Fall 2026 architecture implies raw output `B × 128 × 14 × 14`. This is derived from source, not measured from the HPC checkpoint. Flattened sample features have 25,088 dimensions; channel-level VICReg statistics have 128 features with spatial positions included among observations. These representation levels are not interchangeable.

## Configuration and data flow

`configs/train_activematter_fall26.yaml` composes dataset `active_matter`, model `conv_small`, and probe `linear`, then overrides model widths to `[16, 32, 64, 128, 128]` and block counts to `[3, 3, 3, 9, 3]`. Composition and command-line overrides use [utils/hydra.py, line 10](../physics_jepa/utils/hydra.py#L10).

The dataset default specifies 11 channels, resolution 224, and offset 1. `WellDatasetForJEPA` maps `val` to `valid` and reads `<dataset-root>/data/<split>` ([data.py, line 31](../physics_jepa/data.py#L31)). It indexes each trajectory into context/target pairs requiring `2F` frames, using configured stride. For trajectory length `T`, valid-window count is `floor((T-2F)/stride)+1` when `T >= 2F` (line 91). Thus examples are temporal windows, not necessarily distinct simulations or trajectories.

The loader reads contiguous context and subsequent target blocks, optionally resizes them, and adds independent Gaussian noise to both ([data.py, line 174](../physics_jepa/data.py#L174)). It returns physical parameters even when the JEPA objective does not consume labels. Raw field reads in this path do not apply field normalization; target normalization in downstream code is separate.

Physical labels use HDF5 scalar-key iteration excluding `L` (line 114), whereas metadata explicitly names `[zeta, alpha]` (line 658). Existing normalization constants are commented as `[alpha, zeta]` ([finetuner.py, line 46](../physics_jepa/finetuner.py#L46)). Actual HDF5 keys and parameter meanings must be checked explicitly before reporting per-target metrics.

## Evaluation functionality to reuse

`JepaFinetuner.load_model` reconstructs the original encoder, loads a checkpoint, removes `module.` prefixes, and sets evaluation mode ([finetuner.py, line 469](../physics_jepa/finetuner.py#L469)). Parameter freezing occurs at line 236; inference uses `no_grad()` at line 536. Embeddings are buffered into HDF5 caches at line 244; `EmbeddingsDataset` supports HDF5/array access ([data.py, line 294](../physics_jepa/data.py#L294)).

Reuse the original architecture, configuration conventions, and sound data/extraction components. The existing finetuning code is not yet a compliant standardized evaluation pipeline: it offers excluded head types, hard-coded target statistics, insufficient cache provenance, and an incompatible linear feature shape. A common kNN evaluation path is not present.

Planned outputs include per-target and aggregate MSE, with normalized-target and physical-unit conventions explicitly identified; selected validation hyperparameters; train-fitted normalization; checkpoint/split identity; sample counts; feature shape; seed; and runtime. Final scoring and aggregation must be checked against the brief.

Planned diagnostics include variance, near-constant dimensions, norms, covariance/correlation, pairwise similarity/distance, covariance spectrum, effective rank, participation ratio, numerical rank, and explained variance. Always record observation/feature axes and attainable rank `min(n-1, d)`. Residual covariance loss, low empirical rank with few observations, and PCA visual separation are not by themselves evidence of harmful collapse or predictive usefulness.

## Known implementation limitations

| Limitation | Source and consequence |
|---|---|
| Linear feature mismatch | `finetuner.py:511` creates a head with input width 128; `RegressionHead.forward` at `model_utils.py:337` flattens the spatial map. No pooling reconciles 25,088 features with 128 inputs. |
| Fixed target statistics | `finetuner.py:46` uses fixed constants; replace this assumption in the future evaluation layer with training-fitted statistics and explicit label names. |
| Accumulation timing | `train.py:142–158` steps at batch index zero and has no explicit remainder flush; target global batch size is not applied consistently. |
| Microbatch statistics | `train.py:145` computes VICReg per microbatch; accumulation does not enlarge the statistics batch. Spatial positions also contribute observations. |
| Warmup | `train.py:99` derives epoch warmup only for iterable datasets, so the requested two-epoch warmup is skipped for this map-style loader. |
| Step checkpoints | `train.py:187–195` uses within-epoch indices, overwriting repeated filenames across epochs. Use epoch checkpoints for trajectories. |
| Resume | Checkpoints save component weights, not optimizer/scheduler/RNG/accumulation state. SLURM requeue does not restore full training state. |
| Dataset controls | `data.py:613–643` accepts options such as fields, example limits, and prediction horizons without forwarding them to the dataset. |
| Validation noise | `data.py:682–698` forwards training-stage noise into pretraining validation. Evaluation should use deterministic noise-free inputs unless the brief requires otherwise. |
| Cache identity | `finetuner.py:249–258` cache names omit full checkpoint/configuration/protocol identity; do not silently reuse them. |
| Multi-GPU | `train.py:356–358` assigns DDP wrappers only to a loop variable; model components are not replaced. The historical run used one GPU. |
| Alternative loss | BCS Gaussian matching exists at `model.py:153`; its wrapper recreates the object each call, resetting projection step state. It is not selected by the Fall 2026 config. |
| Reproducibility | JEPA CLI has no seed option; random initialization, noise, and loss shuffling were not controlled by a recorded project seed. |
| Launcher/config mismatch | The active-matter probe launcher selects the older four-stage small config, incompatible with the five-stage Fall 2026 checkpoint. |
| Empty data | `data.py:83` accesses the first index before the later empty-dataset check. |

Document these limitations without repairing or rerunning the historical training implementation in this phase.

## Development and compute conventions

Use one development branch, `probes-diagnostics`, with eight manually reviewed implementation increments: documentation; HPC setup; result provenance; extraction; probes; evaluation harness; statistics; and combined plotting/diagnostic integration. The owner explicitly combined the original final two increments. The owner stages and commits each increment; do not start the next until the preceding commit is confirmed complete.

Local work is limited to source/documentation development and small explicitly synthetic correctness tests. Such tests are not scientific experiments. Do not download Active Matter locally, install the HPC stack on the Mac, connect to HPC autonomously, submit jobs, or modify checkpoints. Future HPC command sheets are prepared for owner execution.

The historical scripts use `/scratch/af5338/dl_project`, the course account `ds_ga_1008_002-2026fa`, A100 partition `c12m85-a100-1`, Singularity, a persistent overlay, `/ext3/env.sh`, and offline W&B. Their paths are not portable. Preserve all three historical job scripts; portable setup belongs to the next increment.

Track only small scientific documentation and reviewed structured results. Keep data, weights, embeddings, raw logs, containers, and private agent context out of Git. Local AI instructions use `.git/info/exclude`, not changes to tracked `.gitignore`. `requirements.txt` gives broad upstream requirements rather than a locked HPC environment; exact installed versions must be exported on HPC. No editable package-install metadata exists, and optional plotting dependencies are declared in requirements-visualization.txt; installed versions still need environment exports.
