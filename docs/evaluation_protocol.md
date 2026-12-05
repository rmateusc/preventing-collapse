# Frozen evaluation protocol and extraction

## Assignment evidence received

The owner supplied `project (1).pdf` (8 pages) and `train_activematter_fall26.yaml` from Downloads. The PDF's SHA-256 is `e6b5645edcedf4226eb49aca3796200925984b77f475b1bd42bcdcf14c726cd4`. The supplied YAML is byte-identical to `configs/train_activematter_fall26.yaml`; both have SHA-256 `2423dcde37e0a29fab86f4d4d5963eb5f99f50ebe05cdb029c75f69701ccfa48`. The PDF is not copied into Git. Page references below identify assignment evidence, not additional authorization to execute experiments.

Confirmed requirements:

- Page 1: Active Matter only; 11 channels, processed resolution 224×224, raw simulations 81 steps; stated sample counts 8,750 train, 1,200 validation, 1,300 test.
- Pages 3–4: fixed data/splits/evaluation; reference YAML is an initial single-GPU configuration. Compare VICReg, SIGReg, and no anti-collapse term, then an original criterion. No alternative objectives are implemented in the current infrastructure phase.
- Page 4: freeze the encoder; use both a single linear layer and kNN regression on continuous alpha/zeta, z-score normalization and MSE. Classification, MLP/attentive heads, and backbone finetuning are prohibited. The brief acknowledges that the original linear probe is broken.
- Pages 5–7: Cloud Bursting via OOD, course allocation, 300 GPU hours per student; CPU partition `n2c48m24`; A100 partitions `c12m85-a100-1` and `c24m170-a100-2`. Checkpoint/restart and `#SBATCH --requeue` are required. The new generic `jobs/experiment.sbatch` and evaluation launcher now include requeue (corrected in Commit 2.3); historical scripts are preserved. Requeue also does not fix weights-only checkpoint resume.
- Page 7: train from scratch, Active Matter only, total model parameters strictly below 100 million; train-only weight updates, validation for selection, test only for final evaluation. Encoder/predictor and training configuration changes are allowed in research, but the owner currently requires preserving the instructor source/baseline.
- Pages 7–8: teams of 3–4, 6–8-page ICML 2026 report, contributions and LLM-use statement, compute accounting, code/configs/backbone weights/logs/evaluation script and `ENV.md`/requirements. Final due date and presentation format are deferred. Large submission artifacts remain on HPC rather than in Git.

Owner instructions additionally require training-only fitted normalization, explicit test opt-in, local synthetic correctness tests only, no autonomous HPC access, and reviewed commit-sized increments. The brief does not itself authorize an install, run, upload, or change outside those instructions.

## Unresolved window and aggregation protocol

The brief confirms the stated counts but does not specify which temporal-window construction yields them or how to aggregate raw latent maps for probes. The original dataset requires paired windows of length `2F`, so an 81-step trajectory with stride 1 has `82 - 2F` examples: 74 for F=4 and 50 for F=16.

A possible explanation is 175/24/26 trajectories with F=16: multiplying by 50 gives 8,750/1,200/1,300. Using F=4 on 175 trajectories gives the reported 12,950 training windows. The owner now reports 12,950 four-frame training windows and 1,776 validation windows, consistent with 175/24 trajectories. The sixteen-frame explanation is still not confirmed instructor guidance; see [the HPC follow-up](hpc_validation_followup.md). The brief allows changing training frames while declaring evaluation fixed, which leaves a checkpoint-specific evaluation mapping unspecified.

Changing the four-frame checkpoint's configuration to 16 is not a valid compatibility fix: the original encoder uses different 2D/3D stages. Do not relabel the architecture, choose arbitrary windows to force counts, pool by assumption, or retrain as part of this increment.

Options to resolve with the instructor/owner before formal evaluation:

1. Obtain a canonical evaluation window list/context specification and aggregation rule, then implement that fixed mapping for the existing checkpoint.
2. Obtain explicit confirmation that native checkpoint-context windows over the official split directories are the intended protocol and that reported counts are descriptive of another context. Record the resulting actual counts and chosen nonlearned feature transformation.

Neither option is selected here. `EvaluationProtocol` defaults to unresolved. Formal construction requires an approved protocol reference and expected split counts, and fails on count mismatch. Explicit smoke tests (1–128 leading or optionally [distributed windows](smoke_sampling.md)) are labeled nonformal and never advertised as performance estimates. No test split is needed to develop or test the infrastructure.

## Shared implementation

The new top-level `frozen_eval/` package leaves every instructor Python file unchanged.

- `encoder.load_config` reuses repository Hydra composition for reference or saved configs; prefer a checkpoint's resolved `config.yaml`. `load_encoder` reconstructs `ConvEncoder`, loads a weights-only component state dictionary, strips only uniform leading `module.` prefixes, checks exact shapes and finite tensors, and loads strictly. It freezes all parameters and sets evaluation mode on the requested device. It records checkpoint/config/state hashes, resolved configuration, source HEAD, dirty status and source-content hashes.
- `data.build_dataset` inspects only the requested Active Matter split and reuses `WellDatasetForJEPA` for original context reads/resizing, without noise or implicit subsets. It rejects nested shards unsupported by the original basename reader, inconsistent field schemas/channels, missing/non-finite named targets, and empty windows. HDF5 labels are read explicitly by names `alpha`, `zeta`, independently of legacy scalar/metadata ordering. Scalar or per-trajectory scalar arrays are accepted; other shapes fail clearly.
- `data.NamedWindowDataset` records ordered file/trajectory/window IDs, bounds, complete split count, explicit label order, file hashes and protocol. Unknown global simulation identity stays null. The legacy label tensor is not used. No normalization is fitted during extraction.
- `data.assert_disjoint` checks only the supplied datasets for repeated split names and identical shard/trajectory identities. Whole-file hashes catch exact duplicate shards, but cannot prove independence when trajectories are repackaged into different shards; authoritative simulation/trajectory identifiers remain required for stronger certification. It never opens test implicitly.
- `cache.extract_embeddings` uses inference mode, sequential batches, no workers/shuffling, no dropped final batch, finite-value checks and float32 NumPy memmaps. It checks the model matches checkpoint provenance and detects changed weights or buffers. A fixed private loader generator avoids consuming global loader RNG state. Raw shape is recorded; only explicitly requested `raw` or `flatten` is implemented, with no assumed pooling. Determinism still depends on the encoder/device operators; no cross-device bitwise guarantee is made.
- `cache.open_cache` requires full expected identity and validates metadata, file hashes, shapes and dtypes. It uses read-only memmaps. Caches must be outside the repository. Existing directories are refused; failure leaves an incomplete directory without a completion manifest, which cannot be reused silently.

Inventory hashes require a sequential read of every requested split shard, which may add significant HPC I/O. Extraction stores only one input/output batch in RAM plus model-state snapshots and metadata; large feature arrays are disk-backed. The original dataset still reads target frames even though probes use context only. Avoid opening the full feature matrix as a dense array later. Raw feature caches can be large: use measured dimensions/counts before allocating scratch storage.

## Programmatic interface (HPC only for actual data)

The [unified CLI](evaluation_harness.md) is available in Commit 2.3. The shared interfaces below are available now; this example is a nonformal train-only functional smoke test, not a scientific run or submission command:

```python
from pathlib import Path
from frozen_eval.encoder import load_config, load_encoder
from frozen_eval.data import EvaluationProtocol, build_dataset
from frozen_eval.cache import extract_embeddings, open_cache, SCHEMA_VERSION

# Supply existing HPC paths; never download data or weights locally.
config = load_config(saved_config_path)
encoder, provenance = load_encoder(encoder_path, config, device="cuda:0")
protocol = EvaluationProtocol(
    context_frames=config["dataset"]["num_frames"], stride=1,
    resolution=224, aggregation="raw", status="unresolved",
)
train = build_dataset(active_matter_root, config, protocol, "train", smoke_limit=32)
manifest = extract_embeddings(
    encoder, train, Path(scratch_cache_root) / "vicreg-train-smoke",
    provenance, aggregation=protocol.aggregation,
    repository_root=repository_root, device="cuda:0", batch_size=4,
)
expected = {
    "schema_version": SCHEMA_VERSION, "provenance": provenance,
    "dataset": train.cache_metadata(), "aggregation": protocol.aggregation,
}
features, targets, manifest = open_cache(
    Path(scratch_cache_root) / "vicreg-train-smoke", expected,
    repository_root=repository_root,
)
```

Construct train/valid adapters separately and call `assert_disjoint(train, valid)` before combined use. Test construction additionally requires `allow_test=True`; this is a technical gate, not a replacement for owner authorization or final-only test policy.

## Verification and remaining limits

Run `python3 -m unittest discover -s tests -v`. Synthetic tests cover checkpoint shapes/prefixes/freezing, mutation detection, raw/flatten dimensions, order/label alignment, partial batches, deterministic mock inference, cache checksums/metadata, outside-repository storage, split overlap, protocol/count gates and named targets.

The local interpreter has torch and NumPy, but lacks h5py, Hydra/OmegaConf, timm and The Well. No dependencies were installed. Therefore actual HDF5 inspection, original ConvEncoder import/config composition and real checkpoint reconstruction remain HPC integration checks; tests use tiny injected encoders and mocked base datasets. No real-data extraction, project-data probe fit, project data access or scientific result occurred locally; only synthetic correctness tests were run. Single-layer linear/kNN fitting is now implemented in Commit 2.2; see [probe methods](frozen_probes.md). The [unified harness](evaluation_harness.md) is now available.
