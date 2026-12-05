# Experiment records and log imports

## Version 1 experiment manifest convention

Use `results/<experiment>/manifest.json` for reviewed, small scientific metadata. The initial example is [the VICReg manifest](../results/vicreg_baseline/manifest.json). This is a documented JSON convention, not an executable schema validator. It introduces no new package requirements.

| Field | Meaning |
|---|---|
| `schema_version` | Integer format version, currently 1 |
| `experiment_name`, `model` | Run identity, architecture, objective and regularization |
| `evidence` | Distinguish locally inspected configuration, owner report and actual imported artifacts |
| `source` | Executed training Git revision (null until verified), instructor reference and repository |
| `training_configuration` | Config/launcher paths, overrides, saved-config verification status |
| `dataset` | Dataset revision/root, window construction, split verification, evaluation counts and label order |
| `random_seed` | Recorded seed, or null if unknown |
| `parameter_counts` | Encoder/predictor/total plus evidence classification |
| `compute` | Job ID, GPU type/count and successful allocation runtime in seconds; total project compute is separate |
| `wandb` | Run ID, logging mode, artifact reference |
| `completion` | Reported epoch count/status and independent verification flag |
| `checkpoints` | Component paths, zero-based epoch, hashes when known, availability and verification |
| `logs` | Scratch references and local availability |
| `validation_results` | Verified imported observations separate from reported endpoints |
| `downstream_results` | Null until standardized evaluations exist |
| `warnings` | Interpretation limits and unresolved metadata |

Unknown values are JSON `null`, not zero, empty strings, or a convenient local Git revision. An empty `verified_records` list means no verified observations are recorded. Preserve owner-reported values with their evidence labels rather than presenting them as independently observed. Record protocol and checkpoint selection separately from eventual test performance.

Manifests reference potentially large artifacts; never embed weights, embeddings, datasets, environment overlays or raw logs. Raw imports belong on scratch. Review structured results before tracking them; keep test results separate and gated by the finalized protocol.

## Standard-library Slurm log parser

Run `python scripts/parse_slurm_log.py --help` for the interface. The utility requires a log and a new `--output-dir`; it refuses an existing destination. It does not edit the source log, baseline manifest, configuration, checkpoint, or tracked result CSV.

It recognizes the actual instructor stdout messages:

- `Epoch N val loss: VALUE`: zero-based epoch index and mean of validation batch losses, as produced by `Trainer.val` and `compute_metric_means`. This is a batch-weighted mean, not necessarily a sample-weighted mean for uneven batches.
- `batch N loss: VALUE`: a single training batch loss; epoch is intentionally blank because that message does not contain it. Batch indices repeat across epochs.
- `all checkpoints saved to PATH`: trainer-finished marker and checkpoint-directory reference.
- `=== TRAINING COMPLETE ===`: shell job completion marker.
- `=== STARTING VICREG BASELINE ===`: explicit start marker used to count attempts.
- `=== SOURCE REVISION ===` followed by a hex revision, explicit YAML/PTH references, and printed `out_path`, `cache_path` and `run_name` fields: provenance hints only.

It does not reconstruct full YAML from repeated config printouts, invent missing checkpoint names, or parse epoch-averaged training losses that were never printed. Dashboard/interval training metrics require a separate W&B artifact workflow.

Outputs:

| Artifact | Content |
|---|---|
| `parsed_log.json` | Schema version, source path and SHA-256, observed records, references, completion markers, explicit attempt count and warnings |
| `pretraining_metrics.csv` | `attempt,line_number,epoch_index,batch_index,metric,value,aggregation` |

Epochs remain zero-based. Unknown epoch/batch fields are null in JSON and blank in CSV. The parser preserves repeated epochs and input order. Attempt 1 is the default until a second explicit start marker; without those markers a decreased epoch index only produces a restart warning, not a guessed segmentation. Preamble provenance belongs to its location in the log; verify source/config associations manually when concatenated attempts include metadata before start markers.

ANSI formatting is stripped and carriage-return progress output is split into logical lines. `line_number` identifies that logical line sequence, which can differ from a text editor's newline-only numbering. Invalid UTF-8 is replaced, and the recorded SHA-256 identifies the original bytes. Malformed/non-finite losses are excluded with warnings; valid zero losses are retained. Missing validation data, duplicate epochs, decreasing epoch indices, multiple explicit starts, and missing completion evidence for the final attempt all generate warnings.

Warnings are emitted to stderr and stored in JSON. Exit status 0 means parsing/export succeeded, **not** that training was scientifically valid or complete. I/O errors or existing output destinations return nonzero. Review warnings before using any import. A trainer-finished marker is distinguished from a shell-completion marker; neither establishes Slurm accounting success or the expected epoch count by itself. Unsupported log variants may require a parser update after inspecting the real artifacts.

## Reproducibility workflow

1. Preserve the original log on scratch and import into a fresh directory.
2. Verify its job/run identity, hash, executed revision, saved config and completion against HPC artifacts.
3. Check epoch coverage, duplicates and restart boundaries. Do not silently combine separate attempts.
4. Review small extracted records and provenance before updating the tracked experiment directory manually.
5. Keep reported dashboard metrics distinct from parsed epoch validation and individual batch losses.
6. Preserve unknown metadata and unresolved assignment requirements explicitly.

The parser never computes collapse conclusions from loss magnitudes. Representation diagnostics and standardized probes remain future work.

## Local correctness tests

```bash
python3 -m unittest discover -s tests -v
```

Parser tests use explicitly artificial strings and temporary logs only: successful extraction/references, missing metadata, incomplete runs, duplicate epochs/restarts, non-numeric/non-finite values, malformed lines, zero-based indexing, terminal formatting, output schema and overwrite refusal. These tests are not project experiments.
