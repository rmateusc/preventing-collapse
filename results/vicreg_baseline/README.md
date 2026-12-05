# VICReg baseline result record

This directory contains small provenance artifacts only. It contains no verified downstream results or complete training curve.

- `manifest.json`: versioned experiment metadata. Repository configuration was inspected locally. Run identifiers, parameter counts, runtime, checkpoint paths and endpoint validation values are owner-reported and explicitly unverified. Unknown training revision, dataset revision, seed, hashes and evaluation protocol remain `null`.
- `pretraining_metrics.csv`: header only because original logs are not available locally. An empty file of records means no verified log observations have been imported, not a zero loss or failed run.
- [Baseline provenance](../../docs/baseline_provenance.md): reported log/dashboard metrics, evidence distinctions, source caveats and artifact inventory.
- [Experiment record conventions](../../docs/experiment_records.md): schema, import behavior and review rules.

No dashboard-derived values have been converted into a curve. No synthetic parser fixtures are scientific results.

## Import on HPC, only when authorized

Use the existing environment and source checkout. This utility uses only the Python standard library and needs no GPU, dataset or checkpoint access. Run it directly from an activated HPC shell:

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/physical-representation-learning"
python "$REPO_ROOT/scripts/parse_slurm_log.py" \
    "$PROJECT_ROOT/logs/vicreg_full_57309.out" \
    --output-dir "$PROJECT_ROOT/provenance/vicreg-57309-import"
```

The output directory must not exist. It receives `parsed_log.json` and `pretraining_metrics.csv`; repeated imports require a distinct directory. Do not copy the raw log into Git. Inspect warnings, attempt boundaries, completion evidence, source references and all expected zero-based epochs `0..29`. Verify the selected run against the saved configuration and Slurm accounting before promoting any small extracted result into this directory.

Keep every duplicate observation in the raw structured import. Resolve duplicates/restarts through explicit review rather than silently choosing the lowest/final value. The stdout parser cannot establish scheduler success, total GPU consumption, dataset integrity or downstream quality. Parsing a completion marker alone does not certify a valid complete 30-epoch run.
