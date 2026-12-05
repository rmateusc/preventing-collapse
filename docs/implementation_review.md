# Implementation review — Milestones 1–3

Historical review snapshot: the final combined milestone increment was subsequently committed as 863b37c, and the histogram fix as b80126a. [Current owner-reported HPC validation](hpc_validation_followup.md) and the [distributed smoke/resource follow-up](smoke_sampling.md) supersede pending status/test counts below without rewriting this historical snapshot.

## Review status and Git workflow

This is the review record for the final **uncommitted** combined Milestone 3.2/3.3 increment. The owner requested combining those increments, changing the original nine-commit plan to eight implementation commits. Seven preceding commits have been manually completed. No commit, push, PR, merge, HPC connection or job submission has been performed by the coding agent.

| Increment | Revision | Result |
|---|---|---|
| 1.1 | `b63a368` | Project documentation and baseline provenance |
| 1.2 | `9e324c6` | HPC setup guide and portable launchers |
| 1.3 | `bf0b386` | Experiment records and Slurm-log import |
| 2.1 | `548f7bc` | Frozen loading, data adapter and caches |
| 2.2 | `1a398f3` | Train-only normalization and linear/kNN probes |
| 2.3 | `529049e` | Evaluation CLI, exports and launcher |
| 3.1 | `d8649ba` | Core representation statistics and spectra |
| Combined 3.2/3.3 | Pending manual review/commit | Headless figures, training-fitted PCA, diagnostic CLI/trajectories, launcher and smoke-test sheet |

Starting main revision is `00c661f`; instructor reference is `bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`. The current branch is `probes-diagnostics`. Git comparisons show no instructor Python changes; the original three historical jobs remain unchanged. The previously added generic job received the brief-required requeue directive in 2.3. Nothing here fixes or reruns the completed VICReg baseline.

After manually committing this increment, verify:

```bash
git status --short --branch
git branch --show-current
git log --oneline main..HEAD
git diff --stat main...HEAD
git diff main...HEAD -- physics_jepa/
git diff bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db -- physics_jepa/
git ls-files AGENTS.md CLAUDE.md GEMINI.md .agents .agent .codex .claude .local-ai
git check-ignore -v AGENTS.md
```

Expect a clean tree, this branch, eight implementation commits relative to the starting main, empty instructor-source diffs, no tracked local-only agent context, and an exclusion for AGENTS.md. Do not merge into main. GitHub state must be verified by the owner; local tracking refs alone do not prove remote visibility/current state.

## Implemented structure

```text
README.md, ENV.md, requirements.txt, requirements-visualization.txt
configs/                         original experiment settings preserved
physics_jepa/                    original instructor code preserved
frozen_eval/
    encoder.py, data.py, cache.py
    preprocessing.py, probes.py, evaluate.py
    diagnostics.py, plotting.py, diagnose.py
jobs/
    baseline.sbatch, baseline_test.sbatch, vicreg_full.sbatch  preserved
    experiment.sbatch, evaluate.sbatch, diagnose.sbatch      new infrastructure
scripts/
    hpc/init_project.sh, hpc/run_container.sh
    parse_slurm_log.py
    ... original dataset launchers preserved
docs/
    project_overview.md, baseline_provenance.md, hpc_environment.md
    experiment_records.md, evaluation_protocol.md, frozen_probes.md
    evaluation_harness.md, representation_diagnostics.md
    diagnostic_harness.md, hpc_smoke_tests.md, implementation_review.md
results/vicreg_baseline/          small metadata; metrics header-only pending logs
tests/                           synthetic correctness/integration tests
```

## Reused functionality and changes

Original ConvEncoder reconstruction, checkpoint tensor layout, data context reads/resizing and Hydra conventions are reused. New adapters explicitly name alpha/zeta targets, freeze inference, retain sample identity, reject incompatible caches and prevent silent protocol/subset changes. The old linear head is not reused because its flattened feature width is incompatible and its target statistics are fixed constants; the replacement is still exactly one linear layer with MSE/AdamW.

The evaluation framework fits normalization on training only, selects linear epochs/configurations and kNN candidates on validation only, requires test opt-in for final probe evaluation, and writes selection before opening test. It exports small metric/provenance reports and keeps arrays outside Git. kNN is exact, bounded-memory CPU search with explicit Euclidean/uniform or inverse-distance choices.

Diagnostics distinguish sample and channel axes, full and subset spectra, empirical attainable rank, undefined conditions/cosines, sampled feature-pair summaries and descriptive thresholds. The final increment adds Agg PNGs, exact saved training-PCA transforms, optional validation error plots, epoch discovery/sorting, strict cross-checkpoint identity checks, optional shared probe scores and structured trajectory exports. Diagnostic/test visualizations are not exposed. No new regularization objective or backbone training is implemented.

The log importer is standard-library only, retains duplicates/restarts and separates batch losses from epoch validation. Baseline values in documentation/manifests remain owner-reported; no HPC log history has been imported. No curves, downstream results, rank measurements or actual baseline figures are fabricated.

## Local-only context and artifacts

AGENTS.md is local, untracked and excluded through `.git/info/exclude`; equivalent agent-context patterns were added there. The tracked `.gitignore` was not changed for AI context. No private implementation scratchpads or conversation summaries are included in this commit.

Raw datasets, model weights, embedding caches, logs, environments and generated figures remain outside tracked artifacts. Unit tests create temporary artificial weights/caches/figures only. PCA transforms and prediction figures created by the APIs are scratch artifacts, not tracked backbone weights or project findings. Scientific documentation and small reviewed provenance files are shared in Git.

## Validation

The current local suite passes **76 tests**, including core math, frozen-state checks, normalization/leakage gates, known synthetic linear recovery, hand-checkable neighbors, parser fixtures, cache integrity, sampled/exact spectral agreement, zero/constant/rank-deficient representations, deterministic headless figures, training-only PCA, validation prediction alignment, full mock pipeline/trajectory integration, and launcher argv handling. Plot tests require optional Matplotlib and skip if absent; it is present locally, so those tests ran.

Bash syntax and both CLI help entry points pass. Documentation links/whitespace and full diff checks are reviewed before delivery. Synthetic previews of spectra/distributions/PCA were visually inspected for readable labels and smoke status. These are implementation checks, not scientific experiments. Existing local Matplotlib emitted dependency deprecation warnings during initial testing; font caches use writable temporary paths, and the final test command suppresses DeprecationWarning noise without suppressing test failures.

No dependency was installed. The local environment lacks h5py, Hydra/OmegaConf, timm and The Well; real HDF5/schema handling, saved-config composition, original encoder import, actual checkpoint reconstruction, Singularity mounts/overlay activation, CUDA and SLURM behavior remain unverified HPC integration points. Synthetic mocks do not certify those paths.

## Open scientific and engineering limits

- The official brief is now inspected and its supplied YAML matches the repository. Counts 8,750/1,200/1,300 and normalized regression requirements are confirmed, but the fixed evaluation window/context construction and aggregation rule are not specified sufficiently to reconcile the four-frame baseline. Formal evaluation remains gated. No arbitrary subsets or pooling workaround are selected.
- Actual HDF5 scalar meanings/values/order must be verified on HPC. New labels are explicitly read by names rather than legacy metadata order; no real file has been inspected locally.
- Baseline run Git HEAD, dataset revision, full validation history, environment lock, seeds and artifact hashes remain missing/unverified. Preserve nulls and owner-report evidence labels.
- Historical gradient accumulation, warmup, noisy validation, weights-only resume, overwritten step names and DDP limitations remain unchanged. Requeue is not full application-state restoration.
- Exact kNN and wide-feature Gram diagnostics can be computationally expensive. Statistics/plot/PCA caps and feature widths must be measured on real caches. Subsampled rank/heatmaps/distributions are not full-data evidence without their recorded context.
- Trajectory comparison is intentionally strict about saved config/source, sample order and target hashes. Repackaged duplicate trajectories cannot be ruled out solely by shard hashes. Individual PCA axes are not aligned across checkpoints.
- Finite default thresholds, Euclidean kNN choices, bias settings and visualization flattening are documented choices; final protocol clarification governs formal evaluation.
- Interrupted evaluation outputs/incomplete caches are refused on retry. Owner inspection/fresh output paths may be needed after preemption. No automatic full training-state restart was added.
- Plot rendering/PCA orientation can vary across numerical/font environments. Record exact installed versions and retain saved transforms for figure reproduction.

## HPC readiness, compute and next work

[The staged command sheet](hpc_smoke_tests.md) provides branch synchronization, artifact checks, CPU imports/unit tests/split inspection, small encoder extraction, CPU probes, diagnostics/plots, two-checkpoint trajectories, monitoring and troubleshooting. It is prepared but not executed. Complete the final manual commit first, obtain explicit authorization for each real compute stage, and resolve scientific protocol ambiguities before full evaluation. Keep test locked until the method/protocol is finalized; no test visualization should guide research.

The coding agent consumed **zero HPC GPU-hours**. The prior successful VICReg runtime is an owner-reported historical result, not new implementation compute. Short-job defaults are request templates only. Full GPU/CPU/storage estimates must come from actual initialization/throughput/VRAM/cache measurements; no unsupported forecast is provided. Avoid idle GPU allocations while running CPU-only plots/kNN.

Recommended research sequence: verify the preserved baseline artifacts/environment, clarify the canonical evaluation protocol, complete staged functional validation, establish standardized full train/valid probe and diagnostic results, then investigate baseline failure modes. SIGReg, unregularized JEPA and any original criterion require a separately approved research implementation after this infrastructure phase. The team owns scientific ideas, analysis, final claims and references.
