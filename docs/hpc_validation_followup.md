# HPC validation findings and follow-up status

## Evidence supplied by the owner

These observations were supplied for revision `b80126ae86c9118d2577e7fcabb74a3a4a675c45`. The agent has not connected to HPC or independently inspected logs/accounting/caches. Values below are reported HPC observations, not new local experiments.

| Item | Owner-reported result |
|---|---|
| Environment | Python 3.11.18; PyTorch 2.8.0+cu126; NumPy 2.4.6; Matplotlib 3.11.2 |
| Unit validation | 82 passed, zero failed/skipped, 18.25 seconds |
| Plotting dependency | Matplotlib installed without upgrading existing dependencies |
| Histogram fix | Regression tests passed |
| Baseline preservation | Original VICReg checkpoint/config checksums unchanged |
| Data loading | Real Active Matter loading succeeded; target order verified as alpha, zeta |
| GPU extraction | Slurm job 58771 completed; 32 train and 32 valid float32 embeddings, width 25,088; all finite |
| CPU diagnostic submission | Initial 32G request rejected on n2c48m24; 16G override accepted as job 58792 |
| Diagnostic execution | Job 58792 was pending at time of the supplied report; success/peak memory not established |

Leading-window cache observations:

| Quantity | Train | Validation |
|---|---:|---:|
| Samples | 32 | 32 |
| Unique alpha value | -1 | -3 |
| Unique zeta value | 1 | 1 |
| Alpha/zeta target std | 0 / 0 | 0 / 0 |
| Overall embedding std | 1.081184 | 1.0764351 |
| Mean per-feature std | 0.011533671 | 0.25801098 |

Each subset represented one trajectory with highly overlapping windows. Embedding variability alone does not demonstrate absence/presence of collapse. Constant targets make these unsuitable for meaningful functional checks of both z-score regression targets; preserve them as successful extraction artifacts, not formal performance results.

## Approved implementation response

The owner combined the proposed A/B follow-ups into one commit increment: optional distributed smoke sampling/provenance/legacy handling and tests; CPU default 16G; explicit CPU memory overrides; safe submission/job-ID/completion gates; fresh-run workflow. This is proposed software awaiting manual review/commit until the owner commits it. No existing HPC cache, job, model artifact or environment was changed by the agent.

`jobs/evaluate.sbatch` keeps its original one-A100/32G defaults. `jobs/diagnose.sbatch` changes CPU memory to 16G, retaining the course account, n2c48m24, four CPUs, requeue and wrapper behavior. GPU diagnostic examples explicitly request 32G with GPU partition/GRES overrides. Acceptance of 16G is not proof that every diagnostic workload fits; actual MaxRSS/runtime still needs measurement.

The submission helper publishes a job_id only after successful, valid `sbatch --parsable` output. Its completion gate requires an unambiguous completed parent job with exit 0:0 before dependent stages. Failed records remain for inspection without a fabricated ID. New runs use fresh scratch directories and preserve all earlier artifacts.

## Remaining scientific protocol ambiguity

The owner reports 12,950 four-frame training windows and 1,776 validation windows. With 81-step trajectories, paired 4-frame contexts/targets yield 74 windows at stride 1; 175×74=12,950 and 24×74=1,776. Paired 16-frame windows yield 50 windows; 175×50=8,750 and 24×50=1,200, matching the brief's counts.

This is a plausible arithmetic explanation, **not confirmed instructor guidance**. The canonical evaluation context, sample-count interpretation and aggregation remain unresolved. Do not reinterpret four-frame weights, alter split membership, force counts, approve a smoke protocol as formal, or begin new regularization/encoder-training experiments.

## Next verification

After manual commit/synchronization, follow [the updated runbook](hpc_smoke_tests.md): CPU imports/tests; fresh distributed extraction of epoch 29; inspect both target diversities; CPU probes/diagnostics at 16G; extract epoch 1 only; compare identical distributed samples on CPU; review accounting/artifact checksums. None of those new stages has been performed by the agent. The existing final leading cache and job 58792 remain independent historical artifacts.
