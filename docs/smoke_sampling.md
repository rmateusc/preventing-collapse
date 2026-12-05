# Distributed smoke-test sampling and cache provenance

## Scope

The owner-approved follow-up combines distributed smoke sampling and HPC resource/runbook corrections into one reviewable increment. Historical training, architecture, objectives, physical-parameter prediction algorithms and formal split/window construction remain unchanged. Only nonformal smoke membership changes when explicitly requested.

The owner reported that the first 32 windows per split came from one trajectory and constant targets. That verifies an extraction path but does not exercise both regression targets or establish representation quality. [HPC findings](hpc_validation_followup.md) distinguish these reports from local tests and proposed runs.

## Interface and selection

Both evaluation and diagnostic CLIs accept:

```bash
--smoke-limit 32 --smoke-sampling distributed --seed 42
--smoke-limit 32 --smoke-sampling leading
```

For live extraction, omission of `--smoke-sampling` retains leading-window behavior. Explicit CLI sampling requires a smoke limit; distributed sampling is forbidden in formal mode. Existing 1–128 smoke limits remain; actual count is min(requested, available). Smoke access to test is rejected even with a test opt-in. Formal train/valid/test boundaries, counts, context/target construction and approval gate remain unchanged.

Distributed strategy version 1 uses only the existing ordered index and named scalar metadata, never encoder features, probe scores or decoded windows:

1. Group index entries by file and trajectory in existing split order.
2. Apply a local seeded trajectory permutation.
3. When at least two samples and appropriate labels exist, choose two trajectory anchors that vary on both alpha/zeta. If one anchor has no partner differing on both, a cross-pair can supply both variations. If only one target varies, cover it and report the other as constant.
4. Traverse trajectories round-robin, selecting unique seeded windows from each. Include distinct trajectories before revisiting them, until the requested/available count is reached.
5. Sort selected original indices into canonical dataset order and map adapter reads through those indices. The underlying dataset index/windows are not modified.

This label-aware diversity safeguard is intentionally **functional smoke selection only**. It is unsuitable as an unbiased scientific evaluation subset and is never applied to formal evaluation or encoder training. For one selected sample or globally constant targets, full diversity may be impossible; statistics/warnings make that explicit. A distributed subset is not guaranteed to represent every physical combination or independent simulation.

## Metadata and compatibility

New smoke cache dataset metadata contains `smoke_sampling`: version, strategy, applicable seed, requested/actual counts, sorted unique original indices, selection policy and target diversity. Existing sample/trajectory IDs, bounds, label order and shard inventory remain alongside it. Diversity records unique parameter pairs/values/counts, training-window-weighted means/population standard deviations, trajectory count and warnings, using the float32 target values actually cached.

The complete metadata already participates in cache identity/hashing; no alternate cache implementation or encoder loader is introduced. Different strategy/seed/membership cannot silently reuse an incompatible cache. Existing directories are never overwritten or deleted. Fresh live extraction also records current extraction source; historical caches should be analyzed through their original indexes, not relabeled as newly extracted.

Cache-only omission of `--smoke-sampling` validates and respects the original strategy/seed. Its `--seed` still controls probe/diagnostic randomness; it does not resample cached inputs. Explicit distributed requests require matching sampling seed; an explicit leading/distributed mismatch fails. Manifests separately record original per-split sampling and analysis seed.

Historical smoke caches lack the new field. They are accepted as **legacy leading** only when their inventory (trajectory counts, time lengths, hashes), protocol and ordered sample metadata reconstruct exactly the leading original windows and full split count. An explicit warning describes this inference, and effective provenance is written only to new reports, not the historical cache/index. Missing/contradictory inventory or non-leading identities fail with a fresh-extraction requirement. Legacy caches never satisfy a distributed request. Formal cache validation is unchanged.

Trajectory checks retain exact ordered dataset/sample metadata, target hashes, dimensions, saved configuration and extraction-source compatibility. Mixing leading/distributed membership, different seeds/selections, or incompatible extraction sources fails. New and old extraction-source versions are intentionally not merged into a trajectory even when membership happens to match; use a consistent cache generation. Repeated checkpoints use identical sampling settings independently of weights.

## Cache inspection

On an authorized HPC CPU allocation, inspect a completed extraction with:

```bash
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- \
  python -m frozen_eval.inspect_cache \
  --cache-index "$CHECK_ROOT/extraction-29/cache_index.json" \
  --smoke-limit 32 --smoke-sampling distributed --seed 42 \
  --output-json "$CHECK_ROOT/cache-inspection.json"
```

The inspector opens verified train/valid caches only, never test or an encoder. It reports shape/dtype, finite values, original sampling provenance, target diversity, trajectory IDs/sample IDs, overall embedding std and mean per-feature std (`ddof=0`). Feature moments are streamed; it does not load an entire large memmap into RAM. The output file is exclusive and outside Git, avoiding runner log headers in the JSON stream. It can inspect verified historical leading caches when the request is omitted or explicitly leading.

Inspect diversity before submitting probes/PCA. Nonzero variation is a functional success criterion, not evidence that smoke regression scores estimate full baseline performance. The complete staged commands and completion gates are in [the runbook](hpc_smoke_tests.md).

## Local tests and limits

Trajectory-ordered synthetic fixtures reproduce the first-N constant-target issue. Tests cover deterministic/unique indices, anchors and round-robin coverage, label alignment, small datasets/limits, formal/test guards, old leading behavior, legacy proof without mutation, strategy/seed mismatch, cache-only reuse/inspection, different checkpoint weights with identical selections, mixed trajectories, and complete distributed extraction/probe/diagnostic/PCA integration. Job-control tests use mock scheduler executables only.

A separate local NumPy 2.0.2 numerical-backend issue was reproduced: some finite rank-one 16×8 or 32×8 products raise a divide-by-zero flag under strict matmul error handling. Production diagnostic mathematics was not changed for it. New distributed integration tests explicitly use statistics batches of 4; the existing full suite still runs. The supplied HPC NumPy 2.4.6 stack must rerun these new tests and real smoke stages. No dependency installation, real data access, encoder training or HPC job submission was performed by the agent.
