# Standardized frozen linear and kNN regression

## Scope

Commit 2.2 adds programmatic probes on the [shared extraction/cache format](evaluation_protocol.md). The [CLI, structured results, cross-cache provenance checks and evaluation SLURM launcher](evaluation_harness.md) are available in Commit 2.3. Formal project runs remain blocked on the unresolved evaluation window/count and aggregation protocol; this code does not select those choices or authorize test access.

The original linear probe is not reused because it flattens the latent map into a head with an incompatible input width and uses fixed normalization constants. The new probe retains a single `torch.nn.Linear`, normalized-target MSE and AdamW. It has no encoder reference and cannot update a backbone. Instructor source remains unchanged.

## Input contract and preprocessing

`FeatureSplit` holds a 2D real NumPy array or memmap, aligned N×2 physical targets ordered **alpha, zeta**, canonical `train`/`valid`/`test` split and unique ordered string sample IDs. It checks finite values in chunks. `FeatureSplit.from_cache` consumes arrays returned by `cache.open_cache`; do not bypass cache identity/checksum validation. It refuses raw latent maps and implicit pooling. Nonformal caches need explicit `allow_smoke=True` and remain functional tests, not scientific results.

The low-level array interfaces cannot authenticate externally supplied arrays, split labels or sample IDs. Callers must use verified cache identities, matching checkpoint/config/protocol, and split-integrity checks. The unified harness enforces these checks for consumed caches; direct low-level callers remain responsible for them. Distinct split-tagged window IDs alone do not establish trajectory independence; retain the extraction layer's overlap evidence and limitations.

`TargetNormalizer.fit` accepts **train only**. It streams float64 Welford statistics, using population standard deviation (`ddof=0`). The exact training means/scales are reused for validation/test; labels are never normalized independently per split. Transform/inverse methods preserve order. Metadata records fitted count, means, empirical standard deviations, scales and policy. No feature normalization, PCA, or nonlinear preprocessing is applied to either method.

A training standard deviation <= configurable epsilon (default `1e-12`) triggers a recorded warning and scale 1 fallback. This avoids division by zero and retains deviations from the training mean in other splits. Such a target lacks a defined training z-score; report the fallback explicitly rather than presenting its metric as an ordinary standardized score.

## Primary metrics

For each target j, with training mean mu_j and scale s_j:

```text
standardized target = (target - mu_j) / s_j
MSE_j = mean over query samples of (standardized prediction - standardized target)^2
aggregate MSE = (MSE_alpha + MSE_zeta) / 2
```

`mse_metrics` reports both per-target standardized MSEs and their arithmetic mean as primary metrics. Original-scale MSE (`MSE_j * s_j^2`) is supplementary, with separate parameter units; do not aggregate those physical scales as the leaderboard score. The training-mean reference predicts zero in standardized coordinates and is only a sanity check, not a required anti-collapse baseline.

## Single-layer linear probe

`fit_linear(train, valid, config, device='cpu')` fits only training embeddings/labels with MSE, using exactly one linear transformation with an optional bias and no hidden layer, pooling, dropout or feature transformation. Bias defaults to true as in the upstream `RegressionHead`; it can be disabled if the final protocol requires it.

`LinearConfig.from_config(resolved_config, seed=42)` reads the existing `ft` epoch count, batch size, learning rate, weight decay and optional cosine/warmup schedule. It rejects MLP, attentive pooling and classification configurations. Fall 2026 defaults resolve to 100 epochs, batch size 32, learning rate `1e-3`, weight decay `.01`, cosine scheduling, two warmup epochs and minimum LR 0. The method can also receive an explicit `LinearConfig` for controlled validation comparisons or smoke tests. Short smoke runs must lower `warmup_epochs` below `epochs` explicitly.

All optimizer updates use training rows only. The new head schedule is indexed by optimizer updates, includes warmup, and reaches the minimum LR at the last post-warmup update when there is more than one. It does not inherit the original trainer's accumulation or warmup bugs. No gradient accumulation is applied. Mean loss spans examples and both targets; AdamW decay is an optimizer parameter, not a second learned head.

The best epoch is selected by validation mean standardized MSE and restored; exact ties retain the first epoch. `select_linear` optionally selects among explicit configurations using validation only, with first-candidate tie handling. It never accepts test as its selection split. Selected model parameters are frozen after fitting. Metadata records the configuration, seed, selected zero-based epoch, normalization and validation history.

Initialization and row shuffling use controlled CPU RNG state without changing the caller's CPU generator state. Validation batching is sequential. Fixed seeds produce deterministic synthetic CPU tests; GPU/device numerical behavior still requires HPC checks. No mixed precision is enabled.

## kNN regression

`KNNProbe(train, KNNConfig(...))` uses only training rows and train-normalized targets as references. The brief does not prescribe a distance/weighting scheme; this increment proposes **Euclidean distance with uniform averaging by default**, with optional inverse-distance weighting as an explicit validation candidate. These are documented method choices, not claimed instructor requirements. Cosine distance is not implemented.

- `neighbors` must be positive and no larger than the training reference count. If self-exclusion leaves fewer eligible neighbors, prediction fails rather than shrinking k silently.
- Matching sample IDs are excluded from neighbors. Duplicate/identical feature vectors with different IDs remain valid training examples.
- Equal distances are broken deterministically by original training row order, independent of block sizes.
- In inverse-distance mode, selected zero-distance neighbors receive equal weight and all selected nonzero-distance neighbors receive zero weight when any exact match exists. Uniform mode averages all selected neighbors.
- `select_knn` chooses only among supplied candidates on validation mean standardized MSE; ties retain the first candidate. Test queries require explicit `allow_test=True` and cannot be passed to selection.

Distance calculation streams query/reference blocks and retains only k neighbors per query block. It uses direct float64 squared differences to avoid cancellation for identical or large embeddings. Temporary feature memory is O((query_block + reference_block) × D); distance storage is O(query_block × (reference_block + k)); outputs are N_query×2. It never constructs the full query×reference distance matrix or a query×reference×D tensor. Exact search remains O(N_query × N_train × D), and wide flattened features can be CPU/I/O intensive. Measure actual HPC throughput before choosing block sizes or requesting full evaluation time; no cost estimate is asserted from synthetic tests.

## Programmatic use

After verifying caches and constructing a compatible train/valid pair:

```python
from frozen_eval.preprocessing import FeatureSplit, mse_metrics
from frozen_eval.probes import LinearConfig, fit_linear, KNNConfig, select_knn

# features, targets, manifest originate from open_cache with expected identity.
train = FeatureSplit.from_cache(train_features, train_targets, train_manifest)
valid = FeatureSplit.from_cache(valid_features, valid_targets, valid_manifest)
linear = fit_linear(train, valid, LinearConfig.from_config(saved_config, seed=42))
linear_metrics = mse_metrics(linear.predict(valid), valid, linear.normalizer)
knn, selection = select_knn(train, valid, [KNNConfig(neighbors=k) for k in (1, 5, 10)])
knn_metrics = mse_metrics(knn.predict(valid), valid, knn.normalizer)
```

Choose only valid neighbor counts for smoke/reference-set size. The candidate list is illustrative, not an experimentally selected grid. Do not read test targets for configuration selection. Test prediction opt-in is a technical gate, not owner authorization or a substitute for freezing the final protocol first.

## Local verification

`python3 -m unittest discover -s tests -v` runs synthetic correctness tests only. Probe coverage includes known train-only means/stds and inverse scaling, constant targets, exact metric definitions, a known linear relationship, one-layer architecture, deterministic seed behavior, best-epoch selection, hand-checkable neighbors, duplicate vectors, tie behavior, block-size independence, self-exclusion, constant embeddings, input validation, test/selection guards and explicit shared-cache conversion.

No Active Matter data, real checkpoint or test-set result is involved. Existing extraction tests cover frozen encoder/weight-mutation behavior; probes themselves only receive cached arrays. No dependency installation, HPC connection or project GPU evaluation occurred locally.
