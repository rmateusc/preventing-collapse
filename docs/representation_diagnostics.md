# Core representation diagnostics

## Scope and interpretation

`frozen_eval/diagnostics.py` computes representation statistics without training or accessing physical labels. It complements frozen linear/kNN performance and does not return an automatic “healthy/collapsed” verdict. This increment supplies mathematical routines and cache adapters; headless plotting and diagnostic CLI/checkpoint trajectories are implemented in the [combined 3.2/3.3 increment](diagnostic_harness.md), as requested by the owner.

No project embeddings or checkpoint statistics have been measured locally. All tests use artificial arrays. High effective rank does not guarantee useful physical information; low rank can reflect a useful low-dimensional physical subspace. Sample-limited empirical rank and residual covariance loss are not proof of learned dimensional collapse.

## Representation axes

| Level | Observations | Features | Transformation |
|---|---|---|---|
| `sample` | One row per input context | Flattened latent coordinates used by the probe cache | Requires explicit N×D flattened embeddings; no pooling |
| `channel` | Input context × every temporal/spatial position | Encoder channels C | Reconstruct N×C×... raw layout and move positions into observation axis; no pooling |

For the four-frame model's source-derived raw shape N×128×14×14, sample features have D=25,088 and N observations; channel features have D=128 and N×196 observations. These are different quantities and must not share an unlabeled spectrum or rank comparison.

`RepresentationView` lazily reads bounded blocks from arrays/memmaps. Channel reconstruction from a flattened cache requires its recorded `raw_latent_shape` and a reshape sharing memory; copying the complete cache implicitly is refused. Both N×C×H×W and N×C×T×H×W layouts are supported. Metadata records original shape, raw shape, sample/observation counts, feature dimension, axes, row order and absence of pooling. `view_from_cache` retains available checkpoint/config hashes, split, aggregation and formal/smoke flag. It assumes the caller has already used `open_cache` for identity/checksum validation.

Channel reshaping matches `vicreg_loss_3d` at `physics_jepa/model.py:38–40`: `(b,c,t,h,w) → (b*t*h*w,c)`. These diagnostics use encoder outputs, not the predictor/target pair or shuffled loss chunks. They do not reproduce the training loss. Positions within a trajectory are correlated; the number of channel observations is not an independent-sample count. Downstream aggregation remains governed by the unresolved formal evaluation protocol, not by a diagnostic view.

## Basic statistics

For an observation matrix X with n≥2 rows and d≥1 features:

```text
mu_j = mean_i X_ij
sample variance_j = sum_i (X_ij - mu_j)^2 / (n - 1)
std_j = sqrt(sample variance_j)
sample covariance S = centered(X).T @ centered(X) / (n - 1)
covariance trace = sum_j sample variance_j
```

Per-dimension means, variances and standard deviations use all observations, with streaming float64 batch/Welford accumulation. Variance has `ddof=1`, consistent with covariance/eigenvalues; the instructor VICReg standard-deviation floor instead uses population variance (`ddof=0`). Do not equate these numbers or compare them to the loss threshold without accounting for that distinction.

Near-constant features satisfy `std <= near_constant_std`, default `1e-6` in latent units. Both count and fraction are reported. This is a configurable descriptive threshold, not an assignment-prescribed collapse criterion. Embedding L2 norm summaries (count, mean, population std, min/max) also cover all observations; they are uncentered norms.

Mean absolute off-diagonal covariance averages `abs(S_jk)` over ordered j≠k. When a bounded full covariance is already available, all pairs are used exactly. Otherwise `covariance_pairs` uniformly sampled ordered feature pairs with replacement are evaluated over **all observations**. Their average estimates the full mean; it is not an exact high-dimensional covariance summary. The method, pair count, total pair count and derived seed are recorded.

Correlation divides each covariance by both feature standard deviations. Features at/below the near-constant threshold are excluded; the mean is conditional on defined pairs, whose count is reported. Small roundoff beyond absolute correlation 1 is clipped. No defined pairs yields null, not zero correlation. For a single feature, off-diagonal covariance is 0 by convention and correlation is null.

## Spectral definitions

Let the sample covariance eigenvalues be lambda_i≥0, sorted descending, with trace T=sum_i lambda_i. When T>0:

```text
p_i = lambda_i / T
spectral entropy H = -sum_{p_i>0} p_i * ln(p_i)
effective rank = exp(H)
participation ratio = T^2 / sum_i lambda_i^2 = 1 / sum_i p_i^2
largest-eigenvalue share = p_1
cumulative explained variance_k = sum_{i<=k} p_i
```

The result includes all d eigenvalues/weights (padding structurally omitted dimensions with zeros), cumulative explained variance and the minimum number of components explaining 90%, 95% and 99% of variance. Natural logarithms are used. For zero trace, weights/cumulative variance, entropy, effective rank, participation ratio, leading share and component counts are all 0 by explicit convention.

Numerical rank counts eigenvalues above:

```text
tolerance = rank_atol + rank_rtol * largest_eigenvalue
default rank_atol = 0
default rank_rtol = max(n_spectral, d) * float64_machine_epsilon
```

This is a covariance-eigenvalue tolerance, not a singular-value tolerance. All positive eigenvalues contribute to entropy/participation even if below the numerical-rank threshold. Changing the threshold changes the numerical-rank interpretation and must be recorded.

The maximum possible centered empirical rank is `min(n_spectral - 1, d)`. Effective rank is reported relative to that attainable rank, **not d alone**. The full-data attainable rank is also retained when the spectrum uses a subset. A covariance can be mathematically singular solely because there are too few observations; numerical rank alone does not attribute that to training collapse.

The full covariance condition number is reported only when numerically full feature rank exists. Otherwise it is null with status “numerically singular”. A separate positive-subspace condition uses the largest/smallest eigenvalues above the rank tolerance; it is null if no such eigenvalue exists. A rank-one subspace can have condition 1 while the full covariance is singular; these measures must not be conflated.

## Exact versus bounded spectral computation

The implementation avoids a d×d covariance for wide flattened features:

1. If `d <= min(n, max_spectral_matrix_dim)`, it streams the full feature covariance and computes its exact full-data spectrum. Small channel dimension makes this practical even with many positions.
2. Otherwise it constructs a centered observation Gram matrix by accumulating feature blocks. Its nonzero eigenvalues equal those of the selected observations' feature covariance. Matrix size is bounded by `min(n, max_spectral_observations, max_spectral_matrix_dim)`.
3. If the Gram limit is below n, a fixed-seed uniform subset of observations is selected without replacement. It is centered on its own means. The result records indices, spectral/full observation counts, method, seed, subsampling status and both attainable ranks.

Default matrix and Gram observation limits are 1,024, with feature blocks of 256. `max_spectral_observations` applies to the Gram path; it does not subsample an already small feature covariance. Full basic statistics and covariance-pair summaries still use all observations, so **full basic covariance trace and subset spectral trace can differ**. Do not present a subset spectrum as the full-data spectrum or use its rank limit for the full dataset without qualification.

Memory is bounded by block-size×feature-dimension for full moments, the configured spectral matrix, feature blocks of selected rows, and pair-statistic workspaces. No whole wide covariance or full channel-observation matrix is materialized. Gram accumulation and exact eigendecomposition still require substantial CPU work for wide latents; bounded memory does not imply cheap computation. Measure HPC cost before raising limits or analyzing many checkpoints.

## Pairwise distributions

Cosine similarity and Euclidean distance use **uncentered** observation vectors and exclude self-pairs. If all unordered pairs fit within `pairwise_pairs` (default 2,048), all are computed. Otherwise a fixed-seed uniform set of distinct unordered pairs is sampled without replacement. Feature-block accumulation bounds memory. Summary distributions report count, mean, population std and min/max; method, total possible pairs and seed are recorded.

Cosine similarity is undefined for either norm <= `cosine_norm_epsilon` (default 0); these pairs are excluded from cosine summaries and counted separately. No valid cosine pair yields null summary values. Euclidean distances remain defined, including distance 0 for identical/zero vectors. Roundoff cosine values are clipped to [-1,1]. Pairwise summaries apply to their sampled pairs, not necessarily all data.

## Numerical policies

Nonempty real arrays and at least two observations are required. All blocks are checked for NaN/Inf. Operations use float64; overflow or failed eigensolvers raise a clear error rather than returning non-finite JSON. Anchored means ensure identical decimal-valued rows do not acquire variance solely from repeated-sum rounding.

Negative eigenvalues within `negative_eigenvalue_rtol * max(abs(eigenvalues))` (default relative tolerance `1e-10`) are clipped to zero and counted. Materially negative values fail. Tiny positive eigenvalues are retained; no absolute floor silently erases small-scale representations. Rank-deficient/constant cases produce explicit conventions and null condition/cosine values, not NaN/Inf.

Thresholds, caps and seed are serialized in every result. No diagnostic threshold, sampling limit or view is selected using test performance. Use identical configurations/observation identities across checkpoint comparisons.

## Programmatic interface

This example operates on a previously verified cache; it does not load an encoder, download data or execute a project experiment:

```python
from frozen_eval.cache import open_cache
from frozen_eval.diagnostics import DiagnosticsConfig, view_from_cache, diagnose

features, targets, manifest = open_cache(cache_path, expected_identity, repository_root=repo)
view = view_from_cache(features, manifest, level="sample")  # explicit flatten cache
result = diagnose(view, DiagnosticsConfig(seed=42))
# For channel analysis, reconstruct the stored raw shape:
channel_result = diagnose(view_from_cache(features, manifest, level="channel"))
```

Targets are not consumed by diagnostics. The programmatic result contains `representation`, `configuration`, `basic`, `off_diagonal`, `pairwise`, `spectral`, and interpretation warnings. The mathematical API itself does not write files. The combined [diagnostic harness](diagnostic_harness.md) adds structured exports, figures and checkpoint trajectories; no duplicate checkpoint/data handling is introduced.

## Local tests and scientific limits

`python3 -m unittest discover -s tests -v` includes synthetic checks for complete collapse, identical zero/nonzero/decimal vectors, rank one, low-dimensional subspaces, exactly isotropic covariance, anisotropy, redundant channels, high dimension with few observations, NumPy covariance/eigenspectrum agreement, Gram matrix dimensions, deterministic subsampling, original VICReg row order, temporal cache reconstruction, near-constant thresholds, hand-checkable pairwise distances, negative-eigenvalue handling, overflow/non-finite input, and read-only memmaps.

These tests validate implementation correctness, not any claim about the VICReg checkpoint. Full/subsampled spectra, channel/sample axes, loss magnitudes, and downstream prediction scores must remain clearly distinguished in subsequent plots and scientific analysis.
