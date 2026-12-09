"""Optimisation-free probes of frozen features, with trajectory-level uncertainty.

Pure functions on arrays (no dataset, no encoder), used by `preventing_collapse.probe`:

  pooling            what is kept of the (C, H, W) feature map: `mean`, `meanstd`, `grid2`, `grid7`, `flatten`
  standardisation    per-feature mean / std taken from the FIT set only, applied to every other set
  ridge              closed form, penalty chosen on a validation set, per target
  kNN regression     Euclidean on the standardised features, k chosen on a validation set, per target
  sgd head           upstream's head optimisation (AdamW, cosine, accumulation) re-implemented on tensors,
                     so it can also be run on standardised features
  bootstrap          95 % intervals from resampling TRAJECTORIES (the 74 windows of one simulation overlap
                     and share their label, so windows are not independent samples)
  held-out split     regrouping of all trajectories so that some (alpha, zeta) combinations are never seen
                     by the fit

Labels are the standardised targets the upstream finetuner uses; R2 = 1 - SSE / SST around the evaluated
set's own label mean, per target, and `mean` is the average of the per-target R2.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import repr_metrics

POOLINGS = ("mean", "meanstd", "grid2", "grid7", "flatten")
RIDGE_LAMBDAS = tuple(10.0 ** e for e in range(-8, 3))       # relative to the mean squared feature (features are standardised)
KNN_KS = (1, 3, 5, 10, 20, 50, 100)
DEFAULT_DEVICE = None    # None = the GPU when there is one; the tests set "cpu"


def _device(device=None):
    return device or DEFAULT_DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- features

def pool_features(maps, mode):
    """(N, C, H, W) feature maps -> (N, D) float32 features.

    mean     average over positions (D = C)                      what `ft.pooling=mean` feeds the upstream head
    meanstd  mean and standard deviation over positions (2C)
    grid2    averages over a 2 x 2 grid of regions (4C)
    grid7    averages over a 7 x 7 grid of regions (49C)
    flatten  everything (C * H * W)
    """
    x = torch.as_tensor(maps).float()
    if x.dim() == 2:
        if mode != "mean":
            raise ValueError(f"pooling {mode!r} needs feature maps, got already pooled features {tuple(x.shape)}")
        return x
    if mode == "mean":
        return x.flatten(2).mean(-1)
    if mode == "meanstd":
        flat = x.flatten(2)
        return torch.cat([flat.mean(-1), flat.std(-1)], dim=1)
    if mode in ("grid2", "grid7"):
        return F.adaptive_avg_pool2d(x, int(mode[4:])).flatten(1)
    if mode == "flatten":
        return x.flatten(1)
    raise ValueError(f"unknown pooling {mode!r}; known: {POOLINGS}")


class Standardizer:
    """Per-feature mean and standard deviation of the fit set; `__call__` applies them to any set."""

    def __init__(self, fit_features):
        x = torch.as_tensor(fit_features).double()
        self.mean = x.mean(0)
        std = x.std(0)
        # a feature that is constant on the fit set carries no fitted information: leave it centred, unscaled
        self.std = torch.where(std > 1e-12 * max(std.max().item(), 1e-300), std, torch.ones_like(std))

    def __call__(self, features):
        return (torch.as_tensor(features).double() - self.mean) / self.std


def feature_stats(features):
    """Collapse diagnostics of probe features (N, D): the tracker's statistics plus two scale / offset indicators."""
    x = torch.as_tensor(features).double()
    out = repr_metrics.stats(x)
    std = x.std(0)
    out["abs_mean_over_std_median"] = (x.mean(0).abs() / std.clamp_min(1e-300)).median().item()
    out["dim"] = x.shape[1]
    out["std_max"] = std.max().item()
    return out


# ---------------------------------------------------------------- closed-form ridge

class RidgePath:
    """Ridge regression for a whole list of penalties from one factorisation.

    Minimises mean squared error + lam * |W|^2 on centred features / targets (the intercept is not penalised).
    Uses the D x D Gram matrix when D <= N and the N x N kernel matrix otherwise (25088 flattened features
    on 12950 windows), so the cost is min(N, D)^3 either way.
    """

    def __init__(self, x_fit, y_fit, device=None):
        device = _device(device)
        x = torch.as_tensor(x_fit).to(device, torch.float64)
        y = torch.as_tensor(y_fit).to(device, torch.float64)
        self.device, self.n = device, x.shape[0]
        self.x_mean, self.y_mean = x.mean(0), y.mean(0)
        x, y = x - self.x_mean, y - self.y_mean
        self.dual = x.shape[1] > x.shape[0]
        if self.dual:
            evals, evecs = torch.linalg.eigh(x @ x.T / self.n)       # (N, N)
            self._x = x
            self._proj = evecs.T @ y                                  # (N, K)
        else:
            evals, evecs = torch.linalg.eigh(x.T @ x / self.n)       # (D, D)
            self._proj = evecs.T @ (x.T @ y / self.n)                 # (D, K)
        self._evals, self._evecs = evals.clamp_min(0), evecs

    def weights(self, lam):
        """(D, K) weight matrix for penalty `lam`."""
        if self.dual:
            alpha = self._evecs @ (self._proj / (self._evals + lam)[:, None]) / self.n
            return self._x.T @ alpha
        return self._evecs @ (self._proj / (self._evals + lam)[:, None])

    def predict(self, x, lam):
        x = torch.as_tensor(x).to(self.device, torch.float64) - self.x_mean
        return (x @ self.weights(lam) + self.y_mean).cpu()


def r2_per_target(pred, y):
    pred, y = torch.as_tensor(pred).double(), torch.as_tensor(y).double()
    sse = ((pred - y) ** 2).sum(0)
    sst = ((y - y.mean(0)) ** 2).sum(0)
    return 1.0 - sse / sst


def select_per_target(candidates, y_valid):
    """candidates: {setting: (N_valid, K) predictions}. Returns, per target, the setting with the best valid R2."""
    scores = {s: r2_per_target(p, y_valid) for s, p in candidates.items()}
    chosen = []
    for k in range(torch.as_tensor(y_valid).shape[1]):
        chosen.append(max(scores, key=lambda s: (scores[s][k].item() if not math.isnan(scores[s][k].item()) else -math.inf)))
    return chosen, {str(s): v.tolist() for s, v in scores.items()}


def ridge_probe(x_fit, y_fit, x_valid, y_valid, x_test, lambdas=RIDGE_LAMBDAS, device=None):
    """Fit on `fit`, choose the penalty per target on `valid`, predict `test`. Features must already be standardised."""
    path = RidgePath(x_fit, y_fit, device)
    chosen, scores = select_per_target({lam: path.predict(x_valid, lam) for lam in lambdas}, y_valid)
    preds = {lam: path.predict(x_test, lam) for lam in set(chosen)}
    pred = torch.stack([preds[lam][:, k] for k, lam in enumerate(chosen)], dim=1)
    valid_pred = torch.stack([path.predict(x_valid, lam)[:, k] for k, lam in enumerate(chosen)], dim=1)
    return pred, {"selected_lambda": chosen, "valid_r2_by_lambda": scores, "valid_r2": r2_per_target(valid_pred, y_valid).tolist(),
                  "solver": "dual" if path.dual else "primal"}


# ---------------------------------------------------------------- kNN regression

def knn_predictions(x_fit, y_fit, x_query, ks=KNN_KS, device=None, chunk=1024):
    """{k: (N_query, K) mean label of the k nearest fit points (Euclidean)}. Features must already be standardised."""
    device = _device(device)
    xf = torch.as_tensor(x_fit).to(device, torch.float32)
    yf = torch.as_tensor(y_fit).to(device, torch.float32)
    xq = torch.as_tensor(x_query).to(device, torch.float32)
    ks = [k for k in ks if k <= len(xf)]
    kmax = max(ks)
    fit_sq = (xf ** 2).sum(1)
    out = {k: [] for k in ks}
    for i in range(0, len(xq), chunk):
        q = xq[i:i + chunk]
        d2 = (q ** 2).sum(1, keepdim=True) + fit_sq[None, :] - 2.0 * q @ xf.T
        idx = d2.topk(kmax, dim=1, largest=False).indices          # sorted, nearest first
        neighbours = yf[idx]                                        # (q, kmax, K)
        for k in ks:
            out[k].append(neighbours[:, :k].mean(1).cpu())
    return {k: torch.cat(v).double() for k, v in out.items()}


def knn_probe(x_fit, y_fit, x_valid, y_valid, x_test, ks=KNN_KS, device=None):
    chosen, scores = select_per_target(knn_predictions(x_fit, y_fit, x_valid, ks, device), y_valid)
    test = knn_predictions(x_fit, y_fit, x_test, sorted(set(chosen)), device)
    pred = torch.stack([test[k][:, j] for j, k in enumerate(chosen)], dim=1)
    return pred, {"selected_k": chosen, "valid_r2_by_k": scores, "valid_r2": [scores[str(k)][j] for j, k in enumerate(chosen)]}


# ---------------------------------------------------------------- trajectory bootstrap

def trajectory_sums(pred, y, traj):
    """Per-trajectory sufficient statistics of R2: counts, sum y, sum y^2, sum squared error (per target).

    Returns {"ids": [...], "n": (T,), "sy": (T, K), "syy": (T, K), "sse": (T, K)} as lists, small enough to store.
    """
    pred, y = torch.as_tensor(pred).double(), torch.as_tensor(y).double()
    traj = np.asarray(traj)
    ids = sorted(set(traj.tolist()))
    index = torch.as_tensor(np.searchsorted(np.asarray(ids), traj))
    onehot = torch.zeros(len(ids), len(traj), dtype=torch.float64)
    onehot[index, torch.arange(len(traj))] = 1.0
    return {"ids": ids, "n": onehot.sum(1).tolist(), "sy": (onehot @ y).tolist(), "syy": (onehot @ y ** 2).tolist(),
            "sse": (onehot @ (pred - y) ** 2).tolist()}


def _r2_from_sums(n, sy, syy, sse):
    """R2 per target from summed statistics; the last column added is the mean over targets."""
    sst = syy - sy ** 2 / n[..., None]
    r2 = 1.0 - sse / sst
    return torch.cat([r2, r2.mean(-1, keepdim=True)], dim=-1)


def _resample_counts(n_traj, n_boot, seed):
    """(n_boot, n_traj) multiplicities of a bootstrap over trajectories (the same draws for the same seed and size)."""
    g = torch.Generator().manual_seed(seed)
    draws = torch.randint(0, n_traj, (n_boot, n_traj), generator=g)
    return torch.zeros(n_boot, n_traj, dtype=torch.float64).scatter_add_(1, draws, torch.ones(n_boot, n_traj, dtype=torch.float64))


def _boot_r2(sums, counts):
    n, sy, syy, sse = (torch.tensor(sums[k], dtype=torch.float64) for k in ("n", "sy", "syy", "sse"))
    return _r2_from_sums(counts @ n, counts @ sy, counts @ syy, counts @ sse)   # (n_boot, K + 1)


def bootstrap_r2(sums, n_boot=2000, seed=0, level=0.95):
    """Point estimate and percentile interval of R2 (per target and their mean) under resampling of trajectories."""
    n, sy, syy, sse = (torch.tensor(sums[k], dtype=torch.float64) for k in ("n", "sy", "syy", "sse"))
    point = _r2_from_sums(n.sum(), sy.sum(0), syy.sum(0), sse.sum(0))
    boot = _boot_r2(sums, _resample_counts(len(n), n_boot, seed))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = torch.nanquantile(boot, torch.tensor([lo, hi], dtype=torch.float64), dim=0)
    return {"r2": point.tolist(), "ci_low": q[0].tolist(), "ci_high": q[1].tolist(), "n_trajectories": len(n),
            "n_boot": n_boot, "level": level}


def paired_bootstrap_difference(sums_a, sums_b, n_boot=2000, seed=0, level=0.95):
    """R2(a) - R2(b) on the SAME trajectories, resampled together: the interval for a difference between two encoders."""
    if sums_a["ids"] != sums_b["ids"]:
        raise ValueError("paired bootstrap needs the same trajectories in the same order")
    counts = _resample_counts(len(sums_a["ids"]), n_boot, seed)
    diff = _boot_r2(sums_a, counts) - _boot_r2(sums_b, counts)
    na, sya, syya, ssea = (torch.tensor(sums_a[k], dtype=torch.float64) for k in ("n", "sy", "syy", "sse"))
    nb, syb, syyb, sseb = (torch.tensor(sums_b[k], dtype=torch.float64) for k in ("n", "sy", "syy", "sse"))
    point = _r2_from_sums(na.sum(), sya.sum(0), syya.sum(0), ssea.sum(0)) - _r2_from_sums(nb.sum(), syb.sum(0), syyb.sum(0), sseb.sum(0))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    q = torch.nanquantile(diff, torch.tensor([lo, hi], dtype=torch.float64), dim=0)
    return {"difference": point.tolist(), "ci_low": q[0].tolist(), "ci_high": q[1].tolist(),
            "fraction_a_better": (diff > 0).double().mean(0).tolist(), "n_boot": n_boot, "level": level}


def summarize(pred, y, traj, target_names, n_boot=2000, seed=0):
    """R2 with trajectory-bootstrap interval per target and for their mean, MSE in standardised units (overall,
    and per target as `<name>["mse_norm"]`; "mean" is the mean over the targets = the overall value), and the sums."""
    sums = trajectory_sums(pred, y, traj)
    boot = bootstrap_r2(sums, n_boot, seed)
    names = list(target_names) + ["mean"]
    out = {name: {"r2": boot["r2"][i], "ci95": [boot["ci_low"][i], boot["ci_high"][i]]} for i, name in enumerate(names)}
    err2 = ((torch.as_tensor(pred).double() - torch.as_tensor(y).double()) ** 2).reshape(len(traj), -1)
    out["mse_norm"] = err2.mean().item()
    per_target = err2.mean(0).tolist()
    for i, name in enumerate(names):
        out[name]["mse_norm"] = per_target[i] if i < len(per_target) else out["mse_norm"]
    out["n_windows"], out["n_trajectories"] = int(len(traj)), boot["n_trajectories"]
    out["trajectory_sums"] = sums
    return out


# ---------------------------------------------------------------- held-out parameter combinations

def heldout_combination_split(traj_combos, seed=0, heldout_fraction=0.2, valid_fraction=0.15):
    """Regroup trajectories so that some parameter combinations are never seen by the fit.

    traj_combos: {trajectory id: (alpha, zeta)} for ALL trajectories (train + valid + test files).
    A seeded choice of round(heldout_fraction * #combinations) combinations goes entirely to `test`; of the
    remaining trajectories a seeded `valid_fraction` (whole trajectories) is used for model selection and the
    rest for fitting. Returns {"fit": [...], "valid": [...], "test": [...], "heldout_combinations": [...]}.
    """
    rng = np.random.default_rng(seed)
    combos = sorted({tuple(float(v) for v in c) for c in traj_combos.values()})
    n_held = max(1, round(heldout_fraction * len(combos)))
    held = {combos[i] for i in rng.choice(len(combos), size=n_held, replace=False)}
    ids = sorted(traj_combos)
    test = [t for t in ids if tuple(float(v) for v in traj_combos[t]) in held]
    rest = [t for t in ids if tuple(float(v) for v in traj_combos[t]) not in held]
    order = rng.permutation(len(rest))
    n_valid = max(1, round(valid_fraction * len(rest)))
    valid = sorted(rest[i] for i in order[:n_valid])
    fit = sorted(rest[i] for i in order[n_valid:])
    return {"fit": fit, "valid": valid, "test": test, "heldout_combinations": sorted(held), "seed": seed,
            "heldout_fraction": heldout_fraction, "valid_fraction": valid_fraction}


# ---------------------------------------------------------------- upstream's head optimisation on tensors

def sgd_linear_head(x_fit, y_fit, lr, weight_decay, num_epochs, batch_size, accum_steps, min_lr=0.0, seed=0, device=None):
    """Upstream's linear-head optimisation (`Trainer.training_loop` as the finetuner uses it), on in-memory tensors.

    One `nn.Linear`, MSE on the standardised targets, AdamW, a step after batches 0, accum, 2*accum, ... of every
    epoch on gradients accumulated since the previous step (not cleared at the epoch boundary), cosine schedule
    from `lr` to `min_lr` over the updates without warm-up, reshuffled batches with a smaller last batch.
    It differs from the real loop only in the random numbers (initialisation and order). Returns the module.
    """
    from physics_jepa.utils.model_utils import CosineLRScheduler

    device = _device(device)
    x = torch.as_tensor(x_fit).to(device, torch.float32)
    y = torch.as_tensor(y_fit).to(device, torch.float32)
    g = torch.Generator().manual_seed(seed)
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], y.shape[1]).to(device)
    torch.set_rng_state(state)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    batches_per_epoch = math.ceil(len(x) / batch_size)
    total_updates = (num_epochs * batches_per_epoch + accum_steps - 1) // accum_steps
    scheduler = CosineLRScheduler(optimizer, step=0, base_value=lr, final_value=min_lr, steps=total_updates,
                                  warmup_steps=0, start_warmup_value=min_lr)
    for _ in range(num_epochs):
        order = torch.randperm(len(x), generator=g).to(device)
        for i in range(batches_per_epoch):
            idx = order[i * batch_size:(i + 1) * batch_size]
            loss = F.mse_loss(head(x[idx]), y[idx]) / accum_steps
            loss.backward()
            if i % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
    return head.eval()
