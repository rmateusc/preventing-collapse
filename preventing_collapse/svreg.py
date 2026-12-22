"""SVReg: a one-sided floor on the standard deviation of the latent along random directions.

Ren et al. 2026, "The Content-Geometry Tradeoff in World Models" (arXiv 2611.35007), Eq. 1:

    R_SVReg(z) = E_u[ max(0, 1 - std_t(z_t . u))^2 ],   u ~ Unif(S^{r-1})

`std_t` is taken over the estimation sample, here the rows of one micro-batch. The term is added
to the JEPA prediction loss with weight lambda (`coeff`) and no stop-gradient:

    loss = sim_coeff * mse(pred, target) + coeff * R

Not stated in the paper, chosen by us (see docs/svreg.md): the number of directions, the epsilon
inside the square root, what a "row" is (`level`), and which branch is regularized (`apply_to`).

Additions after the first screens (docs/final_experiments.md): every random-direction and axis run
met its floor with 1 to 9 effective dimensions, because the mean over random directions of the
projected variance is trace/d: a few large directions pass every random check. `directions="eig"`
puts the floor on the principal directions of the sample itself (the worst case, not the average
case); `pooled_stats="meanstd"` regularizes the clip vector the probes read; `vicreg_std_coeff` /
`vicreg_cov_coeff` add upstream's token-level VICReg terms, which gives the two-scale layout
(VICReg on positions + a clip-level term) with SVReg in the place of SIGReg.

Statistics are computed from the tensors this process sees: under DDP they are local to the rank
(no all-reduce), and gradient accumulation does not pool them across micro-batches.

Slow SVReg (same paper, Sec. 3, Eq. 2), opt-in with `slow_dims > 0`: the last `slow_dims` channels
are "slow channels" b, and a variance-normalised slowness term is added,

    R_slow(b) = E ||b_{t+1} - b_t||^2 / (2 tr Var(b)),        loss += slow_coeff * R_slow

Here b_t is the clip vector (mean over T, H, W) of the CONTEXT window and b_{t+1} that of the TARGET
window, the next 4 frames of the same simulation; Var is over the 2B clip vectors of the micro-batch.
R_slow is about 1 for channels unrelated across the two windows and 0 for channels that do not change;
rescaling b does not change it, so it cannot be lowered by shrinking the channels. The SVReg floor
still covers the whole latent, slow channels included. The paper's gated residual predictor (Eq. 3)
is not implemented.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

LEVELS = ("tokens", "pooled", "both")
DIRECTIONS = ("random", "axes", "eig")
POOLED_STATS = ("mean", "meanstd")
APPLY_TO = ("both", "target", "pred")
# Seed of the directions used whenever grad is disabled (validation). Deliberately independent of
# `seed`, so validation values are comparable across epochs and across runs.
EVAL_SEED = 2611_35007


class SVRegLoss(nn.Module):
    """`loss_fn(pred, target)` for (B, C, T, H, W) embeddings; returns a dict of 0-d tensors.

    level:      what the std is taken over.
                "tokens": every position is a row, (B*T*H*W, C); the view upstream's VICReg uses.
                "pooled": one row per sample, its mean over (T, H, W), (B, C).
                "both":   token_weight * R_tokens + pooled_weight * R_pooled (weights not renormalized).
    directions: "random": `num_directions` unit vectors, uniform on the sphere, redrawn every
                training call and shared by the pred and target branches (and by both levels).
                "axes": the C coordinate axes (element-wise floor, a squared form of VICReg's
                variance term); ignores `num_directions`.
                "eig": the principal directions of the (detached) centred rows, all min(N - 1, C)
                of them, recomputed on every call and for every branch. The floor then holds for
                every singular value of the sample, so it cannot be met with fewer than
                min(N - 1, C) dimensions. Gradients flow through the projections, not through
                the directions. Ignores `num_directions`.
    pooled_stats: what a pooled row is. "mean": the per-channel mean over (T, H, W), C numbers.
                "meanstd": mean and standard deviation of each channel over (T, H, W), 2C numbers
                (the clip vector of TwoScaleLoss, and the "meanstd" pooling of the probe).
    vicreg_std_coeff, vicreg_cov_coeff: weights of upstream's VICReg variance and covariance terms
                on the token rows (physics_jepa.model.vicreg_loss_3d), added to the loss. 0 = off.
    apply_to:   "both" (mean of the two branches), "target" or "pred".
    eps:        added to the variance inside the square root, as VICReg does, so the gradient is
                finite when a projection has exactly zero variance.

    Random directions come from a generator owned by this module (seeded with `seed`), never from
    the global torch RNG. When grad is disabled, each call draws from a fresh generator seeded with
    `EVAL_SEED`: validation uses the same directions every time and does not advance the training
    stream. The generator state is not part of `state_dict()`: a resumed run restarts from `seed`.

    Returned keys (all detached-safe 0-d float32 tensors, the same set on every call):
        loss                total, the only entry the trainer backpropagates
        repr_loss           unweighted mse(pred, target)
        svreg_loss          unweighted R (what `coeff` multiplies)
        svreg_loss_<level>  R of one level, mean over the selected branches (active levels only)
        svreg_std_<level>   diagnostic, detached: mean over directions and branches of the projected
                            std WITHOUT eps (active levels only); compare with `target_std`
    and, with slow_dims > 0 (then the call is `loss_fn(pred, target, context=ctx)`):
        slow_loss           unweighted R_slow of the slow channels (what `slow_coeff` multiplies)
        slow_loss_free      diagnostic, detached: the same ratio for the other channels; slow channels
                            doing their job sit well below it

    slow_dims:  number of slow channels, the LAST ones of the latent (paper: 1/8 of it); 0 = plain SVReg.
    slow_coeff: weight of R_slow in the total loss (the paper's beta).
    two_sided:  False (the paper): a floor, max(0, target_std - std)^2. True: (target_std - std)^2, so a
                direction with MORE spread than target_std is penalized too. The floor alone is met by
                stretching one or two directions (the 6-epoch runs: clip erank 1.5-1.8 with the mean
                projected std at 2 in training); pinning every random direction's std to target_std is
                only possible with equal spread in all directions.
    """

    def __init__(self, sim_coeff=2.0, coeff=10.0, level="pooled", num_directions=256, directions="random",
                 target_std=1.0, eps=1e-4, apply_to="both", token_weight=1.0, pooled_weight=1.0, seed=0,
                 pooled_stats="mean", vicreg_std_coeff=0.0, vicreg_cov_coeff=0.0,
                 slow_dims=0, slow_coeff=1.0, two_sided=False):
        super().__init__()
        if not isinstance(two_sided, bool):
            raise ValueError(f"svreg.two_sided must be true or false, got {two_sided!r}")
        self.two_sided = two_sided
        if int(slow_dims) != slow_dims or slow_dims < 0:
            raise ValueError(f"svreg.slow_dims must be an integer >= 0, got {slow_dims!r}")
        if not math.isfinite(slow_coeff) or slow_coeff < 0:
            raise ValueError(f"svreg.slow_coeff must be finite and >= 0, got {slow_coeff!r}")
        self.slow_dims, self.slow_coeff = int(slow_dims), float(slow_coeff)
        for name, value, allowed in (("level", level, LEVELS), ("directions", directions, DIRECTIONS),
                                     ("apply_to", apply_to, APPLY_TO), ("pooled_stats", pooled_stats, POOLED_STATS)):
            if value not in allowed:
                raise ValueError(f"svreg.{name} must be one of {allowed}, got {value!r}")
        for name, value in (("sim_coeff", sim_coeff), ("coeff", coeff), ("token_weight", token_weight),
                            ("pooled_weight", pooled_weight), ("vicreg_std_coeff", vicreg_std_coeff),
                            ("vicreg_cov_coeff", vicreg_cov_coeff)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"svreg.{name} must be finite and >= 0, got {value!r}")
        for name, value in (("target_std", target_std), ("eps", eps)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"svreg.{name} must be finite and > 0, got {value!r}")
        if int(num_directions) != num_directions or num_directions < 1:
            raise ValueError(f"svreg.num_directions must be a positive integer, got {num_directions!r}")
        self.sim_coeff, self.coeff = float(sim_coeff), float(coeff)
        self.level, self.directions, self.apply_to = level, directions, apply_to
        self.pooled_stats = pooled_stats
        self.vicreg_std_coeff, self.vicreg_cov_coeff = float(vicreg_std_coeff), float(vicreg_cov_coeff)
        self.num_directions = int(num_directions)
        self.target_std, self.eps = float(target_std), float(eps)
        self.level_weights = {"tokens": {"tokens": 1.0}, "pooled": {"pooled": 1.0},
                              "both": {"tokens": float(token_weight), "pooled": float(pooled_weight)}}[level]
        self.seed = int(seed)
        self._generator = torch.Generator().manual_seed(self.seed)  # CPU: works for every device

    def extra_repr(self):
        return (f"sim_coeff={self.sim_coeff}, coeff={self.coeff}, level={self.level}, directions={self.directions}, "
                f"num_directions={self.num_directions}, target_std={self.target_std}, eps={self.eps}, "
                f"apply_to={self.apply_to}, level_weights={self.level_weights}, seed={self.seed}, "
                f"pooled_stats={self.pooled_stats}, vicreg_std_coeff={self.vicreg_std_coeff}, "
                f"vicreg_cov_coeff={self.vicreg_cov_coeff}, "
                f"slow_dims={self.slow_dims}, slow_coeff={self.slow_coeff}, two_sided={self.two_sided}")

    @property
    def uses_context(self):
        """True when the trainer must also pass the context embedding (`context=`)."""
        return self.slow_dims > 0

    @staticmethod
    def slowness(b0, b1):
        """E||b1 - b0||^2 / (2 tr Var(b)) for (N, k) clip vectors of consecutive windows; Var over all 2N rows."""
        num = (b1 - b0).square().sum(dim=1).mean()
        den = 2 * torch.cat([b0, b1]).var(dim=0).sum()
        return num / den.clamp_min(1e-12)

    def sample_directions(self, dim, device):
        """(dim, num_directions) unit columns, or None for "axes" / "eig". Sampled on CPU (33k numbers), then moved."""
        if self.directions != "random":
            return None
        generator = self._generator if torch.is_grad_enabled() else torch.Generator().manual_seed(EVAL_SEED)
        u = torch.randn(dim, self.num_directions, generator=generator)
        return (u / u.norm(dim=0, keepdim=True)).to(device)

    @staticmethod
    def rows(z, level):
        """(B, C, T, H, W) -> (N, C): every position ("tokens") or per-sample means ("pooled")."""
        if level == "tokens":
            return z.movedim(1, -1).reshape(-1, z.shape[1])
        return z.mean(dim=(2, 3, 4))

    def level_rows(self, z, level):
        """`rows`, with the pooled row extended by the per-channel std when pooled_stats="meanstd"."""
        if level == "pooled" and self.pooled_stats == "meanstd":
            flat = z.flatten(2)
            return torch.cat([flat.mean(-1), torch.sqrt(flat.var(-1, unbiased=False) + 1e-6)], dim=1)
        return self.rows(z, level)

    @staticmethod
    def principal_directions(x):
        """(C, r) orthonormal principal directions of centred rows x (N, C), r = min(N - 1, C), no grad."""
        with torch.no_grad():
            n, c = x.shape
            xd = x.detach().double()
            if n > c:
                vectors = torch.linalg.eigh(xd.T @ xd).eigenvectors          # ascending, all C
            else:
                vectors = torch.linalg.svd(xd, full_matrices=False).Vh.T    # descending, N of them
                vectors = vectors[:, :n - 1]                                 # centring removes one
            return vectors.to(x.dtype)

    def penalty(self, rows, u):
        """R for one (N, C) sample, and the detached mean projected std (no eps)."""
        n = rows.shape[0]
        if n < 2:
            raise ValueError(f"SVReg needs at least 2 rows to estimate a standard deviation, got {n} "
                             f"(for level 'pooled' the rows are the samples of the batch)")
        x = rows - rows.mean(dim=0)
        if self.directions == "eig":
            u = self.principal_directions(x)
        proj = x if u is None else x @ u
        var = proj.square().sum(dim=0) / (n - 1)
        gap = self.target_std - torch.sqrt(var + self.eps)
        r = (gap if self.two_sided else F.relu(gap)).square().mean()
        return r, var.detach().sqrt().mean()

    def forward(self, pred, target, context=None):
        if pred.shape != target.shape or pred.ndim != 5:
            raise ValueError(f"expected pred and target of the same (B, C, T, H, W) shape, got "
                             f"{tuple(pred.shape)} and {tuple(target.shape)}")
        if self.slow_dims:
            if context is None or context.shape[:2] != target.shape[:2] or context.ndim != 5:
                raise ValueError(f"slow_dims > 0 needs the context embedding (B, C, T, H, W) with the target's "
                                 f"B and C, got {None if context is None else tuple(context.shape)}")
            if not 0 < self.slow_dims < target.shape[1]:
                raise ValueError(f"slow_dims must be below the {target.shape[1]} latent channels, got {self.slow_dims}")
        # fp32 outside autocast: a variance of half-precision products is not trustworthy
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            repr_loss = F.mse_loss(pred, target)
            branches = {"both": (pred, target), "pred": (pred,), "target": (target,)}[self.apply_to]
            out = {"repr_loss": repr_loss}
            reg = repr_loss.new_zeros(())
            drawn = {}  # row width -> directions: levels of equal width share one draw, as before
            for level, weight in self.level_weights.items():
                rows = [self.level_rows(z, level) for z in branches]
                dim = rows[0].shape[1]
                if dim not in drawn:
                    drawn[dim] = self.sample_directions(dim, pred.device)
                u = drawn[dim]
                terms = [self.penalty(r_, u) for r_ in rows]
                r = torch.stack([t[0] for t in terms]).mean()
                out[f"svreg_loss_{level}"] = r
                out[f"svreg_std_{level}"] = torch.stack([t[1] for t in terms]).mean()
                reg = reg + weight * r
            out["svreg_loss"] = reg
            out["loss"] = self.sim_coeff * repr_loss + self.coeff * reg
            if self.vicreg_std_coeff > 0 or self.vicreg_cov_coeff > 0:
                from physics_jepa.model import vicreg_loss_3d
                v = vicreg_loss_3d(pred, target, sim_coeff=0.0, std_coeff=self.vicreg_std_coeff,
                                   cov_coeff=self.vicreg_cov_coeff, n_chunks=5)
                out["std_loss"], out["cov_loss"] = v["std_loss"], v["cov_loss"]
                out["loss"] = out["loss"] + v["loss"]
            if self.slow_dims:
                b0, b1 = self.rows(context.float(), "pooled"), self.rows(target, "pooled")
                k = self.slow_dims
                slow = self.slowness(b0[:, -k:], b1[:, -k:])
                out["slow_loss"] = slow
                out["slow_loss_free"] = self.slowness(b0[:, :-k].detach(), b1[:, :-k].detach())
                out["loss"] = out["loss"] + self.slow_coeff * slow
        return out
