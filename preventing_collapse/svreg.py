"""SVReg: a one-sided floor on the standard deviation of the latent along random directions.

Ren et al. 2026, "The Content-Geometry Tradeoff in World Models" (arXiv 2611.35007), Eq. 1:

    R_SVReg(z) = E_u[ max(0, 1 - std_t(z_t . u))^2 ],   u ~ Unif(S^{r-1})

`std_t` is taken over the estimation sample, here the rows of one micro-batch. The term is added
to the JEPA prediction loss with weight lambda (`coeff`) and no stop-gradient:

    loss = sim_coeff * mse(pred, target) + coeff * R

Not stated in the paper, chosen by us (see docs/svreg.md): the number of directions, the epsilon
inside the square root, what a "row" is (`level`), and which branch is regularized (`apply_to`).

Statistics are computed from the tensors this process sees: under DDP they are local to the rank
(no all-reduce), and gradient accumulation does not pool them across micro-batches.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

LEVELS = ("tokens", "pooled", "both")
DIRECTIONS = ("random", "axes")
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
    """

    def __init__(self, sim_coeff=2.0, coeff=10.0, level="pooled", num_directions=256, directions="random",
                 target_std=1.0, eps=1e-4, apply_to="both", token_weight=1.0, pooled_weight=1.0, seed=0):
        super().__init__()
        for name, value, allowed in (("level", level, LEVELS), ("directions", directions, DIRECTIONS),
                                     ("apply_to", apply_to, APPLY_TO)):
            if value not in allowed:
                raise ValueError(f"svreg.{name} must be one of {allowed}, got {value!r}")
        for name, value in (("sim_coeff", sim_coeff), ("coeff", coeff), ("token_weight", token_weight),
                            ("pooled_weight", pooled_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"svreg.{name} must be finite and >= 0, got {value!r}")
        for name, value in (("target_std", target_std), ("eps", eps)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"svreg.{name} must be finite and > 0, got {value!r}")
        if int(num_directions) != num_directions or num_directions < 1:
            raise ValueError(f"svreg.num_directions must be a positive integer, got {num_directions!r}")
        self.sim_coeff, self.coeff = float(sim_coeff), float(coeff)
        self.level, self.directions, self.apply_to = level, directions, apply_to
        self.num_directions = int(num_directions)
        self.target_std, self.eps = float(target_std), float(eps)
        self.level_weights = {"tokens": {"tokens": 1.0}, "pooled": {"pooled": 1.0},
                              "both": {"tokens": float(token_weight), "pooled": float(pooled_weight)}}[level]
        self.seed = int(seed)
        self._generator = torch.Generator().manual_seed(self.seed)  # CPU: works for every device

    def extra_repr(self):
        return (f"sim_coeff={self.sim_coeff}, coeff={self.coeff}, level={self.level}, directions={self.directions}, "
                f"num_directions={self.num_directions}, target_std={self.target_std}, eps={self.eps}, "
                f"apply_to={self.apply_to}, level_weights={self.level_weights}, seed={self.seed}")

    def sample_directions(self, dim, device):
        """(dim, num_directions) unit columns, or None for "axes". Sampled on CPU (33k numbers), then moved."""
        if self.directions == "axes":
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

    def penalty(self, rows, u):
        """R for one (N, C) sample, and the detached mean projected std (no eps)."""
        n = rows.shape[0]
        if n < 2:
            raise ValueError(f"SVReg needs at least 2 rows to estimate a standard deviation, got {n} "
                             f"(for level 'pooled' the rows are the samples of the batch)")
        x = rows - rows.mean(dim=0)
        proj = x if u is None else x @ u
        var = proj.square().sum(dim=0) / (n - 1)
        r = F.relu(self.target_std - torch.sqrt(var + self.eps)).square().mean()
        return r, var.detach().sqrt().mean()

    def forward(self, pred, target):
        if pred.shape != target.shape or pred.ndim != 5:
            raise ValueError(f"expected pred and target of the same (B, C, T, H, W) shape, got "
                             f"{tuple(pred.shape)} and {tuple(target.shape)}")
        # fp32 outside autocast: a variance of half-precision products is not trustworthy
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            repr_loss = F.mse_loss(pred, target)
            u = self.sample_directions(pred.shape[1], pred.device)
            branches = {"both": (pred, target), "pred": (pred,), "target": (target,)}[self.apply_to]
            out = {"repr_loss": repr_loss}
            reg = repr_loss.new_zeros(())
            for level, weight in self.level_weights.items():
                terms = [self.penalty(self.rows(z, level), u) for z in branches]
                r = torch.stack([t[0] for t in terms]).mean()
                out[f"svreg_loss_{level}"] = r
                out[f"svreg_std_{level}"] = torch.stack([t[1] for t in terms]).mean()
                reg = reg + weight * r
            out["svreg_loss"] = reg
            out["loss"] = self.sim_coeff * repr_loss + self.coeff * reg
        return out
