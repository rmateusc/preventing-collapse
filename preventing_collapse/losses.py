"""Reference criteria from the self-supervised literature, as `loss_fn(pred, target)` for this JEPA.

All three keep the JEPA of the project brief (encoder f, predictor g, prediction of the target
embedding) and differ only in what stands in the place of the anti-collapse term:

    infonce   InfoNCE between predictions and targets, the other rows of the batch as negatives
              (van den Oord et al. 2018), or AnInfoNCE with a learned diagonal metric
              (Rusak et al. 2024, arXiv 2407.00143, Eq. 3).
    barlow    Barlow Twins: the cross-correlation matrix of predictions and targets is pushed to
              the identity (Zbontar et al. 2021, arXiv 2103.03230, Eq. 1).
    byol      BYOL: no explicit term. The target comes from an exponential moving average of the
              encoder and carries no gradient (Grill et al. 2020, arXiv 2006.07733). The moving
              average itself lives in preventing_collapse/ema.py.

    loss = sim_coeff * mse(pred, target) + coeff * R(pred, target)        (infonce, barlow)
    loss = coeff * (2 - 2 cos(pred, sg(target)))                           (byol, normalize=true)

Inputs are (B, C, T, H, W). `level` chooses the rows the statistics are taken over, as in
preventing_collapse/svreg.py: "tokens" = every position, "pooled" = one vector per sample
(`pooled_stats`: per-channel mean, or mean and std). Statistics are local to one micro-batch and
one process: gradient accumulation does not pool them, so a pooled criterion sees `batch_size` rows.

Every loss returns a dict of 0-d tensors with a fixed key set; `loss` is what the trainer
backpropagates and `repr_loss` is always the plain mse(pred, target), so runs of different
criteria can be compared on one prediction-error axis.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

LEVELS = ("tokens", "pooled")
POOLED_STATS = ("mean", "meanstd")


def to_rows(z, level, pooled_stats="mean"):
    """(B, C, T, H, W) -> (N, D) rows in fp32."""
    z = z.float()
    if level == "tokens":
        return z.movedim(1, -1).reshape(-1, z.shape[1])
    flat = z.flatten(2)
    if pooled_stats == "mean":
        return flat.mean(-1)
    return torch.cat([flat.mean(-1), torch.sqrt(flat.var(-1, unbiased=False) + 1e-6)], dim=1)


def _check(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def _check_inputs(pred, target):
    if pred.shape != target.shape or pred.ndim != 5:
        raise ValueError(f"expected pred and target of the same (B, C, T, H, W) shape, got "
                         f"{tuple(pred.shape)} and {tuple(target.shape)}")


class InfoNCELoss(nn.Module):
    """InfoNCE / AnInfoNCE between the prediction rows a_i and the target rows b_i.

    Row i of the predictions is the anchor, row i of the targets its positive, and the other N - 1
    target rows of the micro-batch are the negatives (the paper draws them from the marginal; rows
    of one batch are the usual approximation). With `symmetric` the roles are also swapped and the
    two cross-entropies averaged.

        logits_ij = a_i . b_j / temperature                                  (anisotropic=false, Eq. 1)
        logits_ij = - sum_d Lambda_d (a_id - b_jd)^2                          (anisotropic=true,  Eq. 3)
        R = mean_i  -log softmax_j(logits_ij)[i]

    Lambda is a trainable positive diagonal, Lambda_d = exp(theta_d) / (2 * temperature). With
    theta = 0 and unit rows, Eq. 3 equals Eq. 1 at the same temperature (|a - b|^2 = 2 - 2 a.b), so
    the two variants start from the same loss. The paper gives no parametrisation of Lambda; this
    one is ours. `normalize` puts the rows on the unit sphere (the paper's assumption, and what its
    image experiments do).

    level="tokens": positions of the same clip are negatives of each other. At most `max_rows`
    rows are used (a random subset, drawn from this module's own generator), since the logits are
    N x N.

    Extra keys: infonce_loss (R), infonce_acc (fraction of anchors whose positive has the largest
    logit; chance is 1 / N), infonce_rows (N), and for the anisotropic variant lambda_mean,
    lambda_min, lambda_max.
    """

    def __init__(self, sim_coeff=2.0, coeff=1.0, temperature=0.2, level="pooled", pooled_stats="mean",
                 normalize=True, symmetric=True, anisotropic=False, dim=None, max_rows=4096, seed=0):
        super().__init__()
        _check("infonce.level", level, LEVELS)
        _check("infonce.pooled_stats", pooled_stats, POOLED_STATS)
        for name, value in (("sim_coeff", sim_coeff), ("coeff", coeff)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"infonce.{name} must be finite and >= 0, got {value!r}")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"infonce.temperature must be finite and > 0, got {temperature!r}")
        self.sim_coeff, self.coeff, self.temperature = float(sim_coeff), float(coeff), float(temperature)
        self.level, self.pooled_stats = level, pooled_stats
        self.normalize, self.symmetric, self.anisotropic = bool(normalize), bool(symmetric), bool(anisotropic)
        self.max_rows = int(max_rows)
        self._generator = torch.Generator().manual_seed(int(seed))
        if self.anisotropic:
            if dim is None:
                raise ValueError("infonce.anisotropic needs the row width (dim) to create Lambda")
            self.log_lambda = nn.Parameter(torch.zeros(int(dim)))

    def logits(self, a, b):
        if not self.anisotropic:
            return a @ b.T / self.temperature
        lam = self.log_lambda.float().exp() / (2 * self.temperature)
        # sum_d lam_d (a_id - b_jd)^2 without the (N, N, D) tensor
        sq = (a.square() @ lam)[:, None] + (b.square() @ lam)[None, :] - 2 * (a * lam) @ b.T
        return -sq

    def forward(self, pred, target):
        _check_inputs(pred, target)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            repr_loss = F.mse_loss(pred, target)
            a, b = to_rows(pred, self.level, self.pooled_stats), to_rows(target, self.level, self.pooled_stats)
            n = a.shape[0]
            if n < 2:
                raise ValueError(f"InfoNCE needs at least 2 rows (one negative), got {n}")
            if n > self.max_rows:
                generator = self._generator if torch.is_grad_enabled() else torch.Generator().manual_seed(0)
                keep = torch.randperm(n, generator=generator)[:self.max_rows].to(a.device)
                a, b, n = a[keep], b[keep], self.max_rows
            if self.normalize:
                a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
            logits = self.logits(a, b)
            labels = torch.arange(n, device=a.device)
            nce = F.cross_entropy(logits, labels)
            if self.symmetric:
                nce = (nce + F.cross_entropy(logits.T, labels)) / 2
            out = {
                "loss": self.sim_coeff * repr_loss + self.coeff * nce,
                "repr_loss": repr_loss,
                "infonce_loss": nce,
                "infonce_acc": (logits.detach().argmax(dim=1) == labels).float().mean(),
                "infonce_rows": repr_loss.new_tensor(float(n)),
            }
            if self.anisotropic:
                lam = (self.log_lambda.detach().float().exp() / (2 * self.temperature))
                out.update(lambda_mean=lam.mean(), lambda_min=lam.min(), lambda_max=lam.max())
        return out


class BarlowTwinsLoss(nn.Module):
    """Barlow Twins on the prediction rows a and the target rows b.

    Each column is standardised over the rows of the micro-batch, c = a^T b / N is the (D, D)
    cross-correlation matrix, and

        R = ( sum_i (1 - c_ii)^2 + offdiag_coeff * sum_{i != j} c_ij^2 ) / D

    (Eq. 1 of the paper, divided by D so that R is of order 1 for any width; offdiag_coeff is the
    paper's lambda, 5e-3 there). c is not defined for a column of zero variance: `eps` is added to
    the variance, so a dead column gives c_ii = 0 and the full on-diagonal penalty.

    c is invariant to the scale of each column, and mse(pred, target) falls when all embeddings
    shrink. Nothing here keeps the scale up, so `bt_std` (mean column std of the two branches, before
    standardising) is logged: a value falling towards 0 is scale collapse behind a healthy c.

    Needs many more rows than columns: with level="pooled" and 8 clips the matrix has rank <= 7.

    Extra keys: bt_loss (R), bt_on_diag, bt_off_diag (the two sums, each divided by D), bt_std.
    """

    def __init__(self, sim_coeff=2.0, coeff=1.0, offdiag_coeff=5e-3, level="tokens", pooled_stats="mean", eps=1e-4):
        super().__init__()
        _check("barlow.level", level, LEVELS)
        _check("barlow.pooled_stats", pooled_stats, POOLED_STATS)
        for name, value in (("sim_coeff", sim_coeff), ("coeff", coeff), ("offdiag_coeff", offdiag_coeff)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"barlow.{name} must be finite and >= 0, got {value!r}")
        self.sim_coeff, self.coeff, self.offdiag_coeff = float(sim_coeff), float(coeff), float(offdiag_coeff)
        self.level, self.pooled_stats, self.eps = level, pooled_stats, float(eps)

    def forward(self, pred, target):
        _check_inputs(pred, target)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            repr_loss = F.mse_loss(pred, target)
            a, b = to_rows(pred, self.level, self.pooled_stats), to_rows(target, self.level, self.pooled_stats)
            n, d = a.shape
            if n < 2:
                raise ValueError(f"Barlow Twins needs at least 2 rows, got {n}")
            a, b = a - a.mean(0), b - b.mean(0)
            var_a, var_b = a.square().mean(0), b.square().mean(0)
            c = (a / torch.sqrt(var_a + self.eps)).T @ (b / torch.sqrt(var_b + self.eps)) / n
            diag = c.diagonal()
            on = (1 - diag).square().sum() / d
            off = (c.square().sum() - diag.square().sum()) / d
            bt = on + self.offdiag_coeff * off
            out = {
                "loss": self.sim_coeff * repr_loss + self.coeff * bt,
                "repr_loss": repr_loss,
                "bt_loss": bt,
                "bt_on_diag": on,
                "bt_off_diag": off,
                "bt_std": ((var_a.detach().sqrt().mean() + var_b.detach().sqrt().mean()) / 2),
            }
        return out


class ByolLoss(nn.Module):
    """BYOL's regression loss. The trainer supplies `target` from the moving-average encoder,
    without gradient (preventing_collapse/ema.py reads `needs_ema_target` and the `ema_*` values).

        normalize=true :  R = mean over positions of  2 - 2 cos(pred, target)     (BYOL, Eq. 2)
        normalize=false:  R = mse(pred, target)                                    (no normalisation)

    The cosine is taken over the channels at each position, so the unit of comparison is the same
    token the other criteria use. There is no second, symmetrised pass: context and target are
    different frames, not two views of one input.

    ema_base is the moving-average rate at the first update; with ema_schedule="cosine" it rises to 1
    at the last update (BYOL, Section 3.3), with "constant" it stays. BYOL uses 0.996 for runs of
    ~100k updates; a 30-epoch run here has ~1000, so the default is lower (half-life of 69 updates).

    Extra keys: byol_loss (R), byol_cos (mean cosine, 1 = perfect prediction).
    """

    needs_ema_target = True

    def __init__(self, coeff=1.0, normalize=True, ema_base=0.99, ema_schedule="cosine"):
        super().__init__()
        _check("byol.ema_schedule", ema_schedule, ("cosine", "constant"))
        if not math.isfinite(coeff) or coeff <= 0:
            raise ValueError(f"byol.coeff must be finite and > 0, got {coeff!r}")
        if not 0 <= ema_base <= 1:
            raise ValueError(f"byol.ema_base must be in [0, 1], got {ema_base!r}")
        self.coeff, self.normalize = float(coeff), bool(normalize)
        self.ema_base, self.ema_schedule = float(ema_base), ema_schedule

    def forward(self, pred, target):
        _check_inputs(pred, target)
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float().detach()
            repr_loss = F.mse_loss(pred, target)
            cos = F.cosine_similarity(pred, target, dim=1).mean()
            r = 2 - 2 * cos if self.normalize else repr_loss
            out = {"loss": self.coeff * r, "repr_loss": repr_loss, "byol_loss": r, "byol_cos": cos.detach()}
        return out


LOSSES = {"infonce": InfoNCELoss, "barlow": BarlowTwinsLoss, "byol": ByolLoss}


def build_loss(name, train_cfg, seed=0, embed_dim=None):
    """The loss `model.loss=<name>` selects, from the `train.<name>` section of the config."""
    options = dict(train_cfg.get(name, None) or {})
    if name == "infonce":
        width = None
        if options.get("anisotropic", False):
            if embed_dim is None:
                raise ValueError("anisotropic InfoNCE needs embed_dim")
            width = embed_dim * (2 if options.get("level", "pooled") == "pooled"
                                 and options.get("pooled_stats", "mean") == "meanstd" else 1)
        return InfoNCELoss(sim_coeff=train_cfg.sim_coeff, seed=seed, dim=width, **options)
    if name == "barlow":
        return BarlowTwinsLoss(sim_coeff=train_cfg.sim_coeff, **options)
    if name == "byol":
        return ByolLoss(**options)
    raise ValueError(f"unknown loss {name!r} (expected one of {sorted(LOSSES)})")
