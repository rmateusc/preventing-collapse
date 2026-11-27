"""Representation-health statistics for embeddings (collapse diagnostics).

Everything here is a pure read of detached activations: no parameters, no gradients and
no random numbers, so calling it cannot change the training trajectory.
"""
import torch


class Moments:
    """Running first/second moments of (N, C) rows, so statistics can be pooled over many batches."""

    def __init__(self):
        self.n = 0
        self.s1 = None  # (C,)
        self.s2 = None  # (C, C)

    @torch.no_grad()
    def update(self, x):
        x = x.detach().double()
        s1, s2 = x.sum(0), x.T @ x
        if self.s1 is None:
            self.s1, self.s2 = s1, s2
        else:
            self.s1 += s1
            self.s2 += s2
        self.n += x.shape[0]

    def covariance(self):
        """Unbiased covariance (C, C) of everything seen so far, or None if fewer than 2 rows."""
        if self.n < 2:
            return None
        mean = self.s1 / self.n
        return (self.s2 - self.n * torch.outer(mean, mean)) / (self.n - 1)


def covariance_stats(cov):
    """Collapse diagnostics from a (C, C) covariance matrix.

    std_mean / std_min : per-dimension standard deviation (min -> 0 means a dead dimension;
                         the VICReg variance term pushes each std towards >= 1)
    erank              : effective rank, exp(entropy of the normalised covariance eigenvalues),
                         between 1 (all variance on one direction) and C (isotropic)
    pr                 : participation ratio (sum l)^2 / sum l^2, a rank estimate that is more
                         sensitive to a few dominant directions
    corr_offdiag_abs   : mean |correlation| between different dimensions (0 = decorrelated)
    """
    cov = cov.double().cpu()
    var = cov.diagonal().clamp_min(0)
    std = var.sqrt()
    eig = torch.linalg.eigvalsh(cov).clamp_min(0)
    total = eig.sum()
    if total <= 0:
        erank = pr = 1.0
    else:
        p = eig / total
        nz = p[p > 0]
        erank = torch.exp(-(nz * nz.log()).sum()).item()
        pr = (total**2 / (eig**2).sum()).item()
    denom = torch.outer(std, std).clamp_min(1e-12)
    corr = cov / denom
    c = cov.shape[0]
    off = (corr.abs().sum() - corr.diagonal().abs().sum()) / max(1, c * (c - 1))
    return {
        "std_mean": std.mean().item(),
        "std_min": std.min().item(),
        "erank": erank,
        "pr": pr,
        "corr_offdiag_abs": off.item(),
    }


def _full_precision(x):
    """Under autocast the hooked activations arrive in bf16 / fp16. Averaging 196 positions in half
    precision loses the small differences between samples the pooled statistics are about, so
    everything is upcast before any arithmetic."""
    x = x.detach()
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def to_rows(x):
    """(B, C, *spatial) -> (B*prod(spatial), C): the same token view the VICReg loss uses."""
    x = _full_precision(x)
    return x.movedim(1, -1).reshape(-1, x.shape[1])


def to_pooled_rows(x):
    """(B, C, *spatial) -> (B, C): one spatially averaged vector per sample."""
    x = _full_precision(x)
    return x if x.dim() == 2 else x.flatten(2).mean(-1)


def stats(rows):
    """Diagnostics for a single (N, C) batch of rows; {} if there are too few rows."""
    m = Moments()
    m.update(rows)
    cov = m.covariance()
    return {} if cov is None else covariance_stats(cov)
