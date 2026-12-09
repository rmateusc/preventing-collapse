"""Representation-health statistics for embeddings (collapse diagnostics).

Everything here is a pure read of detached activations: no parameters, no gradients and
no random numbers, so calling it cannot change the training trajectory.
"""
import torch

RANKME_EPS = 1e-7  # the paper gives no value for RankMe's epsilon; 1e-7 is the commonly used one


def rankme_from_gram_eigenvalues(eig, n=None, eps=RANKME_EPS):
    """RankMe (Garrido et al. 2022, arXiv 2210.02885, Eq. 1) from the eigenvalues of Z^T Z.

    RankMe(Z) = exp(-sum_k p_k log p_k),  p_k = sigma_k(Z) / ||sigma(Z)||_1 + eps, where the singular
    values of the (N, K) matrix Z are the square roots of the eigenvalues of Z^T Z. Any positive
    multiple of Z^T Z gives the same value (p is normalised), so a covariance matrix serves for the
    centred Z. `n` is the number of rows: the sum runs over the min(N, K) singular values, so with
    N < K only the N largest eigenvalues are kept (the other K - N are zero up to round-off, and
    would each add -eps log eps to the entropy). Without `n` all K are used. An all-zero spectrum
    gives 1.0, the convention `covariance_stats` uses for erank / pr.
    """
    sigma = torch.as_tensor(eig).double().clamp_min(0).sqrt()
    if n is not None and n < sigma.numel():
        sigma = sigma.sort(descending=True).values[:max(1, int(n))]
    total = sigma.sum()
    if not torch.isfinite(total) or total <= 0:
        return 1.0
    p = sigma / total + eps
    return torch.exp(-(p * p.log()).sum()).item()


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

    def rankme(self):
        """RankMe of the uncentred (N, C) matrix of all rows seen so far (the paper's literal formula),
        from the raw second-moment matrix Z^T Z; None before the first update."""
        if self.s2 is None:
            return None
        return rankme_from_gram_eigenvalues(torch.linalg.eigvalsh(self.s2.double().cpu()), n=self.n)

    def stats(self):
        """All diagnostics of the rows seen so far: `covariance_stats` plus `rankme`; {} below 2 rows."""
        cov = self.covariance()
        if cov is None:
            return {}
        return {**covariance_stats(cov, n=self.n), "rankme": self.rankme()}


def covariance_stats(cov, n=None):
    """Collapse diagnostics from a (C, C) covariance matrix (`n`: the number of rows it was computed
    from, if known; only `rankme_centered` uses it, and only when n < C).

    std_mean / std_min : per-dimension standard deviation (min -> 0 means a dead dimension;
                         the VICReg variance term pushes each std towards >= 1)
    erank              : effective rank, exp(entropy of the normalised covariance eigenvalues),
                         between 1 (all variance on one direction) and C (isotropic)
    pr                 : participation ratio (sum l)^2 / sum l^2, a rank estimate that is more
                         sensitive to a few dominant directions
    rankme_centered    : RankMe of the CENTRED embedding matrix: exp(entropy of its normalised singular
                         values), i.e. of the square roots of the covariance eigenvalues (the factor
                         N - 1 cancels). erank is the same entropy over the eigenvalues themselves
                         (squared singular values): a different number.
                         The uncentred RankMe of the paper's formula needs the raw second moments:
                         `Moments.rankme`, reported as `rankme` by `Moments.stats` / `stats`.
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
        "rankme_centered": rankme_from_gram_eigenvalues(eig, n=n),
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
    return m.stats()
