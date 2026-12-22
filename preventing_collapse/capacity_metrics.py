"""Detached, rank-aware diagnostics; flattened samples use an N by N Gram matrix."""
import torch


def spectrum_summary(eigenvalues, n, d):
    eig = eigenvalues.detach().double().cpu().clamp_min(0)
    total = eig.sum()
    maximum = min(n - 1, d)
    if total > 0:
        p = eig / total
        nz = p[p > 0]
        erank = (-(nz * nz.log()).sum()).exp().item()
        pr = (total.square() / eig.square().sum()).item()
        largest = p.max().item()
    else:
        erank = pr = largest = 0.
    return dict(n_observations=n, feature_dim=d, attainable_rank=maximum,
                effective_rank=erank, effective_rank_normalized=erank / maximum if maximum else 0.,
                participation_ratio=pr, participation_ratio_normalized=pr / maximum if maximum else 0.,
                covariance_trace=total.item(), variance_per_dimension=total.item() / d,
                largest_eigenvalue_share=largest, eigenvalues=eig.tolist(), zero_trace=bool(total == 0))


def covariance_summary(cov, n):
    cov = cov.detach().double().cpu()
    cov = (cov + cov.T) / 2
    std = cov.diagonal().clamp_min(0).sqrt()
    out = spectrum_summary(torch.linalg.eigvalsh(cov), n, cov.shape[0])
    denom = torch.outer(std, std)
    corr = torch.where(denom > 0, cov / denom.clamp_min(torch.finfo(cov.dtype).tiny), 0.)
    mask = ~torch.eye(len(cov), dtype=torch.bool)
    out.update(std_mean=std.mean().item(), std_min=std.min().item(),
               corr_offdiag_abs=corr[mask].abs().mean().item() if mask.any() else 0.)
    return out


@torch.no_grad()
def row_summary(rows):
    """Feature covariance for narrow rows, dual spectrum for wide rows.

    Wide-row correlation is between centered observation vectors, explicitly
    named observation_corr_offdiag_abs; no feature correlation is claimed there.
    """
    x = rows.detach().double().cpu()
    n, d = x.shape
    if n < 2 or d < 1 or not torch.isfinite(x).all():
        raise ValueError('Diagnostics require finite rows, n >= 2 and d >= 1')
    x = x - x.mean(0)
    if d <= n and d <= 1024:
        return covariance_summary(x.T @ x / (n - 1), n)
    gram = x @ x.T / (n - 1)
    out = spectrum_summary(torch.linalg.eigvalsh(gram), n, d)
    std = (x.square().sum(0) / (n - 1)).sqrt()
    norm = gram.diagonal().clamp_min(0).sqrt()
    denom = torch.outer(norm, norm)
    corr = torch.where(denom > 0, gram / denom.clamp_min(torch.finfo(x.dtype).tiny), 0.)
    mask = ~torch.eye(n, dtype=torch.bool)
    out.update(std_mean=std.mean().item(), std_min=std.min().item(),
               observation_corr_offdiag_abs=corr[mask].abs().mean().item())
    # Pooled maps have small D even when N < D: channel correlations remain cheap.
    if d <= 1024:
        out['corr_offdiag_abs'] = covariance_summary(x.T @ x / (n - 1), n)['corr_offdiag_abs']
    return out


@torch.no_grad()
def representation_summary(embedding):
    x = embedding.detach().float()
    if x.shape[0] < 2:
        return {}  # final singleton cannot define a sample covariance
    return {
        'channel': row_summary(x.movedim(1, -1).reshape(-1, x.shape[1])),
        'sample': row_summary(x.flatten(1)),
        'pooled': row_summary(x.flatten(2).mean(-1) if x.ndim > 2 else x),
    }
