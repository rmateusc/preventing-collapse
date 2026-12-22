import copy
import torch
import torch.nn.functional as F
import torch.distributed as dist
from functools import partial
from einops import rearrange
from collections import defaultdict

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ConvDecoder

def get_model_and_loss_cnn(dims, num_res_blocks, num_frames, in_chans=2, sim_coeff=25, std_coeff=25, cov_coeff=1):
    encoder = ConvEncoder(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
    loss = partial(vicreg_loss_3d,
                sim_coeff=sim_coeff,
                std_coeff=std_coeff,
                cov_coeff=cov_coeff,
                n_chunks=5)
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def vicreg_loss_3d(
    x, y, sim_coeff, std_coeff, cov_coeff, n_chunks=10,
    num_groups=1,
    fp32_stats=False,
    zscore_for_cov=False,
    adaptive_cov_scale=False
):
    """
    x,y: (B, C, T, H, W)
    """

    # Flatten to (N, C) where N = B*T*H*W
    x = rearrange(x, 'b c t h w -> (b t h w) c')
    y = rearrange(y, 'b c t h w -> (b t h w) c')

    N = x.shape[0]

    # Shuffle rows to decorrelate neighborhoods, then chunk
    shuffle_idx = torch.randperm(N, device=x.device)
    x_shuffled = x[shuffle_idx]
    y_shuffled = y[shuffle_idx]

    # Ensure chunks are valid (keep chunks >=1 and not smaller than ~C_group*8)
    n_chunks = max(1, int(n_chunks))
    x_chunks = x_shuffled.chunk(n_chunks, dim=0)
    y_chunks = y_shuffled.chunk(n_chunks, dim=0)

    # Return mean over chunks
    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        out = vicreg_loss(
            x_chunk, y_chunk, sim_coeff, std_coeff, cov_coeff,
            num_groups=num_groups, fp32_stats=fp32_stats,
            zscore_for_cov=zscore_for_cov, adaptive_cov_scale=adaptive_cov_scale
        )
        (loss, repr_loss, std_loss, cov_loss,
         std_loss_x, std_loss_y, cov_loss_x, cov_loss_y) = out

        losses['loss'].append(loss)
        losses['repr_loss'].append(repr_loss)
        losses['std_loss'].append(std_loss)
        losses['cov_loss'].append(cov_loss)
        losses['std_loss_x'].append(std_loss_x)
        losses['std_loss_y'].append(std_loss_y)
        losses['cov_loss_x'].append(cov_loss_x)
        losses['cov_loss_y'].append(cov_loss_y)

    return {k: torch.stack(v).mean() for k, v in losses.items()}


def vicreg_loss(
    x, y, sim_coeff, std_coeff, cov_coeff,
    num_groups=8, fp32_stats=True, zscore_for_cov=False, adaptive_cov_scale=False
):
    """
    x, y: (N, C)
    Group-wise covariance penalty for stability when N << C.
    """
    N, C = x.shape
    assert C % num_groups == 0, f"C={C} must be divisible by num_groups={num_groups}"
    Cg = C // num_groups

    def off_diagonal(m):
        n, m_ = m.shape
        assert n == m_
        return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    # ---- representation loss (keep in original dtype) ----
    repr_loss = F.mse_loss(x, y)

    # For stats, optionally upcast to fp32 for stability
    xs = x.float() if fp32_stats else x
    ys = y.float() if fp32_stats else y

    # Center
    xs = xs - xs.mean(dim=0)
    ys = ys - ys.mean(dim=0)

    # ---- variance (same as your impl) ----
    std_x = torch.sqrt(xs.var(dim=0, unbiased=False) + 1e-4)
    std_y = torch.sqrt(ys.var(dim=0, unbiased=False) + 1e-4)
    std_loss_x = torch.mean(F.relu(1.0 - std_x)) / 2.0
    std_loss_y = torch.mean(F.relu(1.0 - std_y)) / 2.0
    std_loss = std_loss_x + std_loss_y

    # ---- (optional) z-score before covariance so cov ~ correlations ----
    if zscore_for_cov:
        sx = std_x.detach().clamp_min(1e-3)
        sy = std_y.detach().clamp_min(1e-3)
        xs = xs / sx
        ys = ys / sy

    # ---- group-wise covariance ----
    cov_loss_x = xs.new_tensor(0.0)
    cov_loss_y = ys.new_tensor(0.0)

    # Optional: adapt cov weight when N is small relative to Cg
    # scale ~ 1 when N >= 8*Cg, smaller otherwise
    if adaptive_cov_scale:
        scale = min(1.0, float(N) / float(8 * Cg))
    else:
        scale = 1.0

    for g in range(num_groups):
        xg = xs[:, g*Cg:(g+1)*Cg]
        yg = ys[:, g*Cg:(g+1)*Cg]

        # covariance within group (unbiased=False to match above var)
        cov_xg = (xg.T @ xg) / max(1, (N - 1))
        cov_yg = (yg.T @ yg) / max(1, (N - 1))

        cov_loss_x = cov_loss_x + off_diagonal(cov_xg).pow_(2).sum().div(Cg)
        cov_loss_y = cov_loss_y + off_diagonal(cov_yg).pow_(2).sum().div(Cg)

    cov_loss_x = cov_loss_x / num_groups
    cov_loss_y = cov_loss_y / num_groups
    cov_loss = scale * (cov_loss_x + cov_loss_y)

    total_loss = (
        sim_coeff * repr_loss
        + std_coeff * std_loss
        + cov_coeff * cov_loss
    )

    return total_loss, repr_loss, std_loss, cov_loss, std_loss_x, std_loss_y, cov_loss_x, cov_loss_y

# randall's method: match distribution of embeddings to isotropic Gaussian
class BCS(torch.nn.Module):
    # [local] `step` picks the random projection directions. It must persist across calls so the
    # directions change every training step (as in LeJEPA); upstream built a new BCS per call, so step
    # was always 0 and the same directions were reused forever. All DDP ranks advance it in lockstep.
    # `seed` (the run's seed, or 0) offsets it so different seeds also draw different directions.
    # `resample=False` keeps the step at 0 and seeds with 0, i.e. upstream's fixed directions.
    def __init__(self, num_slices=1024, seed=0, resample=True):
        super().__init__()
        self.num_slices = num_slices
        self.seed = int(seed)
        self.resample = bool(resample)
        self.step = 0

    @staticmethod
    def epps_pulley(x):
        def all_reduce(x, op):
            if dist.is_available() and dist.is_initialized():
                op = dist.nn.ReduceOp.__dict__[op]
                dist.nn.all_reduce(x, op=op)
                return x
            else:
                return x

        # integration points
        t = torch.linspace(-4, 4, 17, device=x.device)
        # theoretical CF for N(0, 1)
        exp_f = torch.exp(-0.5 * t**2)
        # ECF
        x_t = x.unsqueeze(2) * t  # (N, M, T)
        ecf = (1j * x_t).exp().mean(0)
        ecf = all_reduce(ecf, op="AVG")
        # weighted L2 distance
        err = exp_f * (ecf - exp_f).abs() ** 2
        T = torch.trapz(err, t, dim=1)
        return T

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            dev = views.device
            g = torch.Generator(device=dev)
            # mixed into 32 bits: the CPU generator ignores the upper 32 bits of a seed.
            # hash() of an int tuple is deterministic (not randomized per process), so all DDP ranks agree.
            # [merge] resample=False is upstream's manual_seed(0) exactly (the step stays 0): the fallback
            # of vicreg_loss_bcs then draws the directions of the runs made without a persistent BCS.
            # With resample=True the seeding is that of the branch sigreg-fixes (run 6iliwzzk), step 0 included.
            mixed = hash((self.seed, self.step)) & 0xFFFFFFFF if self.resample else 0
            g.manual_seed(mixed)
            proj_shape = (views.size(2), self.num_slices)
            A = torch.randn(proj_shape, device=dev, generator=g)
            A /= A.norm(p=2, dim=0)
        views_A = views @ A
        # [local] advance only on training calls: validation (under no_grad) reuses the current directions
        if self.resample and torch.is_grad_enabled():
            self.step += 1
        return sum(self.epps_pulley(v).mean() for v in views_A) / len(views)

def vicreg_loss_bcs(x, y, sim_coeff, bcs_coeff, num_slices=1024, pool="flatten", scale_by_n=False, bcs=None):
    """x, y: (B, C, T, H, W). The prediction loss always uses the full maps.

    [local] Two options, both off by default (= upstream), following LeJEPA (arXiv 2511.08544) and LeWM:
      pool="mean"      SIGReg sees one C-dim vector per sample (mean over T, H, W) instead of the
                       flattened (T*H*W*C)-dim map; both papers apply it to one global embedding per sample.
      scale_by_n=True  multiply the Epps-Pulley statistic by the number of samples N, as the papers' code
                       does (EP = N * integral); without it the regularizer is N times weaker.
    """
    # [local] pass a persistent `bcs` to resample the directions (Trainer does with train.bcs_resample);
    # the fallback reproduces upstream's fixed directions
    if bcs is None:
        bcs = BCS(num_slices=num_slices, resample=False)

    sim_loss = F.mse_loss(x, y)

    if pool == "mean":
        xs, ys = x.mean(dim=(2, 3, 4)), y.mean(dim=(2, 3, 4))
    elif pool == "flatten":
        xs = rearrange(x, 'b c t h w -> b (t h w c)')
        ys = rearrange(y, 'b c t h w -> b (t h w c)')
    else:
        raise ValueError(f"unknown SIGReg pooling {pool!r} (expected 'flatten' or 'mean')")

    bcs_loss = bcs(xs, ys)
    if scale_by_n:
        world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        bcs_loss = bcs_loss * xs.size(0) * world

    loss_dict = {
        'loss': sim_coeff * sim_loss + bcs_coeff * bcs_loss,
        'sim_loss': sim_loss,
        'bcs_loss': bcs_loss,
    }
    return loss_dict

class TwoScaleLoss(torch.nn.Module):
    """[local] Our criterion: VICReg on the per-position features + SIGReg on one vector per clip.

    VICReg (vicreg_loss_3d) keeps the (b t h w) feature vectors diverse, but the clip-level vector the
    evaluation reads (the map averaged over t, h, w) can still collapse into a few directions. This adds
    SIGReg (LeJEPA, arXiv 2511.08544) on that clip vector: the clip's per-channel mean and, by default,
    its per-channel std over the map (clip_stats="meanstd", 2C numbers; "mean" for C).

        loss = vicreg_loss_3d(x, y)  +  clip_coeff * clip_loss

    clip_loss is the Epps-Pulley statistic of the clip vectors on num_slices random directions, averaged
    over x and y, times the number of clips (scale_by_n, as in LeJEPA / LeWM). Directions are drawn
    anew at each training step (seeded by `seed` + step) and stay fixed when gradients are off (val).
    The statistic runs in fp32 outside autocast. clip_coeff=0 gives exactly the VICReg baseline.
    """

    def __init__(self, sim_coeff, std_coeff, cov_coeff, clip_coeff=1.0, clip_stats="meanstd",
                 num_slices=1024, scale_by_n=True, n_chunks=5, seed=0):
        super().__init__()
        if clip_stats not in ("mean", "meanstd"):
            raise ValueError(f"unknown clip_stats {clip_stats!r} (expected 'mean' or 'meanstd')")
        self.vicreg = partial(vicreg_loss_3d, sim_coeff=sim_coeff, std_coeff=std_coeff,
                              cov_coeff=cov_coeff, n_chunks=n_chunks)
        self.clip_coeff = clip_coeff
        self.clip_stats = clip_stats
        self.num_slices = num_slices
        self.scale_by_n = scale_by_n
        self.seed = seed
        self.step = 0

    def clip_vectors(self, z):
        """(B, C, T, H, W) -> (B, C) or (B, 2C), in fp32."""
        z = z.float().flatten(2)  # (B, C, T*H*W)
        if self.clip_stats == "mean":
            return z.mean(-1)
        return torch.cat([z.mean(-1), torch.sqrt(z.var(-1, unbiased=False) + 1e-6)], dim=1)

    def directions(self, dim, device):
        g = torch.Generator(device=device)
        g.manual_seed(self.seed * 1_000_003 + self.step)
        A = torch.randn((dim, self.num_slices), device=device, generator=g)
        return A / A.norm(p=2, dim=0)

    def forward(self, x, y):
        out = self.vicreg(x, y)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xs, ys = self.clip_vectors(x), self.clip_vectors(y)
            A = self.directions(xs.size(1), xs.device)
            clip_loss = (BCS.epps_pulley(xs @ A).mean() + BCS.epps_pulley(ys @ A).mean()) / 2
            if self.scale_by_n:
                world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
                clip_loss = clip_loss * xs.size(0) * world
        if torch.is_grad_enabled():
            self.step += 1
        out['vicreg_loss'] = out['loss']
        out['clip_loss'] = clip_loss
        out['loss'] = out['loss'] + self.clip_coeff * clip_loss
        return out


def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder