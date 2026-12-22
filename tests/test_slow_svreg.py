"""Slow SVReg: the slowness term on the last channels, and how the context embedding reaches it."""
import pytest
import torch
from omegaconf import OmegaConf

import toy
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from preventing_collapse import perf as P
from preventing_collapse.svreg import SVRegLoss

CONFIG = toy.REPO / "configs" / "train_activematter_slow_svreg.yaml"


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def as_5d(rows):
    return rows[:, :, None, None, None]


# ---------------------------------------------------------------- the ratio itself

def test_slowness_is_zero_for_unchanged_and_one_for_unrelated_windows():
    b0 = torch.randn(4000, 8, generator=gen(0))
    assert SVRegLoss.slowness(b0, b0).item() == 0.0
    b1 = torch.randn(4000, 8, generator=gen(1))
    assert SVRegLoss.slowness(b0, b1).item() == pytest.approx(1.0, abs=0.05)


def test_slowness_cannot_be_lowered_by_shrinking_the_channels():
    b0, b1 = torch.randn(256, 8, generator=gen(0)), torch.randn(256, 8, generator=gen(1))
    b1 = 0.8 * b0 + 0.6 * b1
    assert SVRegLoss.slowness(1e-3 * b0, 1e-3 * b1).item() == pytest.approx(SVRegLoss.slowness(b0, b1).item(), rel=1e-4)


# ---------------------------------------------------------------- inside the loss

def test_slow_dims_zero_is_exactly_plain_svreg():
    z = torch.randn(32, 16, 2, 3, 3, generator=gen(0))
    p = torch.randn(32, 16, 2, 3, 3, generator=gen(1))
    plain, off = SVRegLoss(num_directions=32, seed=3), SVRegLoss(num_directions=32, seed=3, slow_dims=0)
    assert not off.uses_context
    a, b = plain(p, z), off(p, z, context=z)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_total_adds_slow_coeff_times_the_slow_channels_ratio():
    ctx, tgt = torch.randn(32, 16, 2, 3, 3, generator=gen(0)), torch.randn(32, 16, 2, 3, 3, generator=gen(1))
    pred = torch.randn(32, 16, 2, 3, 3, generator=gen(2))
    base = SVRegLoss(num_directions=32, seed=3)(pred, tgt)
    loss = SVRegLoss(num_directions=32, seed=3, slow_dims=4, slow_coeff=0.5)
    assert loss.uses_context
    out = loss(pred, tgt, context=ctx)
    b0, b1 = ctx.mean(dim=(2, 3, 4)), tgt.mean(dim=(2, 3, 4))
    assert out["slow_loss"].item() == pytest.approx(SVRegLoss.slowness(b0[:, -4:], b1[:, -4:]).item())
    assert out["slow_loss_free"].item() == pytest.approx(SVRegLoss.slowness(b0[:, :-4], b1[:, :-4]).item())
    assert out["loss"].item() == pytest.approx(base["loss"].item() + 0.5 * out["slow_loss"].item(), rel=1e-6)
    assert not out["slow_loss_free"].requires_grad


def test_gradient_moves_only_the_slow_channels_of_the_two_windows_together():
    ctx = torch.randn(32, 16, 1, 2, 2, generator=gen(0), requires_grad=True)
    tgt = torch.randn(32, 16, 1, 2, 2, generator=gen(1), requires_grad=True)
    out = SVRegLoss(coeff=0.0, sim_coeff=0.0, slow_dims=4)(tgt.detach(), tgt, context=ctx)
    out["loss"].backward()
    assert torch.isfinite(ctx.grad).all() and torch.isfinite(tgt.grad).all()
    assert ctx.grad[:, :-4].abs().max().item() == 0.0 and ctx.grad[:, -4:].abs().max().item() > 0
    # a small step along the gradient makes the slow channels of consecutive windows closer
    with torch.no_grad():
        before = out["slow_loss"].item()
        after = SVRegLoss(slow_dims=4)(tgt - 0.5 * tgt.grad, tgt - 0.5 * tgt.grad, context=ctx - 0.5 * ctx.grad)["slow_loss"].item()
    assert after < before


def test_rejects_missing_or_mismatched_context_and_bad_settings():
    z = torch.randn(8, 16, 1, 2, 2)
    loss = SVRegLoss(slow_dims=4)
    with pytest.raises(ValueError):
        loss(z, z)
    with pytest.raises(ValueError):
        loss(z, z, context=torch.randn(8, 12, 1, 2, 2))
    with pytest.raises(ValueError):
        SVRegLoss(slow_dims=16)(z, z, context=z)          # every channel slow: nothing left free
    for bad in (dict(slow_dims=-1), dict(slow_dims=1.5), dict(slow_coeff=-1.0), dict(slow_coeff=float("nan"))):
        with pytest.raises(ValueError):
            SVRegLoss(**bad)


def test_statistics_are_fp32_under_autocast():
    z = torch.randn(16, 16, 1, 2, 2, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = SVRegLoss(slow_dims=4)(z, z, context=z)
    assert out["slow_loss"].dtype == torch.float32


# ---------------------------------------------------------------- how the context reaches the loss

class Recorder:
    def __init__(self, uses_context):
        self.uses_context, self.calls = uses_context, []

    def __call__(self, pred, target, **kw):
        self.calls.append(kw)
        return {"loss": pred.sum() * 0}


class Enc5d(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


@pytest.mark.parametrize("uses_context", [False, True])
def test_upstream_pred_fn_passes_the_context_only_when_asked(uses_context):
    trainer = object.__new__(JepaTrainer)
    ctx, tgt = torch.randn(2, 3, 1, 2, 2), torch.randn(2, 3, 1, 2, 2)
    rec = Recorder(uses_context)
    trainer.pred_fn({"context": ctx, "target": tgt}, (Enc5d(), torch.nn.Identity()), rec)
    assert (list(rec.calls[0]) == ["context"]) == uses_context
    if uses_context:
        assert torch.equal(rec.calls[0]["context"], ctx * 2.0)


def test_perf_forward_can_return_the_context_embedding():
    ctx, tgt = torch.randn(2, 3, 1, 2, 2), torch.randn(2, 3, 1, 2, 2)
    pred, t, c = P.perf_forward(P.PerfSettings(), Enc5d(), torch.nn.Identity(), ctx, tgt, return_context=True)
    assert torch.equal(c, ctx * 2.0) and torch.equal(t, tgt * 2.0) and torch.equal(pred, ctx * 2.0)
    assert len(P.perf_forward(P.PerfSettings(), Enc5d(), torch.nn.Identity(), ctx, tgt)) == 2


@pytest.mark.parametrize("uses_context", [False, True])
def test_perf_pred_fn_passes_the_context_only_when_asked(uses_context):
    trainer = object.__new__(P.PerfMixin)
    trainer.perf = P.PerfSettings(amp="bf16")       # a forward-changing tier: the perf path, not upstream's
    trainer.grad_scaler = None
    assert trainer.perf.changes_forward
    rec = Recorder(uses_context)
    ctx, tgt = torch.randn(2, 3, 1, 2, 2), torch.randn(2, 3, 1, 2, 2)
    trainer.pred_fn({"context": ctx, "target": tgt}, (Enc5d(), torch.nn.Identity()), rec)
    assert (list(rec.calls[0]) == ["context"]) == uses_context


# ---------------------------------------------------------------- config

def test_config_is_the_svreg_config_plus_batch_32_and_slow_channels():
    cfg = OmegaConf.to_container(compose(str(CONFIG)))
    base = OmegaConf.to_container(compose(str(CONFIG.with_name("train_activematter_svreg.yaml"))))
    assert (cfg["train"].pop("batch_size"), base["train"].pop("batch_size")) == (32, 8)
    assert cfg["train"]["target_global_batch_size"] == 256
    assert (cfg["train"]["svreg"].pop("slow_dims"), cfg["train"]["svreg"].pop("slow_coeff")) == (16, 1.0)
    assert (cfg["train"].pop("run_name"), base["train"].pop("run_name")) == ("slow-svreg", "svreg")
    assert cfg == base
    built = SVRegLoss(sim_coeff=2.0, **compose(str(CONFIG)).train.svreg)
    assert built.uses_context and built.slow_dims == 16
