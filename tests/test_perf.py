"""`perf:` speed settings: off means untouched, the reformulated conv equals the original, tiers share checkpoints.

CPU only. What needs the GPU (cuDNN TF32 handling, timings, seeded loss traces against the
reference path) is measured with scripts/bench_step.py; see docs/performance.md.
"""
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

import toy
from physics_jepa import train as current
from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import ResidualBlock
from preventing_collapse import perf as P
from preventing_collapse import resume as R
from preventing_collapse.tracking import RunTracker
from test_training_equivalence import assert_same, reference, require_upstream  # noqa: F401  (fixture)

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "configs" / "train_activematter_fall26.yaml"


def tiny_model(seed=0, dtype=torch.float32):
    """The real encoder / predictor / loss at a size a CPU handles: 3D stages with T = 4, 2, 2, then 2D."""
    torch.manual_seed(seed)
    encoder, predictor, loss_fn = get_model_and_loss_cnn([4, 6, 8, 8, 8], [1, 1, 1, 1, 1], 4, in_chans=3, sim_coeff=2, std_coeff=40, cov_coeff=2)
    for component in (encoder, predictor):
        for p in component.parameters():  # layer scale starts at 1e-6, which would hide the conv behind the skip path
            if p.dim() == 1 and p.numel() and torch.all(p == 1e-6):
                p.data.fill_(0.5)
        component.to(dtype)
    return encoder, predictor, loss_fn


def tiny_batch(seed=1, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, 4, 32, 32, generator=g).to(dtype), torch.randn(2, 3, 4, 32, 32, generator=g).to(dtype)


def loss_and_grads(components, loss_fn, batch, perf=None):
    encoder, predictor = components
    torch.manual_seed(7)  # the loss shuffles rows
    if perf is not None and perf.changes_forward:
        pred, tgt = P.perf_forward(perf, encoder, predictor, *batch)
    else:
        ctx = encoder(batch[0])
        tgt = encoder(batch[1])
        pred = predictor(ctx)
    loss = loss_fn(pred.unsqueeze(2), tgt.unsqueeze(2))["loss"]
    params = [p for c in components for p in c.parameters()]
    return loss.detach(), torch.autograd.grad(loss, params)


# ---------------------------------------------------------------- settings / config files

def test_defaults_are_the_reference():
    s = P.PerfSettings()
    assert s.is_reference and s.numerics_class == "a" and not s.changes_model and not s.changes_forward
    assert P.PerfSettings.from_cfg(OmegaConf.create({})) == s
    assert P.PerfSettings.from_cfg(OmegaConf.create({"perf": {}})) == s


def test_default_config_selects_the_reference_and_tiers_have_the_documented_class(monkeypatch):
    monkeypatch.setenv("USER", "tester")
    assert P.PerfSettings.from_cfg(compose(str(CONFIG))).is_reference
    safe = P.PerfSettings.from_cfg(compose(str(CONFIG), ["perf=gb10_safe"]))
    fast = P.PerfSettings.from_cfg(compose(str(CONFIG), ["perf=gb10_fast"]))
    assert safe.numerics_class == "b" and safe.depthwise3d == "conv2d" and safe.amp == "none"
    assert fast.numerics_class == "c" and fast.amp == "fp16" and fast.compile
    # every flag can be switched on its own
    single = P.PerfSettings.from_cfg(compose(str(CONFIG), ["perf.cudnn_benchmark=true"]))
    assert single == P.PerfSettings(cudnn_benchmark=True) and single.numerics_class == "b"


@pytest.mark.parametrize("kwargs, expected", [
    (dict(depthwise3d="conv2d"), "b"),
    (dict(cudnn_benchmark=True), "b"),
    (dict(compile=True), "c"),   # measured on the GB10: 3e-4 relative gradient difference to eager mode
    (dict(channels_last=True), "b"),
    (dict(depthwise3d="conv2d", depthwise3d_group_width=4), "c"),
    (dict(amp="bf16"), "c"),
    (dict(cudnn_tf32=False), "c"),
    (dict(matmul_precision="high"), "c"),
])
def test_numerics_class(kwargs, expected):
    assert P.PerfSettings(**kwargs).numerics_class == expected


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        P.PerfSettings(amp="fp8")
    with pytest.raises(ValueError):
        P.PerfSettings(depthwise3d="fft")
    with pytest.raises(ValueError, match="unknown perf"):
        P.PerfSettings.from_cfg(OmegaConf.create({"perf": {"ampp": "bf16"}}))


def test_default_settings_touch_no_global_switch():
    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())
    P.apply_global_settings(P.PerfSettings())
    assert before == (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())


def test_tf32_switch_is_restored_even_on_error():
    before = torch.backends.cudnn.allow_tf32
    with pytest.raises(RuntimeError):
        with P._cudnn_tf32(not before):
            assert torch.backends.cudnn.allow_tf32 == (not before)
            raise RuntimeError
    assert torch.backends.cudnn.allow_tf32 == before


# ---------------------------------------------------------------- flags off => upstream, bit for bit

def test_flags_off_training_loop_is_bit_identical_to_upstream(reference, tmp_path):  # noqa: F811
    """The production class stack (ResumableMixin, PerfMixin) with the default perf section vs upstream's loop."""
    cfg = toy.toy_cfg(tmp_path)
    cfg.perf = OmegaConf.to_container(compose(str(CONFIG)).perf)

    class T(R.ResumableMixin, P.PerfMixin, toy.make_toy_trainer_class(current.Trainer)):
        pass

    trainer = T(cfg)
    trainer.tracker = RunTracker(None)
    trainer.perf = P.PerfSettings.from_cfg(cfg)
    assert trainer.perf.is_reference
    assert_same(reference, toy.run_training(trainer))


class _StubBase:
    """Stands in for JepaTrainer below the mixin: fixed components, upstream's pred_fn."""

    def __init__(self, cfg, components, loss_fn):
        self.cfg, self._components, self._loss_fn = cfg, components, loss_fn

    def get_model_components(self):
        return self._components, self._loss_fn

    def set_up_gradient_accumulation(self):
        return 32

    pred_fn = JepaTrainer.pred_fn


class _PerfStub(P.PerfMixin, _StubBase):
    pass


def test_flags_off_real_model_is_untouched_and_bit_identical():
    encoder, predictor, loss_fn = tiny_model()
    originals = {id(m) for m in encoder.modules()}
    batch = dict(zip(("context", "target"), tiny_batch()))
    torch.manual_seed(3)
    ref_pred, ref_loss = JepaTrainer.pred_fn(None, batch, [encoder, predictor], loss_fn)

    stub = _PerfStub(OmegaConf.create({"perf": OmegaConf.to_container(compose(str(CONFIG)).perf)}), [encoder, predictor], loss_fn)
    components, loss = stub.get_model_components()
    assert {id(m) for m in components[0].modules()} == originals  # no module was replaced
    assert not any(isinstance(m, P.DepthwiseConv3dAs2d) for c in components for m in c.modules())
    torch.manual_seed(3)
    pred, loss_dict = stub.pred_fn(batch, components, loss)
    assert torch.equal(pred, ref_pred)
    assert all(torch.equal(loss_dict[k], ref_loss[k]) for k in ref_loss)


# ---------------------------------------------------------------- fp16: GradScaler without editing upstream's loop

def make_scaler_trainer(cfg, resume=None, crash_at=None, scaler=True, growth_interval=2000, init_scale=65536.0):
    """The toy trainer with the fp16 machinery switched on (the toy model itself stays fp32)."""
    class T(R.ResumableMixin, P.PerfMixin, toy.make_toy_trainer_class(current.Trainer)):
        def pred_fn(self, batch, model_components, loss_fn):
            pred, loss_dict = super().pred_fn(batch, model_components, loss_fn)
            return pred, self.scale_loss_for_backward(loss_dict)

        def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
            start = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
            self.loaded_grads = [None if p.grad is None else p.grad.clone() for c in model_components for p in c.parameters()]
            return start

        def on_step_end(self, epoch, i):
            super().on_step_end(epoch, i)
            if crash_at == (epoch, i):
                raise _Crash()

    t = T(cfg, resume=resume)
    t.tracker = RunTracker(None)
    t.grad_scaler = torch.amp.GradScaler("cpu", init_scale=init_scale, growth_interval=growth_interval) if scaler else None
    return t


def test_scaled_gradient_has_the_value_of_the_loss_and_scaled_gradients():
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    w = torch.tensor([1.5, -2.0], requires_grad=True)
    loss = (w ** 2).sum()
    out = P.scaled_gradient(loss, scaler)
    assert out.item() == loss.item()
    out.backward()
    assert torch.equal(w.grad, 1024.0 * 2 * w.detach())


def test_grad_scaler_path_reproduces_upstream_training_bit_for_bit(reference, tmp_path):  # noqa: F811
    """With fp32 arithmetic the scale is an exact power of two, so scaling the backward pass, unscaling before
    the step and stepping through the GradScaler must give exactly upstream's weights, losses and optimizer state."""
    trainer = make_scaler_trainer(toy.toy_cfg(tmp_path))
    scale_before = trainer.grad_scaler.get_scale()
    result = toy.run_training(trainer)
    result["grads"] = [[None if g is None else g / trainer.grad_scaler.get_scale() for g in gs] for gs in result["grads"]]
    assert_same(reference, result)
    # the scaler was updated: once per optimizer update, not per micro-batch (growth_interval is 2000 updates)
    assert trainer.grad_scaler.get_scale() == scale_before
    assert trainer.grad_scaler._get_growth_tracker() == 3 * 3   # 8 batches / epoch, an update at i = 0, 3, 6


def test_non_finite_gradients_skip_the_update_and_are_counted():
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.SGD([w], lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    P.install_grad_scaler(optimizer, scaler)
    P.scaled_gradient((w ** 2).sum(), scaler).backward()
    optimizer.step()
    optimizer.zero_grad()
    assert torch.allclose(w, torch.tensor([0.8, 1.6])) and scaler.skipped_steps == 0 and scaler.get_scale() == 65536.0
    before = w.detach().clone()
    P.scaled_gradient((w * torch.tensor([float("inf"), 1.0])).sum(), scaler).backward()
    optimizer.step()
    optimizer.zero_grad()
    assert torch.equal(w, before) and scaler.skipped_steps == 1 and scaler.get_scale() == 32768.0


def test_grad_norm_hook_sees_unscaled_gradients(tmp_path):
    seen = {}
    for use_scaler in (False, True):
        trainer = make_scaler_trainer(toy.toy_cfg(tmp_path / str(use_scaler)), scaler=use_scaler)
        norms = []

        def before_step(optimizer, args, kwargs, norms=norms):
            norms.append(torch.stack([p.grad.norm() for g in optimizer.param_groups for p in g["params"]]).norm().item())

        orig = trainer.on_train_start

        def on_train_start(components, optimizer, *rest, orig=orig):
            optimizer.register_step_pre_hook(before_step)   # as RunTracker.watch_optimizer does
            return orig(components, optimizer, *rest)

        trainer.on_train_start = on_train_start
        toy.run_training(trainer)
        seen[use_scaler] = norms
    assert len(seen[True]) == 9 and seen[True] == seen[False]


@pytest.mark.parametrize("saved_with_scaler, resumed_with_scaler", [(True, False), (False, True), (True, True)])
def test_pending_gradients_move_between_fp16_and_other_tiers(tmp_path, saved_with_scaler, resumed_with_scaler):
    """last.pt holds the scaler state and the scale of the pending gradients; a resume converts them."""
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    with pytest.raises(_Crash):
        toy.run_training(make_scaler_trainer(cfg, crash_at=(1, 1), scaler=saved_with_scaler))   # stops mid accumulation window
    state = R.load_checkpoint(next(tmp_path.glob("*/last.pt")))[0]
    assert state["step_in_epoch"] == 1
    assert state["grad_scale"] == (65536.0 if saved_with_scaler else 1.0)
    assert (state["grad_scaler"] is not None) == saved_with_scaler
    true_grads = [g / state["grad_scale"] for comp in state["grads"].values() for g in comp.values()]
    assert true_grads and all(g.abs().sum() > 0 for g in true_grads)

    trainer = make_scaler_trainer(cfg, resume=R.find_resume_checkpoint("auto", cfg), scaler=resumed_with_scaler)
    toy.run_training(trainer)
    expected_scale = 65536.0 if resumed_with_scaler else 1.0
    for loaded, true in zip(trainer.loaded_grads, true_grads):
        assert torch.equal(loaded, true * expected_scale)
    assert trainer.tracker.global_step == 3 * 8


@pytest.mark.parametrize("width_on_resume, changed", [(4, True), (1, False)])
def test_resume_under_another_tier_is_recorded_in_the_run_config(tmp_path, width_on_resume, changed):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    cfg.perf = TIERS["safe"].to_dict()
    with pytest.raises(_Crash):
        toy.run_training(make_scaler_trainer(cfg, crash_at=(1, 1), scaler=False))
    cfg2 = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    cfg2.perf = P.PerfSettings(depthwise3d="conv2d", depthwise3d_group_width=width_on_resume).to_dict()
    trainer = make_scaler_trainer(cfg2, resume=R.find_resume_checkpoint("auto", cfg2), scaler=False)
    recorded = {}
    trainer.tracker.update_config = lambda values: recorded.update(values)   # what goes into the wandb config
    toy.run_training(trainer)
    assert recorded["resume"]["perf_changed"] is changed
    assert recorded["resume"]["perf_at_save"]["depthwise3d_group_width"] == 1
    assert recorded["resume"]["perf_now"]["depthwise3d_group_width"] == width_on_resume


def test_fp16_creates_a_grad_scaler_and_other_dtypes_do_not():
    for amp, expected in (("fp16", True), ("bf16", False), ("none", False)):
        encoder, predictor, loss_fn = tiny_model()
        stub = _PerfStub(OmegaConf.create({"perf": {"amp": amp}}), [encoder, predictor], loss_fn)
        stub.get_model_components()
        assert (stub.grad_scaler is not None) == expected
        if expected:   # upstream divides the loss by the 32 accumulation steps: the scale makes up for most of it
            assert stub.grad_scaler.get_scale() == 65536.0 * 32 / 4 and stub.grad_scaler.get_growth_interval() == 2000
    custom = _PerfStub(OmegaConf.create({"perf": {"amp": "fp16", "amp_init_scale": 1024, "amp_growth_interval": 50}}), list(tiny_model()[:2]), None)
    custom.get_model_components()
    assert custom.grad_scaler.get_scale() == 1024.0 and custom.grad_scaler.get_growth_interval() == 50
    assert P.PerfSettings(amp_growth_interval=50).is_reference and not P.PerfSettings(amp="fp16").is_reference


def test_scale_that_grows_during_the_run_still_reproduces_upstream(reference, tmp_path):  # noqa: F811
    """Growth happens in scaler.update(), right after a step, when no gradients are pending: every accumulation
    window is scaled and unscaled with one scale, so a changing scale cannot change the result."""
    trainer = make_scaler_trainer(toy.toy_cfg(tmp_path), growth_interval=2, init_scale=65536.0 * 4)   # powers of two scale exactly
    result = toy.run_training(trainer)
    final_scale = trainer.grad_scaler.get_scale()
    assert final_scale == 65536.0 * 4 * 2 ** 4        # 9 updates, a doubling after every 2nd
    result["grads"] = [[None if g is None else g / final_scale for g in gs] for gs in result["grads"]]
    assert_same(reference, result)
    assert trainer.grad_scaler.skipped_steps == 0


def test_resume_across_a_scale_change_restores_scale_counter_and_pending_gradients(tmp_path):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    first = make_scaler_trainer(cfg, crash_at=(1, 1), growth_interval=2)
    first.grad_scaler.skipped_steps = 0
    with pytest.raises(_Crash):
        toy.run_training(first)                        # 4 updates so far: the scale has doubled twice, then 1 pending batch
    state = R.load_checkpoint(next(tmp_path.glob("*/last.pt")))[0]
    assert state["grad_scale"] == 65536.0 * 4 == first.grad_scaler.get_scale()
    assert state["grad_scaler"]["scale"] == 65536.0 * 4 and state["grad_scaler_skipped_steps"] == 0
    state["grad_scaler_skipped_steps"] = 7             # pretend updates had been skipped: the counter must survive
    torch.save(state, next(tmp_path.glob("*/last.pt")))

    resumed = make_scaler_trainer(cfg, resume=R.find_resume_checkpoint("auto", cfg), growth_interval=2000)   # other defaults
    seen = {}
    orig = resumed.on_train_start

    def on_train_start(*args):
        out = orig(*args)
        seen["scale"], seen["interval"], seen["skipped"] = (resumed.grad_scaler.get_scale(), resumed.grad_scaler.get_growth_interval(),
                                                            resumed.grad_scaler.skipped_steps)
        return out

    resumed.on_train_start = on_train_start
    toy.run_training(resumed)
    assert seen == {"scale": 65536.0 * 4, "interval": 2, "skipped": 7}     # the saving run's scaler, not a fresh one
    true_grads = [g / state["grad_scale"] for comp in state["grads"].values() for g in comp.values()]
    for loaded, true in zip(resumed.loaded_grads, true_grads):
        assert torch.equal(loaded, true * seen["scale"])                    # pending gradients carry the restored scale

    # the same interrupted run continued to the end without a crash gives the same weights as the resumed one would
    # if the data order were reproducible; here: the uninterrupted fp16 run equals the plain one
    assert resumed.tracker.global_step == 3 * 8 and resumed.grad_scaler.get_scale() > 65536.0 * 4


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_repr_metrics_upcast_half_precision_activations(dtype):
    """Under autocast the hooks deliver half-precision tensors: pooling must happen in fp32 (a large common
    offset with a small per-sample signal is exactly what half-precision averaging destroys)."""
    from preventing_collapse import repr_metrics as RM
    g = torch.Generator().manual_seed(0)
    x = (50.0 + 0.5 * torch.randn(16, 8, 14, 14, generator=g))
    xh = x.to(dtype)
    assert RM.to_pooled_rows(xh).dtype == torch.float32 and RM.to_rows(xh).dtype == torch.float32
    assert torch.equal(RM.to_pooled_rows(xh), RM.to_pooled_rows(xh.float()))
    assert torch.equal(RM.to_rows(xh), RM.to_rows(xh.float()))
    true_std = x.flatten(2).mean(-1).std(0)                      # spread of the pooled vectors between samples
    err_fixed = ((RM.to_pooled_rows(xh).std(0) - true_std).abs() / true_std).max().item()
    err_half = ((xh.flatten(2).mean(-1).float().std(0) - true_std).abs() / true_std).max().item()   # before the fix
    assert err_fixed < 0.5 * err_half or err_half < 1e-3, (err_fixed, err_half)
    if dtype is torch.bfloat16:
        assert err_half > 0.5 and err_fixed < 0.5, (err_fixed, err_half)


# ---------------------------------------------------------------- reformulated depthwise conv == original

@pytest.mark.parametrize("C, T, H, W, k, group_width", [
    (4, 4, 9, 10, 7, 1),    # stage 0 of the 4-frame encoder: every kernel slice is used
    (6, 2, 8, 8, 7, 1),     # T=2: only three of the seven kernel slices ever meet data
    (4, 1, 8, 8, 7, 1),
    (3, 9, 6, 6, 7, 1),     # more frames than the kernel is deep
    (4, 3, 7, 7, 3, 1),
    (8, 4, 8, 8, 7, 2),     # zero-filled wider groups
    (8, 4, 8, 8, 7, 4),
    (6, 2, 8, 8, 7, 1000),  # one dense group
    (6, 4, 8, 8, 7, 4),     # 4 does not divide 6: falls back to the next divisor (3)
])
def test_conv2d_form_equals_depthwise_conv3d(C, T, H, W, k, group_width):
    torch.manual_seed(0)
    conv = nn.Conv3d(C, C, k, padding=k // 2, groups=C).double()
    fast = P.DepthwiseConv3dAs2d.from_conv(conv, group_width)
    assert C % fast.group_width == 0
    assert fast.weight is conv.weight and fast.bias is conv.bias
    x = torch.randn(2, C, T, H, W, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(2, C, T, H, W, dtype=torch.float64)  # random linear functional of the output

    y_ref, y_new = conv(x), fast(x)
    assert y_new.shape == y_ref.shape
    scale = y_ref.abs().max().item()
    assert (y_new - y_ref).abs().max().item() <= 1e-12 * max(scale, 1.0)

    g_ref = torch.autograd.grad((y_ref * probe).sum(), [x, conv.weight, conv.bias])
    g_new = torch.autograd.grad((y_new * probe).sum(), [x, fast.weight, fast.bias])
    for a, b in zip(g_ref, g_new):
        assert a.shape == b.shape
        assert (a - b).abs().max().item() <= 1e-11 * max(a.abs().max().item(), 1.0)


def test_conv2d_form_in_fp32_differs_only_by_round_off():
    torch.manual_seed(0)
    conv = nn.Conv3d(16, 16, 7, padding=3, groups=16)
    fast = P.DepthwiseConv3dAs2d.from_conv(conv)
    x = torch.randn(2, 16, 4, 24, 24)
    exact = nn.functional.conv3d(x.double(), conv.weight.double(), conv.bias.double(), padding=3, groups=16)
    err_native = (conv(x).double() - exact).abs().max().item()
    err_fast = (fast(x).double() - exact).abs().max().item()
    assert err_fast < 2e-6 * exact.abs().max().item() and err_fast < 10 * max(err_native, 1e-7)


def test_strict_function_matches_autograd_conv2d():
    """The custom autograd function used on CUDA (TF32 off in forward and backward) has the right derivatives."""
    torch.manual_seed(0)
    x = torch.randn(2, 6, 5, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(6, 2, 3, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(6, dtype=torch.float64, requires_grad=True)
    y = P._StrictGroupedConv2d.apply(x, w, b, (1, 1), 3)
    y_ref = nn.functional.conv2d(x, w, b, padding=1, groups=3)
    assert torch.allclose(y, y_ref, rtol=0, atol=1e-13)
    probe = torch.randn_like(y_ref)
    for a, c in zip(torch.autograd.grad((y * probe).sum(), [x, w, b]), torch.autograd.grad((y_ref * probe).sum(), [x, w, b])):
        assert torch.allclose(a, c, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(lambda x, w, b: P._StrictGroupedConv2d.apply(x, w, b, (1, 1), 3), (x, w, b), atol=1e-6)


def test_only_supported_depthwise_convs_are_swapped():
    assert P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 4, 7, padding=3, groups=4))
    assert not P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 8, 7, padding=3, groups=4))      # channel multiplier
    assert not P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 4, 7, padding=3))                # not depthwise
    assert not P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 4, 7, padding=3, groups=4, stride=2))
    assert not P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 4, 7, padding=2, groups=4))      # not 'same'
    assert not P.DepthwiseConv3dAs2d.supports(nn.Conv3d(4, 4, 2, padding="same", groups=4))
    encoder, predictor, _ = tiny_model()
    n_3d_blocks = sum(isinstance(m, ResidualBlock) and m.num_spatial_dims == 3 for m in encoder.modules())
    assert n_3d_blocks == 3
    assert P.swap_depthwise3d(encoder) == n_3d_blocks
    assert P.swap_depthwise3d(predictor) == 0            # the predictor is 2D
    assert P.swap_depthwise3d(encoder) == 0              # idempotent
    assert P.swap_depthwise3d(encoder, "native") == n_3d_blocks
    assert all(type(m) is not P.DepthwiseConv3dAs2d for m in encoder.modules())


@pytest.mark.parametrize("tier", ["safe", "fast", "channels_last"])
def test_model_preparation_draws_no_random_numbers(tier):
    """A seeded run must get the same data order and input noise under every tier: preparing the model
    (which constructs replacement modules) may not advance the global generator."""
    encoder, predictor, _ = tiny_model()
    torch.manual_seed(123)
    expected = torch.rand(5)
    torch.manual_seed(123)
    P.prepare_components([encoder, predictor], TIERS[tier])
    assert sum(isinstance(m, P.DepthwiseConv3dAs2d) for m in encoder.modules()) == 3
    assert torch.equal(torch.rand(5), expected)
    torch.manual_seed(123)
    P.swap_depthwise3d(encoder, "native")
    assert torch.equal(torch.rand(5), expected)


def test_swap_keeps_state_dict_parameters_and_optimizer():
    encoder, _, _ = tiny_model()
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    params_before = [id(p) for p in encoder.parameters()]
    names_before = [n for n, _ in encoder.named_parameters()]
    P.swap_depthwise3d(encoder)
    after = encoder.state_dict()
    assert list(after.keys()) == list(before.keys())
    assert all(after[k].shape == before[k].shape and torch.equal(after[k], before[k]) for k in before)
    assert [id(p) for p in encoder.parameters()] == params_before          # an existing optimizer keeps working
    assert [n for n, _ in encoder.named_parameters()] == names_before


def test_whole_model_loss_and_gradients_agree_between_reference_and_conv2d_form():
    batch = tiny_batch(dtype=torch.float64)
    encoder, predictor, loss_fn = tiny_model(dtype=torch.float64)
    loss_ref, grads_ref = loss_and_grads([encoder, predictor], loss_fn, batch)
    P.prepare_components([encoder, predictor], P.PerfSettings(depthwise3d="conv2d"))
    assert sum(isinstance(m, P.DepthwiseConv3dAs2d) for m in encoder.modules()) == 3
    loss_new, grads_new = loss_and_grads([encoder, predictor], loss_fn, batch)
    assert abs(loss_new - loss_ref) <= 1e-10 * abs(loss_ref)
    num = torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(grads_ref, grads_new)))
    den = torch.sqrt(sum((a ** 2).sum() for a in grads_ref))
    assert den > 0 and (num / den).item() < 1e-9


# ---------------------------------------------------------------- checkpoints across tiers

TIERS = {
    "reference": P.PerfSettings(),
    "safe": P.PerfSettings(depthwise3d="conv2d"),
    "fast": P.PerfSettings(depthwise3d="conv2d", depthwise3d_group_width=4, amp="bf16"),
    "channels_last": P.PerfSettings(depthwise3d="conv2d", channels_last=True),
}


@pytest.mark.parametrize("saved_under", list(TIERS))
@pytest.mark.parametrize("loaded_under", list(TIERS))
def test_state_dicts_are_interchangeable_between_tiers(saved_under, loaded_under, tmp_path):
    enc_a, pred_a, _ = tiny_model(seed=1)
    P.prepare_components([enc_a, pred_a], TIERS[saved_under])
    torch.save(enc_a.state_dict(), tmp_path / "ConvEncoder_0.pth")      # as Trainer writes it
    torch.save(pred_a.state_dict(), tmp_path / "ConvPredictor_0.pth")

    enc_b, pred_b, _ = tiny_model(seed=2)
    P.prepare_components([enc_b, pred_b], TIERS[loaded_under])
    enc_b.load_state_dict(torch.load(tmp_path / "ConvEncoder_0.pth"))    # strict: keys and shapes must match
    pred_b.load_state_dict(torch.load(tmp_path / "ConvPredictor_0.pth"))

    plain, _, _ = tiny_model(seed=3)                                     # an untouched upstream encoder
    plain.load_state_dict(torch.load(tmp_path / "ConvEncoder_0.pth"))
    x = tiny_batch()[0]
    with torch.no_grad():
        out_plain = plain(x)
        out_a = P.perf_forward(P.PerfSettings(channels_last=TIERS[saved_under].channels_last), enc_a, pred_a, x, x)[1]
        out_b = P.perf_forward(P.PerfSettings(channels_last=TIERS[loaded_under].channels_last), enc_b, pred_b, x, x)[1]
    scale = out_plain.abs().max().item()
    assert (out_a - out_plain).abs().max().item() < 1e-4 * scale        # fp32 round-off, not a different function
    assert (out_b - out_plain).abs().max().item() < 1e-4 * scale


class _Crash(Exception):
    pass


@pytest.mark.parametrize("resumed_under", ["reference", "wide_groups"])
def test_resume_checkpoint_from_one_tier_continues_under_another(tmp_path, resumed_under):
    """last.pt written with one perf section resumes under another: perf is not part of the experiment signature."""
    def make(cfg, resume=None, crash_at=None):
        class T(R.ResumableMixin, P.PerfMixin, toy.make_toy_trainer_class(current.Trainer)):
            def on_step_end(self, epoch, i):
                super().on_step_end(epoch, i)  # may write last.pt
                if crash_at == (epoch, i):
                    raise _Crash()
        t = T(cfg, resume=resume)
        t.tracker = RunTracker(None)
        t.perf = P.PerfSettings.from_cfg(cfg)
        return t

    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=3)
    cfg.perf = TIERS["safe"].to_dict()
    with pytest.raises(_Crash):
        toy.run_training(make(cfg, crash_at=(1, 4)))
    saved = R.load_checkpoint(next(tmp_path.glob("*/last.pt")))[0]
    assert saved["config"]["perf"]["depthwise3d"] == "conv2d" and saved["step_in_epoch"] is not None

    cfg2 = toy.toy_cfg(tmp_path, resume_save_every_steps=3)
    # (the toy batches have no 'context', so the second tier must not be one that reroutes the forward pass)
    other = {"reference": P.PerfSettings(), "wide_groups": P.PerfSettings(depthwise3d="conv2d", depthwise3d_group_width=4)}
    cfg2.perf = other[resumed_under].to_dict()
    assert cfg2.perf != cfg.perf and R.config_differences(saved["config"], cfg2) == []
    path = R.find_resume_checkpoint("auto", cfg2)          # the config check passes although perf differs
    trainer = make(cfg2, resume=path)
    toy.run_training(trainer)
    assert trainer.tracker.global_step == 3 * 8            # every batch of the three epochs ran exactly once


def test_bf16_forward_returns_fp32_for_the_loss():
    encoder, predictor, loss_fn = tiny_model()
    perf = TIERS["fast"]
    P.prepare_components([encoder, predictor], perf)
    try:
        pred, tgt = P.perf_forward(perf, encoder, predictor, *tiny_batch())
    except RuntimeError as e:  # a CPU build without bf16 kernels for some layer
        pytest.skip(f"bf16 autocast not available on this CPU build: {str(e)[:80]}")
    assert pred.dtype == tgt.dtype == torch.float32
    ref_enc, ref_pred, _ = tiny_model()
    with torch.no_grad():
        ref = ref_pred(ref_enc(tiny_batch()[0]))
    assert torch.isfinite(pred).all()
    assert (pred - ref).abs().max().item() < 0.05 * ref.abs().max().item()   # bf16: ~3 significant digits
    loss = loss_fn(pred.unsqueeze(2), tgt.unsqueeze(2))["loss"]
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
