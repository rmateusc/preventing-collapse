"""Opt-in speed settings for pretraining (`perf:` config section), measured on the DGX Spark (GB10).

Every flag is off by default; with all flags off nothing in this module touches the model, the
forward pass or the global torch settings, so training is bit-identical to upstream's loop
(`tests/test_perf.py`). The flags, and what each one does to the numbers (the measured sizes are in
docs/performance.md):

    perf:
      depthwise3d: native        # native | conv2d
      depthwise3d_group_width: 1 # with conv2d: original channels per cuDNN group (1 = plain grouped conv)
      amp: none                  # none | bf16 | fp16
      channels_last: false
      cudnn_benchmark: false
      cudnn_tf32: null           # null = leave torch's default (true) | true | false
      matmul_precision: null     # null = leave torch's default ("highest") | high | medium
      compile: false             # torch.compile of encoder / predictor forward
      amp_init_scale: null       # fp16 GradScaler: null = 65536 * accumulation steps / 4
      amp_growth_interval: 2000  # fp16 GradScaler: clean updates between doublings of the scale

  class (a) bit-identical to the reference:      all flags at their defaults
  class (b) equal up to fp32 round-off:          depthwise3d=conv2d with group_width=1 (fp32)
                                                 (cudnn_benchmark, channels_last: other kernels /
                                                 summation order at most)
  class (c) changes the arithmetic:              amp, cudnn_tf32, matmul_precision, group_width>1 in
                                                 fp32 (the conv then follows cudnn_tf32, i.e. TF32
                                                 by default) and compile (measured: its gradients
                                                 differ from eager mode by 3e-4 relative, the size
                                                 of a TF32 change, not of round-off)

`depthwise3d=conv2d` replaces how the 7x7x7 depthwise `nn.Conv3d` of `ResidualBlock` is computed,
not what it computes; parameters, state_dict keys and shapes stay those of the original module,
so checkpoints are interchangeable between all settings (see `DepthwiseConv3dAs2d`).

Mixed precision (`amp`) covers the encoder and predictor forward only. The loss is always
computed in fp32 on the upcast embeddings, because the VICReg variance / covariance terms sum
over many rows and are not safe in half precision. `fp16` uses a `torch.amp.GradScaler` without
editing upstream's loop (`scaled_gradient`, `install_grad_scaler`); its state is stored in `last.pt`.
"""
import contextlib
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import grad as nn_grad

AMP_DTYPES = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass
class PerfSettings:
    depthwise3d: str = "native"
    depthwise3d_group_width: int = 1
    amp: str = "none"
    channels_last: bool = False
    cudnn_benchmark: bool = False
    cudnn_tf32: bool | None = None
    matmul_precision: str | None = None
    compile: bool = False
    # fp16 GradScaler. null initial scale = 65536 * (gradient-accumulation steps) / 4, see `make_grad_scaler`.
    amp_init_scale: float | None = None
    amp_growth_interval: int = 2000

    def __post_init__(self):
        if self.depthwise3d not in ("native", "conv2d"):
            raise ValueError(f"perf.depthwise3d must be 'native' or 'conv2d', got {self.depthwise3d!r}")
        if self.amp not in AMP_DTYPES:
            raise ValueError(f"perf.amp must be one of {sorted(AMP_DTYPES)}, got {self.amp!r}")
        if self.matmul_precision not in (None, "highest", "high", "medium"):
            raise ValueError(f"perf.matmul_precision must be null, highest, high or medium, got {self.matmul_precision!r}")
        if int(self.depthwise3d_group_width) < 1:
            raise ValueError("perf.depthwise3d_group_width must be >= 1")
        self.depthwise3d_group_width = int(self.depthwise3d_group_width)

    @classmethod
    def from_cfg(cls, cfg):
        """Read the `perf:` section of an experiment config (missing section / keys = defaults)."""
        section = cfg.get("perf", None) if cfg is not None else None
        if section is None:
            return cls()
        section = dict(section)
        unknown = sorted(set(section) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"unknown perf.* keys {unknown}; known: {sorted(cls.__dataclass_fields__)}")
        return cls(**section)

    def to_dict(self):
        return asdict(self)

    @property
    def amp_dtype(self):
        return AMP_DTYPES[self.amp]

    @property
    def changes_model(self):
        return self.depthwise3d != "native" or self.channels_last or self.compile

    @property
    def changes_forward(self):
        """Whether the forward pass must go through `perf_forward` instead of upstream's `pred_fn`."""
        return self.amp != "none" or self.channels_last

    @property
    def is_reference(self):
        return self._without_scaler_options() == PerfSettings()._without_scaler_options()

    def _without_scaler_options(self):
        """The GradScaler options do nothing unless amp == "fp16"."""
        d = asdict(self)
        if self.amp != "fp16":
            d.pop("amp_init_scale"), d.pop("amp_growth_interval")
        return d

    @property
    def numerics_class(self):
        """'a' bit-identical, 'b' equal up to fp32 round-off, 'c' different arithmetic (see module docstring)."""
        if self.is_reference:
            return "a"
        changes_arithmetic = (
            self.amp != "none" or self.cudnn_tf32 is not None or self.compile
            or self.matmul_precision not in (None, "highest")
            or (self.depthwise3d == "conv2d" and self.depthwise3d_group_width > 1)
        )
        return "c" if changes_arithmetic else "b"


@contextlib.contextmanager
def _rng_untouched():
    """Constructing an nn.Module draws its initial weights from the global generator. The modules built
    here only wrap existing parameters, and a seeded run must see the same random stream (data order,
    input noise) whatever the perf settings are, so the generator state is put back afterwards."""
    state = torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_rng_state(state)


@contextlib.contextmanager
def _cudnn_tf32(allowed):
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = allowed
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


class _StrictGroupedConv2d(torch.autograd.Function):
    """Grouped conv2d whose forward AND backward run with cuDNN TF32 switched off.

    torch reads `cudnn.allow_tf32` when a convolution kernel runs, and the backward kernels run
    later, inside `loss.backward()`. Wrapping only the forward call would therefore leave the
    gradients in TF32 (about 1e-3 relative error on a GB10). The native depthwise kernel this
    replaces is plain fp32, so the replacement has to be too.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, padding, groups):
        ctx.padding, ctx.groups = padding, groups
        ctx.save_for_backward(x, weight)
        with _cudnn_tf32(False):
            return F.conv2d(x, weight, bias, padding=padding, groups=groups)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        grad_x = grad_w = grad_b = None
        with _cudnn_tf32(False):
            if ctx.needs_input_grad[0]:
                grad_x = nn_grad.conv2d_input(x.shape, weight, grad_out, padding=ctx.padding, groups=ctx.groups)
            if ctx.needs_input_grad[1]:
                grad_w = nn_grad.conv2d_weight(x, weight.shape, grad_out, padding=ctx.padding, groups=ctx.groups)
        if ctx.needs_input_grad[2]:
            grad_b = grad_out.sum(dim=(0, 2, 3))
        return grad_x, grad_w, grad_b, None, None


@torch.compiler.disable
def _strict_grouped_conv2d(x, weight, bias, padding, groups):
    # Never traced by torch.compile: tracing would inline the convolution calls and drop the
    # TF32 switch around them, silently turning the strict path into a TF32 one.
    return _StrictGroupedConv2d.apply(x, weight, bias, padding, groups)


class DepthwiseConv3dAs2d(nn.Conv3d):
    """A depthwise `nn.Conv3d` (stride 1, 'same' zero padding) evaluated as a grouped 2D convolution.

    Same parameters as the module it replaces (`weight` (C, 1, kt, kh, kw), `bias` (C,)): only
    `forward` differs. The time axis is folded into the channel axis, input (B, C, T, H, W) ->
    (B, C*T, H, W), and output frame t_out of channel c is the sum over input frames t_in of a 2D
    convolution with the kernel slice weight[c, 0, t_in - t_out + pad_t]:

        W2[c*T + t_out, t_in] = weight[c, 0, t_in - t_out + pad_t]   (0 where that index is outside the kernel)

    which is a conv2d with `groups=C`, T input and T output channels per group. The products are
    the ones the 3D convolution forms, minus those with zero padding along time; only the order of
    summation differs, so the result equals the original up to fp32 round-off. PyTorch sends a
    depthwise Conv3d on CUDA to its own `conv_depthwise3d` kernel, whose backward is slow; the
    grouped 2D form runs in cuDNN.

    group_width > 1 merges that many neighbouring channels into one cuDNN group and fills the
    cross-channel weights with zeros (exact zeros, so the mathematical result is unchanged). The
    denser convolution does more arithmetic but can use the tensor cores, which pays off under
    autocast. In fp32 it runs with torch's `cudnn.allow_tf32` setting (TF32 by default), which is
    not round-off equivalent.

    strict_fp32 (used when group_width == 1): outside autocast, run forward and backward with
    cuDNN TF32 off, see `_StrictGroupedConv2d`.
    """

    group_width = 1
    strict_fp32 = True

    @classmethod
    def supports(cls, conv):
        k, p = conv.kernel_size, conv.padding
        return (
            type(conv) in (nn.Conv3d, cls)
            and conv.groups == conv.in_channels == conv.out_channels
            and conv.stride == (1, 1, 1) and conv.dilation == (1, 1, 1)
            and conv.padding_mode == "zeros" and not isinstance(p, str)
            and all(ki == 2 * pi + 1 for ki, pi in zip(k, p))
        )

    @classmethod
    def from_conv(cls, conv, group_width=1):
        """Wrap `conv` without copying: the new module holds the same Parameter objects."""
        if not cls.supports(conv):
            raise ValueError(f"not a stride-1 'same' depthwise Conv3d: {conv}")
        with _rng_untouched():
            new = cls(conv.in_channels, conv.out_channels, conv.kernel_size, padding=conv.padding,
                      groups=conv.groups, bias=conv.bias is not None)
        new.weight, new.bias = conv.weight, conv.bias
        new.group_width = max(1, min(int(group_width), conv.in_channels))
        while conv.in_channels % new.group_width:  # largest divisor of C not above the request
            new.group_width -= 1
        new.strict_fp32 = new.group_width == 1
        new.train(conv.training)
        return new

    def weight_2d(self, T):
        """The (C*T, group_width*T, kh, kw) conv2d weight for clips of T frames."""
        C = self.in_channels
        kt, kh, kw = self.kernel_size
        frames = torch.arange(T, device=self.weight.device)
        tap = frames[None, :] - frames[:, None] + self.padding[0]            # [t_out, t_in] -> index into kt
        inside = (tap >= 0) & (tap < kt)
        w = self.weight[:, 0][:, tap.clamp(0, kt - 1)]                        # (C, T_out, T_in, kh, kw)
        w = w * inside[None, :, :, None, None].to(w.dtype)
        gw = self.group_width
        if gw > 1:
            # channel c sits at position c % gw inside its group: place its block there, zeros elsewhere
            slot = F.one_hot(torch.arange(C, device=w.device) % gw, gw).to(w.dtype)   # (C, gw)
            w = w[:, :, None] * slot[:, None, :, None, None, None]                    # (C, T_out, gw, T_in, kh, kw)
        return w.reshape(C * T, gw * T, kh, kw)

    def forward(self, x):
        B, C, T, H, W = x.shape
        weight = self.weight_2d(T)
        bias = None if self.bias is None else self.bias.repeat_interleave(T)
        x2 = x.reshape(B, C * T, H, W)
        padding, groups = tuple(self.padding[1:]), C // self.group_width
        if self.strict_fp32 and x2.is_cuda and not torch.is_autocast_enabled():
            y = _strict_grouped_conv2d(x2, weight, bias, padding, groups)
        else:
            y = F.conv2d(x2, weight, bias, padding=padding, groups=groups)
        return y.view(B, C, T, H, W)


def swap_depthwise3d(module, impl="conv2d", group_width=1):
    """Switch every supported depthwise Conv3d inside `module` to `impl` ('conv2d' or 'native'), in place.

    Only the way the layer is evaluated changes; parameters are shared with the replaced module,
    so `state_dict()` (keys, shapes, values) and any optimizer holding the parameters are unaffected.
    Returns the number of layers switched.
    """
    n = 0
    for parent in module.modules():
        for name, child in list(parent.named_children()):
            if impl == "conv2d" and isinstance(child, nn.Conv3d) and DepthwiseConv3dAs2d.supports(child):
                new = DepthwiseConv3dAs2d.from_conv(child, group_width)
                if isinstance(child, DepthwiseConv3dAs2d) and child.group_width == new.group_width:
                    continue  # already in the requested form
                setattr(parent, name, new)
                n += 1
            elif impl == "native" and isinstance(child, DepthwiseConv3dAs2d):
                with _rng_untouched():
                    plain = nn.Conv3d(child.in_channels, child.out_channels, child.kernel_size, padding=child.padding,
                                      groups=child.groups, bias=child.bias is not None)
                plain.weight, plain.bias = child.weight, child.bias
                plain.train(child.training)
                setattr(parent, name, plain)
                n += 1
    return n


def apply_global_settings(perf):
    """Set the process-wide torch switches a PerfSettings asks for. No-op for the defaults."""
    if perf.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    if perf.cudnn_tf32 is not None:
        torch.backends.cudnn.allow_tf32 = bool(perf.cudnn_tf32)
    if perf.matmul_precision is not None:
        torch.set_float32_matmul_precision(perf.matmul_precision)


def prepare_components(components, perf):
    """Apply the model-level settings to the already constructed (and device-placed) components, in place."""
    for component in components:
        if perf.depthwise3d == "conv2d":
            swap_depthwise3d(component, "conv2d", perf.depthwise3d_group_width)
        if perf.channels_last:
            # per layer: Module.to(memory_format=...) on the whole model fails when 4D and 5D weights are mixed
            for m in component.modules():
                if isinstance(m, nn.Conv3d) and not isinstance(m, DepthwiseConv3dAs2d):
                    m.to(memory_format=torch.channels_last_3d)
                elif isinstance(m, nn.Conv2d):
                    m.to(memory_format=torch.channels_last)
        if perf.compile:
            # Compile the forward function, not the module: forward hooks (the tracker's embedding
            # capture) stay outside the compiled region, and class name / state_dict keys stay as they are.
            component.forward = torch.compile(component.forward)
    return components


def _to_channels_last(x):
    if x.dim() == 5:
        return x.contiguous(memory_format=torch.channels_last_3d)
    if x.dim() == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x


def perf_forward(perf, encoder, predictor, context, target, return_context=False):
    """encoder(context), encoder(target), predictor(.) under the forward-affecting settings.

    Same call order as `JepaTrainer.pred_fn` (the tracker's embedding hooks rely on it). Returns
    (pred, tgt_embed) in fp32, ready for the loss; with `return_context` also ctx_embed (fp32), for
    losses that need it (Slow SVReg).
    """
    if perf.channels_last:
        context, target = _to_channels_last(context), _to_channels_last(target)
    dtype = perf.amp_dtype
    with torch.autocast(device_type=context.device.type, dtype=dtype, enabled=dtype is not None):
        ctx_embed = encoder(context)
        tgt_embed = encoder(target)
        pred = predictor(ctx_embed)
    if return_context:
        return pred.float(), tgt_embed.float(), ctx_embed.float()
    return pred.float(), tgt_embed.float()


def scaled_gradient(loss, scaler):
    """A tensor with the VALUE of `loss` whose gradient is `scaler.get_scale()` times the gradient of `loss`.

    Upstream's loop calls `(loss_dict['loss'] / accum).backward()` itself and also logs that entry.
    Handing it this tensor gives the GradScaler-scaled backward pass fp16 needs without touching the
    loop and without changing the logged loss (scale * loss - (scale * loss).detach() is exactly 0).
    """
    scaled = scaler.scale(loss)
    return loss.detach() + (scaled - scaled.detach())


def make_grad_scaler(perf, accum_steps, device_type):
    """The GradScaler for fp16 training with upstream's loop.

    Upstream divides the loss by the number of accumulation steps before `backward()`, so with torch's
    default scale (65536) the half-precision backward pass of a micro-batch effectively runs at
    65536 / 32 = 2048, and many activation gradients in the residual branches underflow to exactly zero
    (73 % in a stage-0 layer of a collapsed model). Making up for the whole division (65536 * accum)
    overflows at initialisation, where gradients are largest (measured: non-finite parameter gradients on
    every batch, and one skipped update in a real run). The default is therefore 65536 * accum / 4: two
    doublings below the scale that overflowed at initialisation, eight times torch's default.
    The growth interval stays at torch's default (2000 clean updates, `amp_growth_interval`), which is longer
    than a 30-epoch run here (about 1500 updates): the scale stays at its start value unless an overflow
    halves it. Inf / nan gradients skip that update (the whole accumulation window) and halve the scale,
    as usual: perf/grad_scale and perf/grad_scaler_skipped_steps show it.
    Measured on real batches, the size and direction of the fp16 gradient error do NOT depend on the scale
    in the range 65536 ... 65536 * accum (docs/performance.md, "Mixed precision"): the scale is about headroom, not accuracy.
    """
    init_scale = float(perf.amp_init_scale) if perf.amp_init_scale is not None else 65536.0 * max(1, int(accum_steps)) / 4.0
    scaler = torch.amp.GradScaler(device_type, init_scale=init_scale, growth_interval=int(perf.amp_growth_interval))
    scaler.skipped_steps = 0
    return scaler


def install_grad_scaler(optimizer, scaler):
    """Make `optimizer.step()` the GradScaler sequence: unscale, step (skipped on inf / nan), update.

    Upstream's loop calls `optimizer.step()` once per accumulation window, so the scale is updated
    once per optimizer update and is constant while a window accumulates. Gradients are unscaled
    before the real step runs, so step pre-hooks (the tracker's gradient norm) see true gradients.
    """
    scaler.skipped_steps = getattr(scaler, "skipped_steps", 0)

    def step(*args, **kwargs):
        scale_before = scaler.get_scale()
        scaler.unscale_(optimizer)
        del optimizer.step                  # uncover the class method for scaler.step
        try:
            out = scaler.step(optimizer, *args, **kwargs)
        finally:
            optimizer.step = step
        scaler.update()
        if scaler.get_scale() < scale_before:   # inf / nan gradients: the update was skipped and the scale halved
            scaler.skipped_steps += 1
        return out

    optimizer.step = step
    return optimizer


class PerfMixin:
    """Mix in before a `JepaTrainer`: applies the `perf:` section. With the defaults every method defers to upstream."""

    perf = PerfSettings()
    grad_scaler = None   # torch.amp.GradScaler when perf.amp == "fp16"; read by ResumableMixin for last.pt

    def get_model_components(self):
        self.perf = PerfSettings.from_cfg(self.cfg)
        apply_global_settings(self.perf)
        components, loss_fn = super().get_model_components()
        if self.perf.changes_model:
            prepare_components(components, self.perf)
        if self.perf.amp == "fp16":
            device = next(components[0].parameters()).device
            self.grad_scaler = make_grad_scaler(self.perf, self.set_up_gradient_accumulation(), device.type)
        if not self.perf.is_reference:
            print(f"perf settings (numerics class {self.perf.numerics_class}): {self.perf.to_dict()}", flush=True)
        return components, loss_fn

    def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        start_epoch = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        if self.grad_scaler is not None:
            install_grad_scaler(optimizer, self.grad_scaler)
        # the `perf` section itself is part of the logged experiment config; add the derived class
        self.tracker.update_config({"perf_numerics_class": self.perf.numerics_class})
        if self.grad_scaler is not None:
            info = {"scale_at_start": self.grad_scaler.get_scale(), "growth_interval": self.grad_scaler.get_growth_interval(),
                    "accum_steps": grad_accum_steps, "skipped_steps_at_start": getattr(self.grad_scaler, "skipped_steps", 0)}
            print(f"fp16 GradScaler: {info}", flush=True)
            self.tracker.update_config({"perf_grad_scaler": info})
        return start_epoch

    def on_epoch_end(self, epoch):
        if self.grad_scaler is not None:    # a falling scale / skipped updates mean fp16 overflow: visible in the run
            from .tracking import STEP_KEY
            self.tracker.log({"perf/grad_scale": self.grad_scaler.get_scale(),
                              "perf/grad_scaler_skipped_steps": getattr(self.grad_scaler, "skipped_steps", 0),
                              STEP_KEY: self.tracker.global_step})
        super().on_epoch_end(epoch)

    def scale_loss_for_backward(self, loss_dict):
        """fp16 only: give upstream's `loss.backward()` scaled gradients (see `scaled_gradient`)."""
        if self.grad_scaler is not None and loss_dict["loss"].requires_grad:
            loss_dict["loss"] = scaled_gradient(loss_dict["loss"], self.grad_scaler)
        return loss_dict

    def pred_fn(self, batch, model_components, loss_fn):
        if not self.perf.changes_forward:
            return super().pred_fn(batch, model_components, loss_fn)
        encoder, predictor = model_components
        extra = {}
        if getattr(loss_fn, "uses_context", False):   # [local] Slow SVReg, as in JepaTrainer.pred_fn
            pred, tgt_embed, extra["context"] = perf_forward(self.perf, encoder, predictor, batch["context"],
                                                             batch["target"], return_context=True)
        else:
            pred, tgt_embed = perf_forward(self.perf, encoder, predictor, batch["context"], batch["target"])
        if len(pred.shape) < 5:  # as in JepaTrainer.pred_fn
            extra = {k: v.unsqueeze(2) for k, v in extra.items()}
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2), **extra)
        else:
            loss_dict = loss_fn(pred, tgt_embed, **extra)
        return pred, self.scale_loss_for_backward(loss_dict)
