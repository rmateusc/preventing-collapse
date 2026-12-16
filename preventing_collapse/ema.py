"""Moving-average target encoder for criteria that ask for one (BYOL; `loss_fn.needs_ema_target`).

Upstream's JEPA encodes context and target with the same encoder and lets gradients flow through
both. With this mixin the target is encoded by a copy of the encoder whose weights are an
exponential moving average of the online encoder's, and no gradient reaches it:

    xi <- tau * xi + (1 - tau) * theta          after every optimizer update

    tau = 1 - (1 - ema_base) * (cos(pi * k / K) + 1) / 2      ("cosine": ema_base at k = 0, 1 at k = K)

The copy is registered as `predictor.target_encoder`. That one choice makes the rest of the code
work unchanged: it is saved with the predictor (weight files and last.pt, so a resumed run gets its
target back), moved and converted with it, and never touched by the optimizer (it has no gradients).
The files the probe reads, ConvEncoder_<epoch>.pth, are the online encoder, as in BYOL.

For every other loss each method defers to the next class: the training computation is unchanged.
"""
import copy
import math

import torch


class EmaTargetMixin:
    """Mix in before `PerfMixin`: `class T(ResumableMixin, EmaTargetMixin, PerfMixin, JepaTrainer)`."""

    _ema = None  # {"online", "target", "base", "schedule", "accum"} once a loss asks for it

    def get_model_components(self):
        components, loss_fn = super().get_model_components()
        if getattr(loss_fn, "needs_ema_target", False):
            encoder, predictor = components
            if getattr(self, "perf", None) is not None and self.perf.compile:
                raise ValueError("an EMA target encoder is not supported with perf.compile (the compiled "
                                 "forward is bound to the online encoder); use perf=gb10_safe")
            target = copy.deepcopy(encoder)
            target.requires_grad_(False)
            predictor.target_encoder = target  # registered submodule: see the module docstring
            self._ema = {"online": encoder, "target": target, "base": loss_fn.ema_base,
                         "schedule": loss_fn.ema_schedule, "accum": self.set_up_gradient_accumulation()}
            print(f"EMA target encoder: base {loss_fn.ema_base}, schedule {loss_fn.ema_schedule}", flush=True)
        return components, loss_fn

    def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        start_epoch = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        if self._ema is not None:
            self._ema["total"] = max(1, math.ceil(self.train_cfg.num_epochs * len(self.train_loader) / grad_accum_steps))
            self._ema["updates"] = 0 if lr_scheduler is None else int(lr_scheduler.idx)  # continues after a resume
            # the tracker names encoder outputs ctx / tgt by call order: the target encoder is the second call
            probe = getattr(self.tracker, "_probe", None)
            if probe is not None:
                self._ema["target"].register_forward_hook(probe._encoder_hook)
        return start_epoch

    def ema_rate(self):
        e = self._ema
        if e["schedule"] == "constant":
            return e["base"]
        progress = min(1.0, e["updates"] / e["total"])
        return 1 - (1 - e["base"]) * (math.cos(math.pi * progress) + 1) / 2

    @torch.no_grad()
    def ema_update(self):
        e = self._ema
        tau = self.ema_rate()
        online = dict(e["online"].named_parameters())
        for name, p in e["target"].named_parameters():
            p.mul_(tau).add_(online[name].detach(), alpha=1 - tau)
        online_buffers = dict(e["online"].named_buffers())
        for name, b in e["target"].named_buffers():  # normalisation statistics are copied, not averaged
            b.copy_(online_buffers[name])
        e["updates"] += 1
        return tau

    def on_step_end(self, epoch, i):
        # upstream steps the optimizer when i % grad_accum_steps == 0 (physics_jepa/train.py)
        if self._ema is not None and i % self._ema["accum"] == 0:
            self._ema["last_rate"] = self.ema_update()
        super().on_step_end(epoch, i)

    def pred_fn(self, batch, model_components, loss_fn):
        if self._ema is None:
            return super().pred_fn(batch, model_components, loss_fn)
        encoder, predictor = model_components
        target_encoder = self._ema["target"]
        target_encoder.train(encoder.training)
        dtype = self.perf.amp_dtype
        device_type = batch["context"].device.type
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=dtype is not None):
            ctx_embed = encoder(batch["context"])
            with torch.no_grad():
                tgt_embed = target_encoder(batch["target"])
            pred = predictor(ctx_embed)
        pred, tgt_embed = pred.float(), tgt_embed.float()
        if len(pred.shape) < 5:  # as in JepaTrainer.pred_fn
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)
        if "last_rate" in self._ema:
            loss_dict["ema_rate"] = pred.new_tensor(self._ema["last_rate"])
        return pred, self.scale_loss_for_backward(loss_dict)
