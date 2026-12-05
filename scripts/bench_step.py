#!/usr/bin/env python
"""Benchmark one pretraining step (forward + backward + optimizer) for `perf:` variants.

Builds the real encoder / predictor / loss from an experiment config, feeds synthetic batches of
the real shape (or real batches with --real-batches), and reports seconds per step and per sample
after a warm-up, with `torch.cuda.synchronize()` around the timed region. GPU clock / power /
utilisation (nvidia-smi) and the hottest CPU thermal zone are sampled during the timed region.

Run it under the thermal guard (it is a GPU job):

    scripts/thermal_guard.sh --log logs/guard_bench.log -- .venv/bin/python scripts/bench_step.py time
    ... scripts/bench_step.py time --variants reference safe fast --batch-sizes 8 16 32
    ... scripts/bench_step.py trace --variants reference reference safe fast --steps 60
    ... scripts/bench_step.py profile --variants reference safe
    ... scripts/bench_step.py parts            # loss, optimizer step and tracker hooks on their own

Modes
  time     s/step, samples/s, GPU clock / power, peak CUDA memory, peak CPU-zone temperature
           (--forward-only: a validation step instead of a training step)
  trace    numerics: seeded training of N optimizer steps per variant on the same inputs; compares the
           loss trace and the final weights with the FIRST variant listed (list `reference` twice to
           see the run-to-run noise of the reference itself; --perturb shows how far a run drifts
           from a tiny change of the initial weights alone)
  onestep  numerics without chaotic amplification: loss and gradient of one identical step
  profile  torch.profiler table of one step
  parts    cost of the loss function, the optimizer step and the tracker hooks

`safe` is configs/perf/gb10_safe.yaml; `fast+compile` is configs/perf/gb10_fast.yaml and `fast` the same
without torch.compile (kept apart because compilation takes 1-2 minutes per variant).
A variant is a name from VARIANTS below or an inline spec `name:key=value,key=value` with the keys of
`preventing_collapse.perf.PerfSettings`, e.g. `mine:depthwise3d=conv2d,amp=bf16`.
Results are appended as JSON lines to --out (default logs/bench_step.jsonl).
"""
import argparse
import glob
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from physics_jepa.model import get_model_and_loss_cnn  # noqa: E402
from physics_jepa.utils.hydra import compose  # noqa: E402
from preventing_collapse.perf import PerfSettings, apply_global_settings, perf_forward, prepare_components  # noqa: E402

SAFE = dict(depthwise3d="conv2d")                                          # configs/perf/gb10_safe.yaml
FAST = dict(depthwise3d="conv2d", depthwise3d_group_width=4, amp="bf16")   # configs/perf/gb10_fast.yaml without compile
VARIANTS = {
    "reference": {},
    "cudnn_benchmark": dict(cudnn_benchmark=True),
    "channels_last": dict(channels_last=True),
    "tf32_matmul_high": dict(matmul_precision="high"),
    "cudnn_tf32_off": dict(cudnn_tf32=False),
    "bf16": dict(amp="bf16"),
    "fp16": dict(amp="fp16"),
    "compile": dict(compile=True),
    "dw2d": SAFE,                                             # = safe tier
    "dw2d_gw2": dict(depthwise3d="conv2d", depthwise3d_group_width=2),
    "dw2d_gw4": dict(depthwise3d="conv2d", depthwise3d_group_width=4),
    "dw2d_gwall": dict(depthwise3d="conv2d", depthwise3d_group_width=1024),
    "dw2d+channels_last": dict(**SAFE, channels_last=True),
    "dw2d+cudnn_benchmark": dict(**SAFE, cudnn_benchmark=True),
    "dw2d+matmul_high": dict(**SAFE, matmul_precision="high"),
    "dw2d+compile": dict(**SAFE, compile=True),
    "dw2d+bf16": dict(**SAFE, amp="bf16"),
    "dw2d+fp16": dict(**SAFE, amp="fp16"),
    "dw2d_gw2+bf16": dict(depthwise3d="conv2d", depthwise3d_group_width=2, amp="bf16"),
    "dw2d_gw4+bf16": FAST,                                    # = fast tier without torch.compile
    "dw2d_gw8+bf16": dict(depthwise3d="conv2d", depthwise3d_group_width=8, amp="bf16"),
    "dw2d_gwall+bf16": dict(depthwise3d="conv2d", depthwise3d_group_width=1024, amp="bf16"),
    "dw2d_gw4+fp16": dict(depthwise3d="conv2d", depthwise3d_group_width=4, amp="fp16"),
    "dw2d_gw4+bf16+channels_last": dict(**FAST, channels_last=True),
    "dw2d_gw4+bf16+compile": dict(**FAST, compile=True),
    "dw2d_gw4+bf16+matmul_high": dict(**FAST, matmul_precision="high"),
    "safe": SAFE,
    "fast": FAST,
    "safe+compile": dict(**SAFE, compile=True),
    "fast+compile": dict(**FAST, compile=True),               # = fast tier (configs/perf/gb10_fast.yaml)
}


def parse_variant(spec):
    if ":" not in spec:
        if spec not in VARIANTS:
            raise SystemExit(f"unknown variant {spec!r}; known: {', '.join(VARIANTS)}")
        return spec, PerfSettings(**VARIANTS[spec])
    name, body = spec.split(":", 1)
    kwargs = {}
    for item in filter(None, body.split(",")):
        key, value = item.split("=", 1)
        low = value.lower()
        kwargs[key] = (True if low == "true" else False if low == "false" else None if low in ("null", "none") and key != "amp"
                       else int(value) if value.lstrip("-").isdigit() else value)
    return name, PerfSettings(**kwargs)


def reset_global_settings():
    """Back to torch's defaults, so that variants run in one process do not leak into each other."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")


class Sampler:
    """Samples nvidia-smi (clock, power, utilisation) and the hottest CPU zone in a background thread."""

    def __init__(self, interval=1.0):
        self.interval, self.rows, self.temps = interval, [], []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    @staticmethod
    def cpu_zone_c():
        temps = []
        for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                temps.append(int(Path(path).read_text()) / 1000)
            except (OSError, ValueError):
                pass
        return max(temps) if temps else None

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,utilization.gpu,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                self.rows.append([float(v) for v in out.strip().split(",")])
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            t = self.cpu_zone_c()
            if t is not None:
                self.temps.append(t)
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def summary(self):
        def med(i):
            vals = sorted(r[i] for r in self.rows)
            return vals[len(vals) // 2] if vals else None
        return {
            "gpu_clock_mhz": med(0), "gpu_clock_max_mhz": max((r[0] for r in self.rows), default=None),
            "gpu_power_w": med(1), "gpu_power_max_w": max((r[1] for r in self.rows), default=None),
            "gpu_util_pct": med(2), "gpu_temp_max_c": max((r[3] for r in self.rows), default=None),
            "cpu_zone_peak_c": max(self.temps, default=None),
        }


def build(cfg, perf, device, seed=0):
    """Model, loss and optimizer as `Trainer.get_model_components` / `Trainer.train` build them."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    reset_global_settings()
    apply_global_settings(perf)
    encoder, predictor, loss_fn = get_model_and_loss_cnn(
        cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans,
        sim_coeff=cfg.train.sim_coeff, std_coeff=cfg.train.std_coeff, cov_coeff=cfg.train.cov_coeff)
    components = [encoder.to(device), predictor.to(device)]
    prepare_components(components, perf)
    optimizer = torch.optim.AdamW([p for c in components for p in c.parameters()], lr=cfg.train.lr,
                                  weight_decay=cfg.train.get("weight_decay", 0.05), betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda") if perf.amp == "fp16" else None
    return components, loss_fn, optimizer, scaler


def synthetic_batches(cfg, batch_size, n, device, seed=1234):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shape = (batch_size, cfg.dataset.num_chans, cfg.dataset.num_frames, cfg.dataset.resolution, cfg.dataset.resolution)
    return [(torch.randn(shape, generator=g).to(device), torch.randn(shape, generator=g).to(device)) for _ in range(n)]


def real_batches(cfg, batch_size, n, device, seed=1234):
    """The first n batches of the real training loader (same dataset arguments as pretraining)."""
    import os
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env", override=False)
    from physics_jepa.data import get_train_dataloader_from_cfg
    cfg = cfg.copy()
    cfg.train.batch_size = batch_size
    torch.manual_seed(seed)
    assert os.environ.get("THE_WELL_DATA_DIR"), "THE_WELL_DATA_DIR is not set (.env)"
    loader = get_train_dataloader_from_cfg(cfg, rank=0, world_size=1)
    out = []
    for batch in loader:
        out.append((batch["context"].to(device), batch["target"].to(device)))
        if len(out) >= n:
            break
    del loader
    return out


def forward_loss(perf, components, loss_fn, context, target):
    """What `JepaTrainer.pred_fn` (reference) / `PerfMixin.pred_fn` (otherwise) compute."""
    encoder, predictor = components
    if perf.changes_forward:
        pred, tgt_embed = perf_forward(perf, encoder, predictor, context, target)
    else:
        ctx_embed = encoder(context)
        tgt_embed = encoder(target)
        pred = predictor(ctx_embed)
    return loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2)) if pred.dim() < 5 else loss_fn(pred, tgt_embed)


def train_step(perf, components, loss_fn, optimizer, scaler, batch, accum=1, do_update=True):
    loss_dict = forward_loss(perf, components, loss_fn, *batch)
    loss = loss_dict["loss"] / accum
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
    if do_update:
        if scaler is None:
            optimizer.step()
        else:
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return loss_dict


def cmd_time(args, cfg, device):
    rows = []
    for batch_size in args.batch_sizes:
        batches = (real_batches if args.real_batches else synthetic_batches)(cfg, batch_size, args.num_batches, device)
        accum = max(1, cfg.train.get("target_global_batch_size", 256) // batch_size) if args.accumulate else 1
        for spec in args.variants:
            name, perf = parse_variant(spec)
            row = {"mode": "time_forward_only" if args.forward_only else "time", "variant": name, "perf": perf.to_dict(), "class": perf.numerics_class,
                   "batch_size": batch_size, "accum": accum, "data": "real" if args.real_batches else "synthetic"}
            try:
                t_build = time.perf_counter()
                components, loss_fn, optimizer, scaler = build(cfg, perf, device)
                torch.cuda.reset_peak_memory_stats()
                if args.forward_only:   # what a validation step does: eval mode, no_grad, forward + loss
                    for c in components:
                        c.eval()

                    def one_step(batch, do_update=True):
                        with torch.no_grad():
                            return forward_loss(perf, components, loss_fn, *batch)
                else:
                    def one_step(batch, do_update=True):
                        return train_step(perf, components, loss_fn, optimizer, scaler, batch, accum, do_update)
                t0 = time.perf_counter()
                one_step(batches[0])
                torch.cuda.synchronize()
                row["first_step_s"] = time.perf_counter() - t0   # includes cuDNN autotune / compilation
                for i in range(1, args.warmup):
                    one_step(batches[i % len(batches)])
                torch.cuda.synchronize()
                with Sampler() as sampler:
                    t0 = time.perf_counter()
                    n = 0
                    while n < args.steps or time.perf_counter() - t0 < args.min_seconds:
                        one_step(batches[n % len(batches)], do_update=(n % accum == 0))
                        n += 1
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                row.update(steps=n, s_per_step=dt / n, s_per_sample=dt / n / batch_size, samples_per_s=n * batch_size / dt,
                           peak_mem_gb=torch.cuda.max_memory_allocated() / 1024**3,
                           total_s=time.perf_counter() - t_build, **sampler.summary())
                print(f"{name:32s} b={batch_size:<3d} {row['s_per_step']:7.3f} s/step  {row['samples_per_s']:7.2f} samples/s  "
                      f"first {row['first_step_s']:6.2f} s  mem {row['peak_mem_gb']:5.1f} GB  clock {row['gpu_clock_mhz']} MHz  "
                      f"{row['gpu_power_w']} W  util {row['gpu_util_pct']} %  cpu {row['cpu_zone_peak_c']} C  class {row['class']}", flush=True)
            except Exception as e:  # e.g. out of memory, unsupported compile
                row["error"] = f"{type(e).__name__}: {str(e)[:500]}"
                print(f"{name:32s} b={batch_size:<3d} FAILED {row['error']}", flush=True)
            rows.append(row)
            del_all_cuda()
    return rows


def del_all_cuda():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def flat_weights(components):
    return torch.cat([p.detach().double().flatten() for c in components for p in c.parameters()])


def cmd_trace(args, cfg, device):
    """Seeded training on identical inputs; every variant is compared with the first one."""
    batch_size = args.batch_sizes[0]
    batches = (real_batches if args.real_batches else synthetic_batches)(cfg, batch_size, args.num_batches, device)
    perturb = {k: float(v) for k, v in (item.split("=", 1) for item in args.perturb)}
    rows, ref = [], None
    for spec in args.variants:
        name, perf = parse_variant(spec)
        components, loss_fn, optimizer, scaler = build(cfg, perf, device, seed=args.seed)
        w0 = flat_weights(components)
        if name in perturb:  # calibration: how far does a run drift from a tiny change of the initial weights alone?
            g = torch.Generator(device="cpu").manual_seed(args.seed + 2)
            with torch.no_grad():
                for c in components:
                    for p in c.parameters():
                        p.mul_(1 + perturb[name] * torch.randn(p.shape, generator=g).to(p.device))
        torch.manual_seed(args.seed + 1)  # the loss shuffles rows with the global generator
        trace = {}
        for step in range(args.steps):
            for k in range(args.accum):
                loss_dict = train_step(perf, components, loss_fn, optimizer, scaler,
                                       batches[(step * args.accum + k) % len(batches)], args.accum, do_update=(k == args.accum - 1))
                for key, value in loss_dict.items():
                    trace.setdefault(key, []).append(value.item())
        result = {"trace": {k: torch.tensor(v, dtype=torch.float64) for k, v in trace.items()}, "w": flat_weights(components)}
        row = {"mode": "trace", "variant": name, "perf": perf.to_dict(), "class": perf.numerics_class, "batch_size": batch_size,
               "initial_weight_perturbation_rel": perturb.get(name),
               "optimizer_steps": args.steps, "accum": args.accum, "data": "real" if args.real_batches else "synthetic",
               "loss_first": trace["loss"][0], "loss_last": trace["loss"][-1],
               "weights_moved_rel": ((result["w"] - w0).norm() / w0.norm()).item()}
        if ref is None:
            ref = result
            print(f"{name:28s} (comparison base)  loss {trace['loss'][0]:.6f} -> {trace['loss'][-1]:.6f}, "
                  f"weights moved by {row['weights_moved_rel']:.3e} (relative L2)", flush=True)
        else:
            rel = {k: ((result["trace"][k] - ref["trace"][k]).abs() / ref["trace"][k].abs().clamp_min(1e-12)) for k in ref["trace"]}
            n1 = min(len(rel["loss"]), args.accum)  # micro-steps before the first update: identical weights
            dw = result["w"] - ref["w"]
            row.update(
                loss_rel_diff_first=rel["loss"][0].item(),
                loss_rel_diff_before_first_update_max=rel["loss"][:n1].max().item(),
                loss_rel_diff_max=rel["loss"].max().item(), loss_rel_diff_mean=rel["loss"].mean().item(),
                loss_rel_diff_last=rel["loss"][-1].item(),
                components_rel_diff_max={k: v.max().item() for k, v in rel.items()},
                final_weights_rel_l2=(dw.norm() / ref["w"].norm()).item(),
                final_weights_rel_to_update=(dw.norm() / (ref["w"] - w0).norm()).item(),
                final_weights_max_abs=dw.abs().max().item(),
            )
            print(f"{name:28s} loss rel diff: step0 {row['loss_rel_diff_first']:.2e}  max {row['loss_rel_diff_max']:.2e}  "
                  f"mean {row['loss_rel_diff_mean']:.2e}  last {row['loss_rel_diff_last']:.2e} | final weights: rel L2 "
                  f"{row['final_weights_rel_l2']:.2e}, relative to the update {row['final_weights_rel_to_update']:.2e}, "
                  f"max abs {row['final_weights_max_abs']:.2e} | class {row['class']}", flush=True)
        rows.append(row)
        del components, optimizer
        del_all_cuda()
    return rows


def cmd_onestep(args, cfg, device):
    """Loss and gradient of one step from identical weights and inputs, relative to the first variant."""
    batch_size = args.batch_sizes[0]
    batches = (real_batches if args.real_batches else synthetic_batches)(cfg, batch_size, 1, device)
    rows, ref = [], None
    for spec in args.variants:
        name, perf = parse_variant(spec)
        components, loss_fn, optimizer, scaler = build(cfg, perf, device, seed=args.seed)
        if args.checkpoint:  # trained weights are a harder test than the initialisation (layer scale 1e-6)
            state = torch.load(args.checkpoint, map_location=device, weights_only=False)["components"]
            for c in components:
                c.load_state_dict(state[c.__class__.__name__])
        torch.manual_seed(args.seed + 1)
        loss_dict = forward_loss(perf, components, loss_fn, *batches[0])
        loss_dict["loss"].backward()
        grad = torch.cat([p.grad.detach().double().flatten() for c in components for p in c.parameters()])
        result = {"loss": {k: v.item() for k, v in loss_dict.items()}, "grad": grad}
        row = {"mode": "onestep", "variant": name, "perf": perf.to_dict(), "class": perf.numerics_class,
               "batch_size": batch_size, "checkpoint": args.checkpoint, "loss": result["loss"]}
        if ref is None:
            ref = result
            print(f"{name:28s} (comparison base) loss {result['loss']['loss']:.8f} |grad| {grad.norm().item():.4e}", flush=True)
        else:
            row.update(
                loss_rel_diff={k: abs(v - ref["loss"][k]) / max(abs(ref["loss"][k]), 1e-12) for k, v in result["loss"].items()},
                grad_rel_l2=((grad - ref["grad"]).norm() / ref["grad"].norm()).item(),
                grad_cosine=torch.nn.functional.cosine_similarity(grad, ref["grad"], dim=0).item(),
            )
            print(f"{name:28s} loss rel diff {row['loss_rel_diff']['loss']:.2e}  grad rel L2 diff {row['grad_rel_l2']:.2e}  "
                  f"1-cos {1 - row['grad_cosine']:.2e} | class {row['class']}", flush=True)
        rows.append(row)
        del components, optimizer
        del_all_cuda()
    return rows


def cmd_profile(args, cfg, device):
    from torch.profiler import ProfilerActivity, profile
    batch_size = args.batch_sizes[0]
    batches = synthetic_batches(cfg, batch_size, 2, device)
    for spec in args.variants:
        name, perf = parse_variant(spec)
        components, loss_fn, optimizer, scaler = build(cfg, perf, device)
        for i in range(2):
            train_step(perf, components, loss_fn, optimizer, scaler, batches[i])
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for i in range(args.steps):
                train_step(perf, components, loss_fn, optimizer, scaler, batches[i % 2])
            torch.cuda.synchronize()
        print(f"\n===== {name}: {perf.to_dict()} ({args.steps} step(s), batch {batch_size}) =====")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=args.rows, max_name_column_width=60))
        del components, optimizer
        del_all_cuda()
    return []


def cmd_parts(args, cfg, device):
    """Loss function, optimizer step and tracker hooks, each timed on its own (reference settings)."""
    from preventing_collapse.tracking import EmbeddingProbe, RunTracker
    batch_size = args.batch_sizes[0]
    perf = PerfSettings()
    components, loss_fn, optimizer, _ = build(cfg, perf, device)
    batch = synthetic_batches(cfg, batch_size, 1, device)[0]

    def timed(fn, n):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n

    with torch.no_grad():
        emb = components[0](batch[0])
    pred, tgt = emb.clone().requires_grad_(), torch.randn_like(emb)

    def loss_only():
        loss_fn(pred.unsqueeze(2), tgt.unsqueeze(2))["loss"].backward()

    row = {"mode": "parts", "batch_size": batch_size, "embedding_shape": list(emb.shape)}
    row["loss_fwd_bwd_s"] = timed(loss_only, 50)
    train_step(perf, components, loss_fn, optimizer, None, batch, do_update=False)  # gradients for the optimizer step
    row["optimizer_step_s"] = timed(optimizer.step, 20)
    optimizer.zero_grad(set_to_none=True)
    row["step_s"] = timed(lambda: train_step(perf, components, loss_fn, optimizer, None, batch), args.steps)
    row["forward_only_s"] = timed(lambda: forward_loss(perf, components, loss_fn, *batch)["loss"].item(), args.steps)

    # the hooks an active RunTracker installs: embedding capture + gradient norm before each optimizer step
    probe = EmbeddingProbe(*components)
    tracker = RunTracker(None)
    optimizer.register_step_pre_hook(tracker._before_optimizer_step)
    row["step_with_hooks_s"] = timed(lambda: train_step(perf, components, loss_fn, optimizer, None, batch), args.steps)
    probe.capture_next = True
    train_step(perf, components, loss_fn, optimizer, None, batch)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    probe.train_metrics()
    row["report_metrics_s"] = time.perf_counter() - t0   # once every train.report_every steps
    for key, value in row.items():
        if key.endswith("_s"):
            print(f"{key:24s} {value * 1000:10.2f} ms")
    return [row]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["time", "trace", "onestep", "profile", "parts"])
    parser.add_argument("--config", default=str(REPO / "configs" / "train_activematter_fall26.yaml"))
    parser.add_argument("--variants", nargs="+", default=["reference", "safe", "fast"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[8])
    parser.add_argument("--steps", type=int, default=5, help="timed steps (time/profile) or optimizer steps (trace)")
    parser.add_argument("--min-seconds", type=float, default=0.0, help="time mode: keep timing for at least this long")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--accum", type=int, default=1, help="trace mode: micro-batches per optimizer step")
    parser.add_argument("--accumulate", action="store_true", help="time mode: step the optimizer every 256/batch steps, as training does")
    parser.add_argument("--forward-only", action="store_true", help="time mode: eval-mode forward + loss under no_grad (a validation step)")
    parser.add_argument("--num-batches", type=int, default=4, help="distinct input batches to cycle through")
    parser.add_argument("--real-batches", action="store_true", help="use batches from the real training loader")
    parser.add_argument("--checkpoint", default=None, help="onestep mode: a last.pt whose weights to load")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturb", nargs="*", default=[], metavar="NAME=REL",
                        help="trace mode: multiply the initial weights of variant NAME by (1 + REL * N(0,1)), e.g. "
                             "`--variants reference ref_eps: --perturb ref_eps=1e-7` (an empty spec `name:` is the reference)")
    parser.add_argument("--rows", type=int, default=25, help="profile mode: rows of the table")
    parser.add_argument("--out", default=str(REPO / "logs" / "bench_step.jsonl"))
    parser.add_argument("overrides", nargs="*", help="config overrides, key=value")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    device = torch.device("cuda:0")
    cfg = compose(args.config, args.overrides)
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, cuDNN {torch.backends.cudnn.version()}, "
          f"model dims {list(cfg.model.dims)} blocks {list(cfg.model.num_res_blocks)}", flush=True)
    rows = {"time": cmd_time, "trace": cmd_trace, "onestep": cmd_onestep, "profile": cmd_profile, "parts": cmd_parts}[args.mode](args, cfg, device)
    if rows and args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(args.out, "a") as f:
            for row in rows:
                f.write(json.dumps({"time": stamp, "torch": torch.__version__, **row}) + "\n")


if __name__ == "__main__":
    main()
