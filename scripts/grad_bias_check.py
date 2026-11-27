#!/usr/bin/env python
"""Is the gradient error of a mixed-precision tier noise or bias? Measured at given weights.

For N real training batches the full gradient (encoder + predictor) is computed with the first
variant (the comparison base, normally `safe`) and with each other variant, from the same weights,
the same batches and the same row shuffle in the loss. Reported per variant:

  rel dev            |g - g_ref| / |g_ref| per batch (mean, max)
  cosine             cos(g, g_ref) per batch (mean, min)
  bias statistic     |sum_i e_i| / sqrt(sum_i |e_i|^2) with e_i = g_i - g_ref_i: about 1 if the errors of
                     different batches are independent noise, sqrt(N) if they are one systematic vector
  error cosine       mean pairwise cosine between the e_i (0 = unrelated, 1 = identical)
  along mean grad    (mean e . gbar) / |gbar|^2: relative systematic change of the step LENGTH
  minibatch noise    mean |g_ref_i - gbar| / |gbar|: what the error has to be compared with
  loss terms         largest relative deviation and signed mean deviation of every entry of the loss dict
  repr metrics       the tracker's collapse diagnostics (tokens and pooled) of encoder / predictor outputs

    scripts/thermal_guard.sh --log logs/guard_bench.log -- .venv/bin/python scripts/grad_bias_check.py \
        --weights checkpoints/<run>/last.pt --variants safe fast_bf16 fast_fp16 [--label healthy] [key=value ...]

Config overrides (e.g. train.std_coeff=0 train.cov_coeff=0) select the loss whose gradient is measured.
Rows are appended to --out as JSON lines.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import torch  # noqa: E402

import bench_step as B  # noqa: E402
from physics_jepa.utils.hydra import compose  # noqa: E402
from preventing_collapse import repr_metrics as RM  # noqa: E402
from preventing_collapse.perf import PerfSettings  # noqa: E402

VARIANTS = {
    "reference": {},
    "safe": dict(depthwise3d="conv2d"),
    "fast_bf16": dict(depthwise3d="conv2d", depthwise3d_group_width=4, amp="bf16"),
    "fast_fp16": dict(depthwise3d="conv2d", depthwise3d_group_width=4, amp="fp16"),
}
# fp16 as training runs it: upstream's loop backpropagates loss / ACCUM, scaled by the GradScaler.
#   fast_fp16               scale 65536 * ACCUM / 4   (what perf.make_grad_scaler starts with)
#   fast_fp16_scale65536    scale 65536               (torch's default: effectively 2048 per micro-batch)
#   fast_fp16_scale_x_accum scale 65536 * ACCUM       (overflows at initialisation)
#   fast_fp16_grown         scale 65536 * ACCUM * 16  (overflows in every state measured)
ACCUM = 32
FP16_SCALES = {"fast_fp16": 65536.0 * ACCUM / 4, "fast_fp16_scale65536": 65536.0, "fast_fp16_scale_x_accum": 65536.0 * ACCUM,
               "fast_fp16_grown": 65536.0 * ACCUM * 16}
for _name in FP16_SCALES:
    VARIANTS[_name] = VARIANTS["fast_fp16"]


def measure(cfg, name, weights, batches, device):
    perf = PerfSettings(**VARIANTS[name])
    components, loss_fn, _, scaler = B.build(cfg, perf, device)
    if scaler is not None:
        scaler = torch.amp.GradScaler("cuda", init_scale=FP16_SCALES[name])
    if weights is not None:   # None: the seeded initialisation B.build produces (the same for every variant)
        for c in components:
            c.load_state_dict(weights[c.__class__.__name__])
    half = {"zero_frac": {}, "grad_max": 0.0}   # gradients w.r.t. half-precision activations: underflow / headroom

    def watch(module_name):
        def hook(module, args, output):
            if torch.is_tensor(output) and output.dtype in (torch.float16, torch.bfloat16) and output.requires_grad:
                def on_grad(g):
                    half["zero_frac"][module_name] = max(half["zero_frac"].get(module_name, 0.0), (g == 0).float().mean().item())
                    half["grad_max"] = max(half["grad_max"], g.abs().max().item() if torch.isfinite(g).all() else float("inf"))
                output.register_hook(on_grad)
        return hook

    leaf_hooks = [m.register_forward_hook(watch(f"{c.__class__.__name__}.{n}")) for c in components
                  for n, m in c.named_modules() if not list(m.children())]
    captured = {"enc": [], "pred": []}
    hooks = [components[0].register_forward_hook(lambda m, a, o: captured["enc"].append(o.detach().float())),
             components[1].register_forward_hook(lambda m, a, o: captured["pred"].append(o.detach().float()))]
    grads, losses = [], []
    for i, batch in enumerate(batches):
        torch.manual_seed(100 + i)  # same row shuffle in the loss for every variant
        loss_dict = B.forward_loss(perf, components, loss_fn, *batch)
        for c in components:
            c.zero_grad(set_to_none=True)
        scale = 1.0
        if scaler is None:
            loss_dict["loss"].backward()
        else:  # fp16 as in training: loss / ACCUM, scaled backward, gradients brought back afterwards
            scale = scaler.get_scale() / ACCUM
            scaler.scale(loss_dict["loss"] / ACCUM).backward()
        grads.append(torch.cat([p.grad.detach().double().flatten() / scale for c in components for p in c.parameters()]).cpu())
        losses.append({k: v.item() for k, v in loss_dict.items()})
    for h in hooks + leaf_hooks:
        h.remove()
    worst = sorted(half["zero_frac"].items(), key=lambda kv: -kv[1])[:3]
    out = {"g": torch.stack(grads), "losses": losses, "finite": bool(torch.isfinite(torch.stack(grads)).all()),
           "half": {"scale": None if scaler is None else scaler.get_scale(), "scaled_grad_max": half["grad_max"],
                    "zero_frac_max": worst[0][1] if worst else None, "zero_frac_worst_layers": worst},
           "enc": torch.cat(captured["enc"][0::2]).cpu(), "pred": torch.cat(captured["pred"]).cpu()}
    del components
    B.del_all_cuda()
    return out


def repr_stats(result):
    out = {}
    for name in ("enc", "pred"):
        for label, fn in (("tokens", RM.to_rows), ("pooled", RM.to_pooled_rows)):
            for k, v in RM.stats(fn(result[name])).items():
                out[f"{name}/{label}/{k}"] = v
    return out


def compare(ref, res):
    gr, g = ref["g"], res["g"]
    n = len(gr)
    e = g - gr
    per_batch = e.norm(dim=1) / gr.norm(dim=1)
    cos = torch.nn.functional.cosine_similarity(g, gr, dim=1)
    en = e / e.norm(dim=1, keepdim=True).clamp_min(1e-300)
    gbar = gr.mean(0)
    row = {
        "rel_dev_mean": per_batch.mean().item(), "rel_dev_max": per_batch.max().item(),
        "cosine_mean": cos.mean().item(), "cosine_min": cos.min().item(),
        "bias_statistic": (e.sum(0).norm() / e.pow(2).sum().sqrt().clamp_min(1e-300)).item(), "bias_statistic_systematic": n ** 0.5,
        "error_pairwise_cosine": (((en @ en.T).sum() - n) / (n * (n - 1))).item(),
        "mean_grad_rel_dev": (e.mean(0).norm() / gbar.norm()).item(),
        "mean_grad_cosine": torch.nn.functional.cosine_similarity(g.mean(0), gbar, dim=0).item(),
        "error_along_mean_grad": ((e.mean(0) @ gbar) / gbar.norm() ** 2).item(),
        "loss_terms": {}, "repr": {},
    }
    for k in ref["losses"][0]:
        a = torch.tensor([l[k] for l in ref["losses"]], dtype=torch.float64)
        b = torch.tensor([l[k] for l in res["losses"]], dtype=torch.float64)
        denom = a.abs().clamp_min(1e-12)
        row["loss_terms"][k] = {"ref_mean": a.mean().item(), "max_rel_dev": ((a - b).abs() / denom).max().item(),
                                "signed_mean_rel_dev": ((b - a) / denom).mean().item()}
    sr, sv = repr_stats(ref), repr_stats(res)
    for k in sr:
        row["repr"][k] = {"ref": sr[k], "value": sv[k], "rel_dev": abs(sv[k] - sr[k]) / max(abs(sr[k]), 1e-12)}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO / "configs" / "train_activematter_fall26.yaml"))
    parser.add_argument("--weights", required=True, help="a last.pt (its `components` are loaded), or `init` for the seeded initialisation")
    parser.add_argument("--variants", nargs="+", default=["safe", "fast_bf16", "fast_fp16"], help=f"first = base; from {list(VARIANTS)}")
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default=str(REPO / "logs" / "grad_bias_check.jsonl"))
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    cfg = compose(args.config, args.overrides)
    weights = None if args.weights == "init" else torch.load(args.weights, map_location=device, weights_only=False)["components"]
    batches = B.real_batches(cfg, 8, args.num_batches, device)
    print(f"state '{args.label}': {args.weights}\nloss coefficients: sim {cfg.train.sim_coeff} std {cfg.train.std_coeff} cov {cfg.train.cov_coeff}; "
          f"{args.num_batches} real batches of 8, input noise {cfg.train.noise_std}", flush=True)
    ref = measure(cfg, args.variants[0], weights, batches, device)
    gr = ref["g"]
    gbar = gr.mean(0)
    gn = gr / gr.norm(dim=1, keepdim=True)
    n = len(gr)
    base = {
        "grad_norm_mean": gr.norm(dim=1).mean().item(),
        "minibatch_noise": ((gr - gbar).norm(dim=1) / gbar.norm()).mean().item(),
        "minibatch_cosine": (((gn @ gn.T).sum() - n) / (n * (n - 1))).item(),
        "loss_terms": {k: sum(l[k] for l in ref["losses"]) / n for k in ref["losses"][0]},
        "repr": repr_stats(ref),
    }
    print(f"base {args.variants[0]}: |g| {base['grad_norm_mean']:.4e}, minibatch noise |g_i - gbar|/|gbar| {base['minibatch_noise']:.3f}, "
          f"cos(g_i, g_j) {base['minibatch_cosine']:.3f}")
    print("  loss terms: " + ", ".join(f"{k} {v:.5g}" for k, v in base["loss_terms"].items()))
    print("  repr: " + ", ".join(f"{k} {v:.4g}" for k, v in base["repr"].items() if k.endswith(("std_mean", "erank"))))
    rows = [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label, "weights": args.weights, "overrides": args.overrides,
             "variant": args.variants[0], "is_base": True, **base}]
    for name in args.variants[1:]:
        res = measure(cfg, name, weights, batches, device)
        row = compare(ref, res)
        row["half_precision"], row["gradients_finite"] = res["half"], res["finite"]
        rows.append({"time": rows[0]["time"], "label": args.label, "weights": args.weights, "overrides": args.overrides,
                     "variant": name, "is_base": False, "base": args.variants[0], **row})
        print(f"{name}: rel dev mean {row['rel_dev_mean']:.3e} max {row['rel_dev_max']:.3e} | cosine mean {row['cosine_mean']:.6f} min {row['cosine_min']:.6f} | "
              f"bias statistic {row['bias_statistic']:.2f} (1 = noise, {n ** 0.5:.2f} = systematic) | error cosine {row['error_pairwise_cosine']:.3f} | "
              f"mean-grad rel dev {row['mean_grad_rel_dev']:.3e}, cosine {row['mean_grad_cosine']:.6f}, along gbar {row['error_along_mean_grad']:+.3e}")
        print("  loss terms (max rel dev / signed mean): " + ", ".join(
            f"{k} {v['max_rel_dev']:.1e}/{v['signed_mean_rel_dev']:+.1e}" for k, v in row["loss_terms"].items()))
        hp = row["half_precision"]
        print(f"  half-precision activation gradients: scale {hp['scale']}, largest scaled |g| {hp['scaled_grad_max']:.3g} (fp16 limit 65504), "
              f"largest fraction of exactly-zero entries in a layer {hp['zero_frac_max']} "
              f"({', '.join(f'{k} {v:.3f}' for k, v in hp['zero_frac_worst_layers'])}); all gradients finite: {row['gradients_finite']}")
        worst = sorted(row["repr"].items(), key=lambda kv: -kv[1]["rel_dev"])[:6]
        print("  repr metrics, largest rel dev: " + ", ".join(f"{k} {v['rel_dev']:.1e} ({v['ref']:.4g} -> {v['value']:.4g})" for k, v in worst), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
