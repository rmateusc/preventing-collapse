#!/usr/bin/env python
"""Compare local wandb runs row by row (same `trainer/global_step`), without contacting a server.

Made for checking a `perf:` tier against the reference path: seeded runs of the same config see
the same data in the same order, so their logged losses and collapse diagnostics can be compared
at identical steps. The first run listed is the base; differences are relative to it.

    uv run --no-sync python scripts/compare_runs.py wandb/offline-run-A wandb/offline-run-B [...]
    ... --keys train/loss train/repr_loss        # choose the compared keys
    ... --json out.json                          # also write everything as JSON
"""
import argparse
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_wandb_run import item_key, scan  # noqa: E402

STEP = "trainer/global_step"
DEFAULT_KEYS = [
    "train/loss", "train/repr_loss", "train/std_loss", "train/cov_loss", "train/grad_norm",
    "repr/train/ctx/std_mean", "repr/train/ctx/erank", "repr/train/pred/std_mean", "repr/train/pred/erank",
    "val/loss", "val/repr_loss", "val/std_loss", "val/cov_loss",
    "repr/val/ctx/std_mean", "repr/val/ctx/erank", "repr/val/ctx/corr_offdiag_abs",
    "repr/val_pooled/ctx/std_mean", "repr/val_pooled/ctx/erank", "repr/val_pooled/pred/erank",
]
PERF_KEYS = ["perf/step_time_s", "perf/steps_per_s", "perf/samples_per_s", "perf/data_frac", "val/time_s",
             "sys/cuda_max_mem_allocated_gb", "sys/cpu_zone_peak_run_c", "sys/guard_pauses_total", "sys/guard_paused_s_total"]


def load(path):
    if os.path.isdir(path):
        path = glob.glob(os.path.join(path, "run-*.wandb"))[0]
    rows, stats, config, info = [], {}, {}, {}
    for rec in scan(path):
        kind = rec.WhichOneof("record_type")
        if kind == "history":
            rows.append({item_key(it): json.loads(it.value_json) for it in rec.history.item})
        elif kind == "stats":
            for it in rec.stats.item:
                v = json.loads(it.value_json)
                if isinstance(v, (int, float)):
                    stats.setdefault(it.key, []).append(v)
        elif kind == "run":
            info = {"id": rec.run.run_id, "name": rec.run.display_name}
            for it in rec.run.config.update:
                config[item_key(it)] = json.loads(it.value_json)
        elif kind == "config":
            for it in rec.config.update:
                config[item_key(it)] = json.loads(it.value_json)
    return {"path": path, "rows": rows, "stats": stats, "config": config, "info": info}


def series(run, key):
    """{global_step: value} for one key (train rows and validation rows carry the step)."""
    return {int(r[STEP]): r[key] for r in run["rows"] if key in r and STEP in r and isinstance(r[key], (int, float))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="wandb run directories or .wandb files; the first is the base")
    ap.add_argument("--keys", nargs="+", default=DEFAULT_KEYS)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    runs = [load(p) for p in args.runs]
    labels = [f"{r['info'].get('name', '?')}[{r['info'].get('id', '?')}]" for r in runs]
    out = {"runs": [], "keys": {}}
    print("runs (first = base):")
    for label, run in zip(labels, runs):
        perf = run["config"].get("perf")
        print(f"  {label}\n      perf={json.dumps(perf)} seed={run['config'].get('seed')} class={run['config'].get('perf_numerics_class')}")

    print("\nmetrics at identical steps (value; relative difference to the base in brackets)")
    for key in args.keys:
        all_series = [series(r, key) for r in runs]
        steps = sorted(set(all_series[0]).intersection(*all_series[1:])) if all(all_series) else []
        if not steps:
            continue
        print(f"\n{key}")
        out["keys"][key] = {"steps": steps, "values": [[s[t] for t in steps] for s in all_series]}
        max_rel = [0.0] * len(runs)
        for t in steps:
            base = all_series[0][t]
            cells = [f"{base:12.6g}"]
            for i, s in enumerate(all_series[1:], start=1):
                rel = abs(s[t] - base) / max(abs(base), 1e-12)
                max_rel[i] = max(max_rel[i], rel)
                cells.append(f"{s[t]:12.6g} [{rel:8.1e}]")
            print(f"  step {t:6d}  " + "  ".join(cells))
        out["keys"][key]["max_rel_diff_to_base"] = max_rel
        print("  max rel diff:        " + "  ".join(f"{'':12s} [{m:8.1e}]" for m in max_rel[1:]))

    print("\nthroughput and system (median over the report rows after the first; last value for totals)")
    for label, run in zip(labels, runs):
        summary = {}
        for key in PERF_KEYS:
            values = [r[key] for r in run["rows"] if key in r and isinstance(r[key], (int, float))]
            if not values:
                continue
            totals = key.startswith("sys/") or key == "val/time_s"
            summary[key] = values[-1] if totals else statistics.median(values[1:] or values)
        for key, stat in (("gpu.0.powerWatts", "gpu_power_w"), ("gpu.0.gpu", "gpu_util_pct"), ("gpu.0.temp", "gpu_temp_c"), ("cpu", "cpu_pct")):
            values = run["stats"].get(key) or run["stats"].get(f"system.{key}")
            if values:
                summary[f"{stat}_median"], summary[f"{stat}_max"] = statistics.median(values), max(values)
        out["runs"].append({"label": label, "path": run["path"], "perf": run["config"].get("perf"), "summary": summary})
        print(f"  {label}")
        for k, v in summary.items():
            print(f"      {k:34s} {v:.4g}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
