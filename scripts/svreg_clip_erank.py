"""Print "<epoch> <clip erank>" for each validation epoch of a run in wandb (repr/val_pooled/ctx/erank).

    python scripts/svreg_clip_erank.py RUN_NAME      # exit 1 if wandb or the run cannot be reached
"""
import sys

import wandb

name = sys.argv[1]
try:
    api = wandb.Api(timeout=60)
    runs = [r for r in api.runs("preventing-collapse/experiment", filters={"display_name": {"$regex": name + "$"}})
            if r.job_type != "probe"]
    runs = [r for r in runs if r.state == "running"] or runs
    if not runs:
        sys.exit(1)
    for h in runs[0].scan_history(keys=["val/epoch", "repr/val_pooled/ctx/erank"]):
        print(int(h["val/epoch"]), f'{h["repr/val_pooled/ctx/erank"]:.3f}')
except Exception as e:  # never stop a run because wandb is unreachable
    print(f"wandb: {e}", file=sys.stderr)
    sys.exit(1)
