#!/usr/bin/env python
"""Read a local wandb run file (wandb/*run-*/run-*.wandb) without contacting any server.

Prints, from what was actually written to disk: the history (metric) keys with their
row counts and first/last values, the system-monitor keys, and selected config entries.

    uv run python scripts/inspect_wandb_run.py                # newest run under ./wandb
    uv run python scripts/inspect_wandb_run.py wandb/offline-run-.../run-....wandb
    uv run python scripts/inspect_wandb_run.py --config       # also dump the full run config
"""
import argparse
import glob
import json
import os
import sys

import struct

from wandb.proto import wandb_internal_pb2 as pb

BLOCK = 32768  # the .wandb file is a LevelDB-style log: 7-byte file header, then 32 KiB blocks
HEADER = 7     # per-chunk header: crc32 (4) + length (2, LE) + type (1: 1=FULL 2=FIRST 3=MIDDLE 4=LAST)


def newest_run_file(root="wandb"):
    files = glob.glob(os.path.join(root, "*run-*", "run-*.wandb"))
    if not files:
        sys.exit(f"no run files under {root}/")
    return max(files, key=os.path.getmtime)


def scan(path):
    """Yield every protobuf Record in the file; stops quietly at a truncated tail (live or killed run)."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b":W&B":
        sys.exit(f"{path}: not a wandb run file")
    pos, partial = HEADER, b""
    while pos + HEADER <= len(buf):
        left = BLOCK - pos % BLOCK
        if left < HEADER:  # block trailer is zero padding
            pos += left
            continue
        _crc, length, ctype = struct.unpack("<IHB", buf[pos:pos + HEADER])
        chunk = buf[pos + HEADER:pos + HEADER + length]
        if ctype == 0 or len(chunk) < length:
            break
        pos += HEADER + length
        partial = chunk if ctype in (1, 2) else partial + chunk
        if ctype in (1, 4):
            rec = pb.Record()
            rec.ParseFromString(partial)
            yield rec


def item_key(item):
    return item.key if item.key else "/".join(item.nested_key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_file", nargs="?", default=None)
    ap.add_argument("--config", action="store_true", help="dump the full config")
    args = ap.parse_args()
    path = args.run_file or newest_run_file()
    if os.path.isdir(path):
        path = glob.glob(os.path.join(path, "run-*.wandb"))[0]

    history, stats, config, run_info = {}, {}, {}, {}
    n_history_rows = 0
    for rec in scan(path):
        kind = rec.WhichOneof("record_type")
        if kind == "history":
            n_history_rows += 1
            for it in rec.history.item:
                k = item_key(it)
                v = json.loads(it.value_json)
                h = history.setdefault(k, {"n": 0, "first": v, "last": v})
                h["n"] += 1
                h["last"] = v
        elif kind == "stats":
            for it in rec.stats.item:
                v = json.loads(it.value_json)
                s = stats.setdefault(it.key, {"n": 0, "min": v, "max": v, "last": v})
                s["n"] += 1
                s["last"] = v
                if isinstance(v, (int, float)):
                    s["min"], s["max"] = min(s["min"], v), max(s["max"], v)
        elif kind == "run":
            r = rec.run
            run_info = {"id": r.run_id, "name": r.display_name, "project": r.project, "entity": r.entity, "group": r.run_group}
            for it in r.config.update:
                config[item_key(it)] = json.loads(it.value_json)
        elif kind == "config":
            for it in rec.config.update:
                config[item_key(it)] = json.loads(it.value_json)

    print(f"file: {path}")
    print(f"run:  {run_info}")
    print(f"\n== history: {n_history_rows} rows, {len(history)} keys ==")
    for k in sorted(history):
        h = history[k]
        print(f"  {k:<42} n={h['n']:<5} first={h['first']!s:<24.24} last={h['last']!s:.24}")
    print(f"\n== system monitor: {len(stats)} keys ==")
    for k in sorted(stats):
        s = stats[k]
        print(f"  {k:<42} n={s['n']:<5} min={s['min']!s:<12.12} max={s['max']!s:<12.12} last={s['last']!s:.12}")
    print(f"\n== config: {len(config)} top-level keys: {sorted(config)} ==")
    for k in ("git", "env", "run", "resume"):
        if k in config:
            print(f"  {k}: {json.dumps(config[k])}")
    if args.config:
        print(json.dumps(config, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
