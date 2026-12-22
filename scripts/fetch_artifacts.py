"""Copy the small text records of the shipped models from Weights & Biases into artifacts/logs/.

    uv run python scripts/fetch_artifacts.py                 # all models of MODELS, into artifacts/logs/
    uv run python scripts/fetch_artifacts.py rm7535-vicreg-s0 --out /tmp/logs

Read-only on wandb (needs `wandb login`). Per model it writes artifacts/logs/<name>/{pretrain,probe}/ with
  config.yaml, wandb-summary.json, wandb-metadata.json   as on wandb, without e-mail addresses and Unix ids
  output.log.gz                                          the console log, gzipped (.gitignore has *.log)
  train_curves.csv, val_curves.csv                       pretrain only: the run history (losses, repr/ diagnostics)
  results_table.csv                                      probe only: the probe's results table
No checkpoints, embeddings or wandb binary files. A probe is copied only if its config says it reported
on validation data (`probe.report_split: valid-half`, or an entry of VALIDATION_SCRIPT_RUNS).
"""
import argparse
import csv
import gzip
import json
import re
import tempfile
from pathlib import Path

import wandb

PROJECT = "preventing-collapse/experiment"
# name (the folder; artifacts/weights/<name>/ holds the encoder) -> wandb run ids, and extra files of
# logged artifacts for probes that were not made with preventing_collapse.probe
MODELS = {
    "sav5902-final-conjoint-b8-u4-s0": {"pretrain": "2m59cmdv", "probe": "oe2tmv3t"},
    "rm7535-final-twoscale-u4-s0": {"pretrain": "08zjw2cq", "probe": "9c70h60m"},
    "rm7535-vicreg-s0": {"pretrain": "miluvtza", "probe": "j71sts03"},
    "gb3050-sigreg-pooled-seed0": {"pretrain": "s3anykzf", "probe": "azkfuhxd"},
    "af5338-unregularized-full": {"pretrain": "v3ixsd3l", "probe": "valprobe-small-unreg-270971e116a257d8",
                                  "probe_artifact": ("validation-probe-small-unreg:v0", "probe_results.json")},
}
# Probes not made with preventing_collapse.probe, so without `probe.report_split`: run id -> the `split`
# its config must have. af5338's validation script (upload_probes.py) scored the full validation split and
# recorded `split: validation`; it never read the test files (no test entry in its probe_results.json).
VALIDATION_SCRIPT_RUNS = {"valprobe-small-unreg-270971e116a257d8": "validation"}
TEXT_FILES = ("config.yaml", "wandb-summary.json", "wandb-metadata.json", "output.log")
PRIVATE_KEYS = ("email", "job_uid", "job_gid")
PRIVATE_LINE = re.compile(r"^\s*(%s):.*\n" % "|".join(PRIVATE_KEYS), re.M)
TRAIN_COLS = re.compile(r"^(train/|repr/train/|trainer/)")
VAL_COLS = re.compile(r"^(val/|repr/val)")


def scrub_json(obj):
    """Drop PRIVATE_KEYS at any depth. Returns the number of removed entries."""
    removed = 0
    if isinstance(obj, dict):
        for key in [k for k in obj if k in PRIVATE_KEYS]:
            del obj[key]
            removed += 1
        removed += sum(scrub_json(v) for v in obj.values())
    elif isinstance(obj, list):
        removed += sum(scrub_json(v) for v in obj)
    return removed


def fmt(value):
    return f"{value:.6g}" if isinstance(value, float) else value


def write_csv(path, rows, pattern, first):
    """Rows of the history that have `first`, columns matching `pattern`, floats with 6 significant digits."""
    rows = [r for r in rows if r.get(first) is not None]
    cols = sorted({k for r in rows for k, v in r.items() if pattern.match(k) and v is not None})
    if not rows or not cols:
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["_step"] + cols)
        for r in rows:
            w.writerow([r.get("_step")] + [fmt(r.get(c, "")) if r.get(c) is not None else "" for c in cols])


def fetch(api, run_id, role, dest, artifact=None):
    run = api.run(f"{PROJECT}/{run_id}")
    if role == "probe":
        # Probes made before development mode existed (commit ec2ef79) reported on the test files and have
        # neither `probe.final` nor `probe.report_split`: the absence of a key must not pass.
        probe_cfg = run.config.get("probe") or {}
        if run_id in VALIDATION_SCRIPT_RUNS:
            ok = run.config.get("split") == VALIDATION_SCRIPT_RUNS[run_id]
        else:
            ok = probe_cfg.get("report_split") == "valid-half" and not probe_cfg.get("final")
        if not ok:
            raise SystemExit(f"{run_id} ({run.name}) does not record a validation-only report split: not copied")
    dest.mkdir(parents=True, exist_ok=True)
    removed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in run.files():
            if f.name in TEXT_FILES:
                text = Path(f.download(root=tmp, replace=True).name).read_text(errors="replace")
                if f.name.endswith(".json"):
                    data = json.loads(text)
                    removed += scrub_json(data)
                    (dest / f.name).write_text(json.dumps(data, indent=1) + "\n")
                elif f.name == "output.log":
                    with gzip.GzipFile(dest / "output.log.gz", "wb", mtime=0) as g:
                        g.write(text.encode())
                else:
                    text, n = PRIVATE_LINE.subn("", text)
                    removed += n
                    (dest / f.name).write_text(text)
            elif role == "probe" and f.name.endswith(".table.json"):
                table = json.loads(Path(f.download(root=tmp, replace=True).name).read_text())
                with open(dest / "results_table.csv", "w", newline="") as out:
                    w = csv.writer(out)
                    w.writerow(table["columns"])
                    w.writerows([fmt(v) for v in row] for row in table["data"])
        if artifact:
            name, entry = artifact
            path = api.artifact(f"{PROJECT}/{name}").get_entry(entry).download(root=tmp)
            data = json.loads(Path(path).read_text())
            removed += scrub_json(data)
            (dest / entry).write_text(json.dumps(data, indent=1) + "\n")
    if role == "pretrain":
        rows = list(run.scan_history(page_size=2000))
        write_csv(dest / "train_curves.csv", rows, TRAIN_COLS, "train/loss")
        write_csv(dest / "val_curves.csv", rows, VAL_COLS, "val/loss")
    size = sum(p.stat().st_size for p in dest.iterdir())
    print(f"{dest}  {run_id}  {size / 1024:.0f} kB, {removed} private entries removed", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"models to fetch (default: all of {', '.join(MODELS)})")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "artifacts" / "logs")
    args = ap.parse_args()
    unknown = [n for n in args.names if n not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; known: {', '.join(MODELS)}")
    api = wandb.Api(timeout=60)
    for name in args.names or MODELS:
        model = MODELS[name]
        fetch(api, model["pretrain"], "pretrain", args.out / name / "pretrain")
        fetch(api, model["probe"], "probe", args.out / name / "probe", model.get("probe_artifact"))


if __name__ == "__main__":
    main()
