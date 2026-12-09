#!/usr/bin/env python
"""Table of the SVReg experiments (issue #4) from wandb: collapse diagnostics and probe scores per run.

    uv run --no-sync python scripts/svreg_results.py                    # pretraining runs tagged `svreg`
    ... --also sdwtju85 7p0sf3mk     # plus these runs (wandb run ids), e.g. earlier baselines
    ... --csv [PATH]                 # also write the table (default PATH: logs/svreg_results.csv, git-ignored)
    ... --condition noise1 --pooling grid2 --embedding tgt

One row per pretraining run (wandb group = run name; a run that was continued is several wandb runs in
one group, the newest one that has a value supplies it). Runs tagged `smoke` are left out.

  val_repr      val/repr_loss                                 last validation pass
  tok_std       repr/val/<embedding>/std_mean                 per-dimension std over all validation tokens
  rankme, rankme_c, erank, pr
                repr/val_pooled/<embedding>/{rankme,rankme_centered,erank,pr}   one mean-pooled vector per
                validation sample (preventing_collapse/repr_metrics.py)
  ridge / knn   headline/<condition>/<pooling>/{ridge,knn}/{alpha,zeta}_mse_norm of the development-mode
                probe run of the same group (MSE of the standardised target on the reporting half of the
                validation files; never the test split). With several probed epochs: the latest epoch.
  probe_ep      epoch of the probed encoder (ConvEncoder_<epoch>.pth). The diagnostics are those of the run's
                last validation pass (epoch `epochs` - 1), so they describe the probed encoder only when
                the two are equal.

Then the Spearman rank correlation between the centred pooled RankMe (rankme_c; the uncentred one is
dominated by the mean vector) and the probe MSE (mean over alpha and zeta), separately for each
train.num_epochs (runs of different length are not pooled), across the SVReg rows that are finished, have
both values and were probed at their last epoch. RankMe is only claimed to rank runs within one method
(Garrido et al. 2022), so rows of other methods (the VICReg reference, --also) are shown but not correlated.

Entity / project: WANDB_ENTITY / WANDB_PROJECT, else the defaults of preventing_collapse/tracking.py.
"""
import argparse
import csv
import math
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO / "logs" / "svreg_results.csv"     # /logs/ is in .gitignore
TARGETS = ("alpha", "zeta")
METHODS = ("ridge", "knn")
MIN_N = 5                                             # below this a rank correlation says nothing

COLUMNS = ["run", "method", "level", "coeff", "directions", "seed", "epochs", "val_repr", "tok_std", "rankme",
           "rankme_c", "erank", "pr", "probe_ep", "ridge_alpha", "ridge_zeta", "knn_alpha", "knn_zeta"]
CSV_COLUMNS = COLUMNS + ["ridge_mean", "knn_mean", "ridge_alpha_r2", "ridge_zeta_r2", "knn_alpha_r2", "knn_zeta_r2",
                         "num_epochs", "val_epoch", "group", "pretrain_ids", "probe_id", "state", "tags"]


def pretrain_keys(embedding="ctx"):
    """Column -> wandb summary key of a pretraining run (names: preventing_collapse/tracking.py)."""
    pooled = f"repr/val_pooled/{embedding}"
    return {"val_repr": "val/repr_loss", "tok_std": f"repr/val/{embedding}/std_mean", "rankme": f"{pooled}/rankme",
            "rankme_c": f"{pooled}/rankme_centered", "erank": f"{pooled}/erank", "pr": f"{pooled}/pr",
            "val_epoch": "val/epoch"}


def probe_keys(condition="clean", pooling="mean"):
    """Column -> wandb summary key of a probe run (names: `rows_summary` in preventing_collapse/probe.py)."""
    keys = {}
    for method in METHODS:
        prefix = f"headline/{condition}/{pooling}/{method}"
        for target in TARGETS:
            keys[f"{method}_{target}"] = f"{prefix}/{target}_mse_norm"
            keys[f"{method}_{target}_r2"] = f"{prefix}/{target}_r2"
        keys[f"{method}_mean"] = f"{prefix}/mean_mse_norm"
    return keys


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _record(run):
    """The fields used here of a wandb public-API run (or of anything with the same attributes)."""
    summary = getattr(run.summary, "_json_dict", run.summary)
    return {"id": run.id, "name": run.name, "group": getattr(run, "group", None) or run.name,
            "job_type": getattr(run, "job_type", None), "tags": list(getattr(run, "tags", None) or []),
            "config": dict(run.config or {}), "summary": dict(summary or {}),
            "created_at": str(getattr(run, "created_at", "") or ""), "state": getattr(run, "state", None)}


def _get(d, *path):
    for key in path:
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def _probe_epoch(record):
    """Epoch of the probed encoder file (ConvEncoder_<epoch>.pth), -1 if the name does not say."""
    m = re.search(r"ConvEncoder_(\d+)\.pth$", str(_get(record["config"], "probe", "pretrain", "checkpoint") or ""))
    return int(m.group(1)) if m else -1


def is_development_probe(record):
    """A probe of a trained encoder, true labels, reported on the validation half (never the test split)."""
    probe = record["config"].get("probe") or {}
    return (record["job_type"] == "probe" and probe.get("report_split") == "valid-half" and not probe.get("final")
            and not probe.get("shuffle_labels") and not probe.get("random_init"))


def build_table(runs, also=(), condition="clean", pooling="mean", embedding="ctx"):
    """(rows, notes) from wandb runs. Pure: no network, `runs` only need the attributes `_record` reads.

    A row is made for every group that holds a pretraining run tagged `svreg` (not `smoke`) or whose id is in
    `also`. Missing values are None.
    """
    records = [_record(r) for r in runs]
    also = set(also)
    notes = []
    groups = {}
    for rec in records:
        groups.setdefault(rec["group"], []).append(rec)
    pre_keys, pro_keys = pretrain_keys(embedding), probe_keys(condition, pooling)

    rows = []
    for group, members in groups.items():
        pretrain = sorted((r for r in members if r["job_type"] == "pretrain"), key=lambda r: r["created_at"])
        if not pretrain:
            continue
        tags = sorted({t for r in pretrain for t in r["tags"]})
        named = any(r["id"] in also for r in pretrain)
        if not named and ("svreg" not in tags or "smoke" in tags):
            continue
        cfg = pretrain[-1]["config"]
        loss = _get(cfg, "model", "loss") or "vicreg"            # no model.loss: the baseline's VICReg loss
        svreg = (_get(cfg, "train", "svreg") or {}) if loss == "svreg" else {}
        row = {c: None for c in CSV_COLUMNS}
        row.update(run=re.sub(r"^.*?-jepa-", "", group), group=group, method=loss, level=svreg.get("level"),
                   coeff=svreg.get("coeff"), directions=svreg.get("directions"), seed=cfg.get("seed"),
                   pretrain_ids=" ".join(r["id"] for r in pretrain), state=pretrain[-1]["state"], tags=" ".join(tags))
        for column, key in pre_keys.items():                      # newest wandb run of the group that has it
            row[column] = next((v for v in (_number(r["summary"].get(key)) for r in reversed(pretrain)) if v is not None), None)
        done = row["val_epoch"] = None if row["val_epoch"] is None else int(row["val_epoch"])   # epoch of the diagnostics
        total = row["num_epochs"] = _get(cfg, "train", "num_epochs")
        row["epochs"] = f"{'?' if done is None else int(done) + 1}/{'?' if total is None else total}"

        probes = [r for r in members if is_development_probe(r)]
        scored = [r for r in probes if any(_number(r["summary"].get(k)) is not None for k in pro_keys.values())]
        other = sum(1 for r in members if r["job_type"] == "probe") - len(probes)
        if other:
            notes.append(f"{row['run']}: {other} probe run(s) not used (final / test split, shuffled labels, or logged before development mode existed)")
        if probes and not scored:
            notes.append(f"{row['run']}: its development probe run has no headline/{condition}/{pooling}/... scores (yet)")
        if scored:
            best = max(scored, key=lambda r: (_probe_epoch(r), r["created_at"]))
            row["probe_id"] = best["id"]
            row["probe_ep"] = _probe_epoch(best) if _probe_epoch(best) >= 0 else None
            for column, key in pro_keys.items():
                row[column] = _number(best["summary"].get(key))
            if row["ridge_alpha"] is None and row["ridge_alpha_r2"] is not None:
                notes.append(f"{row['run']}: probe run {best['id']} has R2 but no *_mse_norm keys (logged before they were added); R2 is in the CSV")
        rows.append(row)
    rows.sort(key=lambda r: (r["method"] != "vicreg", str(r["level"]), str(r["directions"]), r["coeff"] or 0, r["epochs"], str(r["seed"])))
    return rows, notes


def _ranks(values):
    """Ranks from 1, ties get their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(xs, ys):
    """Spearman rank correlation (Pearson correlation of the ranks); None with fewer than 2 points or a constant side."""
    if len(xs) != len(ys):
        raise ValueError("spearman: lengths differ")
    if len(xs) < 2:
        return None
    rx, ry = _ranks(list(xs)), _ranks(list(ys))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)


def comparable(row):
    """An SVReg run whose row pairs like with like: all epochs done and probed at its last epoch, the one the
    diagnostics (last validation pass) were computed at."""
    return (row["method"] == "svreg" and row["num_epochs"] is not None and row["val_epoch"] == row["num_epochs"] - 1
            and (row["probe_id"] is None or row["probe_ep"] == row["val_epoch"]))


def correlations(rows):
    """Spearman of the centred pooled RankMe against the probe MSE (ridge, kNN; mean of alpha and zeta), one
    result per train.num_epochs: over the `comparable` rows of that length that have both values. Runs of
    different length are never pooled. A negative value = higher RankMe goes with lower MSE."""
    out = []
    svreg = [r for r in rows if comparable(r)]
    for num_epochs in sorted({r["num_epochs"] for r in svreg}):
        group = [r for r in svreg if r["num_epochs"] == num_epochs]
        for probe_col in ("ridge_mean", "knn_mean"):
            pairs = [(r["rankme_c"], r[probe_col]) for r in group if r["rankme_c"] is not None and r[probe_col] is not None]
            out.append({"num_epochs": num_epochs, "x": "rankme_c", "y": probe_col, "n": len(pairs),
                        "rho": spearman([p[0] for p in pairs], [p[1] for p in pairs])})
    return out


def _cell(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def format_table(rows, columns=COLUMNS):
    cells = [[_cell(r[c]) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) if cells else len(c) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def format_correlations(rows):
    lines = ["Spearman rank correlation, centred pooled RankMe vs probe MSE (mean of alpha and zeta), SVReg rows only,",
             "per train.num_epochs (finished runs probed at their last epoch):"]
    results = correlations(rows)
    for c in results:
        rho = "undefined" if c["rho"] is None else f"{c['rho']:+.3f}"
        lines.append(f"  {c['num_epochs']:>3} epochs  {c['x']:9s} vs {c['y']:10s}  rho = {rho}   n = {c['n']}")
    if not results:
        lines.append("  no finished SVReg run to correlate")
    if any(c["n"] < MIN_N for c in results):
        lines.append(f"  NOTE: n < {MIN_N}: a rank correlation over so few runs is not meaningful (with n = 4 only "
                     "rho = +-1 would even reach p = 0.08). Do not read a trend into it.")
    excluded = [r["run"] for r in rows if r["method"] == "svreg" and not comparable(r)]
    if excluded:
        lines.append(f"  ({len(excluded)} SVReg row(s) left out, not finished or not probed at the last epoch: {', '.join(excluded)}.)")
    skipped = sum(1 for r in rows if r["method"] != "svreg")
    if skipped:
        lines.append(f"  ({skipped} row(s) of other methods are not part of the correlation.)")
    return "\n".join(lines)


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def tracked_by_git(path):
    """True if `path` is inside this repository and not git-ignored (so `git add .` would pick it up)."""
    path = Path(path).resolve()
    try:
        path.relative_to(REPO)
    except ValueError:
        return False
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(path)], capture_output=True)
    return r.returncode == 1


def fetch_runs(entity, project, also=()):
    """The tagged pretraining runs, the --also runs, and every run of their groups (probes, continuations)."""
    import wandb
    api = wandb.Api(timeout=60)
    path = f"{entity}/{project}"
    seeds = {r.id: r for r in api.runs(path, filters={"tags": {"$in": ["svreg"]}})}
    for run_id in also:
        seeds[run_id] = api.run(f"{path}/{run_id}")
    groups = sorted({r.group for r in seeds.values() if r.group})
    runs = dict(seeds)
    if groups:
        for r in api.runs(path, filters={"group": {"$in": groups}}):
            runs[r.id] = r
    return list(runs.values())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--also", nargs="+", default=[], metavar="RUN_ID", help="wandb ids of further pretraining runs to list")
    ap.add_argument("--csv", nargs="?", const=str(DEFAULT_CSV), default=None, metavar="PATH",
                    help=f"write the table as CSV (default: {DEFAULT_CSV.relative_to(REPO)}, git-ignored). Do not commit it.")
    ap.add_argument("--condition", default="clean", help="probe input-noise condition: clean, noise1, ... (default: clean)")
    ap.add_argument("--pooling", default="mean", help="probe pooling: mean, meanstd, grid2, grid7 (default: mean)")
    ap.add_argument("--embedding", default="ctx", choices=["ctx", "tgt", "pred"], help="which embedding's diagnostics (default: ctx)")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--project", default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(REPO))
    from preventing_collapse.tracking import DEFAULT_ENTITY, DEFAULT_PROJECT
    entity = args.entity or os.environ.get("WANDB_ENTITY") or DEFAULT_ENTITY
    project = args.project or os.environ.get("WANDB_PROJECT") or DEFAULT_PROJECT

    runs = fetch_runs(entity, project, args.also)
    rows, notes = build_table(runs, also=args.also, condition=args.condition, pooling=args.pooling, embedding=args.embedding)
    print(f"{entity}/{project}: {len(rows)} pretraining run(s); diagnostics of '{args.embedding}', "
          f"probe: {args.condition} inputs, '{args.pooling}' pooling, development mode (validation half)")
    if not rows:
        print("no pretraining run tagged 'svreg' (and none named with --also)")
        return 0
    print(format_table(rows))
    for note in notes:
        print(f"note: {note}")
    print()
    print(format_correlations(rows))
    if args.csv:
        path = write_csv(rows, args.csv)
        print(f"\nwritten to {path}")
        if tracked_by_git(path):
            print("WARNING: that file is inside the repository and not git-ignored. Do not commit it (run outputs stay out of git).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
