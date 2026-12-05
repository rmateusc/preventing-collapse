#!/usr/bin/env python
"""Compare probe results of several encoders on the same test trajectories.

    uv run --no-sync python scripts/compare_probes.py CANDIDATE/probe_results.json OTHER/probe_results.json [...]
        [--condition clean] [--poolings mean grid2] [--methods ridge knn] [--evaluation test|heldout] [--null]

Prints, per (pooling, method): R2 (alpha, zeta, mean) with its trajectory-bootstrap interval for every file,
and for the first file against each other one the PAIRED bootstrap interval of the difference (the same
resampled trajectories for both encoders, which removes the part of the uncertainty they share).
With --null the other files are treated as a null band (e.g. random encoders with different seeds): their
mean and range are printed, and the candidate's difference to the band's mean.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from preventing_collapse import probe_eval as PE  # noqa: E402

NAMES = ("alpha", "zeta", "mean")


def entry(result, condition, pooling, method, evaluation):
    cond = result["results"]["conditions"][condition]
    block = cond["poolings"] if evaluation == "test" else cond["heldout_combinations"]["poolings"]
    return block[pooling][method]["test"]


def label_of(path, result):
    probe = result["probe"]
    if probe.get("random_init"):
        caches = probe.get("embedding_cache") or {}
        name = Path(next(iter(caches.values()))["dir"]).name.split("__")[0] if caches else Path(path).stem
        return f"random init ({name.replace('randominit-', '')})"
    return Path(probe["pretrain"]["checkpoint"]).parent.name[:60] + "/" + Path(probe["pretrain"]["checkpoint"]).name


def mean_of_sums(sums_list):
    """Trajectory sums of the 'average null encoder': squared errors averaged over the null encoders."""
    out = dict(sums_list[0])
    out["sse"] = [[sum(s["sse"][i][k] for s in sums_list) / len(sums_list) for k in range(len(sums_list[0]["sse"][0]))]
                  for i in range(len(sums_list[0]["sse"]))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--condition", default="clean")
    ap.add_argument("--poolings", nargs="+", default=["mean"])
    ap.add_argument("--methods", nargs="+", default=["ridge", "knn"])
    ap.add_argument("--evaluation", choices=["test", "heldout"], default="test")
    ap.add_argument("--null", action="store_true", help="treat every file after the first as one null band")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    results = [json.loads(Path(f).read_text()) for f in args.files]
    labels = [label_of(f, r) for f, r in zip(args.files, results)]
    out = []
    print(f"condition '{args.condition}', evaluation '{args.evaluation}'; first file = candidate")
    for pooling in args.poolings:
        for method in args.methods:
            entries = [entry(r, args.condition, pooling, method, args.evaluation) for r in results]
            print(f"\n[{pooling} / {method}]  ({entries[0]['n_trajectories']} trajectories)")
            for label, e in zip(labels, entries):
                print(f"  {label:70s} " + "  ".join(f"{n} {e[n]['r2']:+.3f} [{e[n]['ci95'][0]:+.3f}, {e[n]['ci95'][1]:+.3f}]" for n in NAMES))
            row = {"pooling": pooling, "method": method, "files": args.files, "r2": [[e[n]["r2"] for n in NAMES] for e in entries], "differences": []}
            cand = entries[0]["trajectory_sums"]
            others = entries[1:]
            if args.null and others:
                band = {n: [e[n]["r2"] for e in others] for n in NAMES}
                print("  null band: " + "  ".join(f"{n} mean {sum(v) / len(v):+.3f} range [{min(v):+.3f}, {max(v):+.3f}]" for n, v in band.items()))
                d = PE.paired_bootstrap_difference(cand, mean_of_sums([e["trajectory_sums"] for e in others]), args.n_boot)
                print("  candidate - null mean (paired): " + "  ".join(
                    f"{n} {d['difference'][i]:+.3f} [{d['ci_low'][i]:+.3f}, {d['ci_high'][i]:+.3f}]" for i, n in enumerate(NAMES)))
                row["null_band"], row["candidate_minus_null_mean"] = band, d
            for label, e in zip(labels[1:], others):
                d = PE.paired_bootstrap_difference(cand, e["trajectory_sums"], args.n_boot)
                print(f"  candidate - {label[:48]:48s} " + "  ".join(
                    f"{n} {d['difference'][i]:+.3f} [{d['ci_low'][i]:+.3f}, {d['ci_high'][i]:+.3f}]" for i, n in enumerate(NAMES)))
                row["differences"].append({"other": label, **d})
            out.append(row)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
