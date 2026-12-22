"""Helper of scripts/slow_svreg_pipeline.sh: find and score development-mode probes, write the summary.

    slow_svreg_report.py find-probe OUT_PATH CHECKPOINT   path of a development-mode probe_results.json of
                                                          this checkpoint (matched by sha256), or exit 1
    slow_svreg_report.py score PROBE_JSON                 "ridge knn score" of the clean, mean-pooled headline
                                                          (validation reporting half); score = (ridge + knn) / 2
    slow_svreg_report.py summary STATE_FILE OUT_MD        markdown summary of the pipeline (+ wandb, if reachable)

Only development-mode results (report_split "valid-half") are ever read: the test split is not used here.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

DEV = "valid-half"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def find_probe(out_path, checkpoint):
    want = sha256(checkpoint)
    found = []
    for f in glob.glob(str(Path(out_path) / "probe-*" / "probe_results.json")):
        d = load(f)
        if not d or d.get("results", {}).get("report_split") != DEV:
            continue
        if d.get("probe", {}).get("pretrain", {}).get("checkpoint_file_sha256") == want:
            found.append(f)
    return sorted(found, key=lambda f: Path(f).stat().st_mtime)[-1] if found else None


def headline(path, condition="clean", pooling="mean"):
    """{method: (mean_r2, ci_low, ci_high)} of the development-mode headline rows, or None."""
    d = load(path)
    if not d or d.get("results", {}).get("report_split") != DEV:
        return None
    out = {}
    for row in d.get("table", []):
        if (row.get("evaluation"), row.get("condition"), row.get("pooling")) == (DEV, condition, pooling) \
                and row.get("method") in ("ridge", "knn"):
            out[row["method"]] = (row["mean_r2"], row["mean_ci_low"], row["mean_ci_high"])
    return out if {"ridge", "knn"} <= out.keys() else None


def score(path):
    h = headline(path)
    if h is None:
        return None
    return h["ridge"][0], h["knn"][0], (h["ridge"][0] + h["knn"][0]) / 2


def read_state(path):
    state = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            state[k.strip()] = v.strip()
    return state


def wandb_rows(names):
    """{run name suffix: summary dict} of training runs and of their development-mode probes, from wandb."""
    try:
        import wandb
        api = wandb.Api(timeout=60)
        runs = list(api.runs("preventing-collapse/experiment",
                             filters={"display_name": {"$regex": "|".join(n.replace("-", "\\-") for n in names)}}))
    except Exception as e:  # network, login: the summary is still written without these columns
        print(f"wandb not reachable ({type(e).__name__}: {e}); summary without wandb columns", file=sys.stderr)
        return {}
    out = {}
    for r in runs:
        for n in names:
            if r.name.endswith(f"cnn-jepa-{n}") or r.name.endswith(n):
                out.setdefault(n, {})["train"] = dict(r.summary)
            elif r.name.startswith("probe-") and f"-{n}-ConvEncoder_" in r.name and "final" not in r.tags \
                    and not r.name.endswith("-final"):
                out.setdefault(n, {})["probe"] = dict(r.summary)
    return out


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"


def summary(state_file, out_md):
    st = read_state(state_file)
    ours = [k[len("run_"):] for k in st if k.startswith("run_")]
    rafael = ["rm7535-svreg-pool-l10-6ep-s0", "rm7535-svreg-pool-l100-6ep-s0", "rm7535-vicreg-6ep-s0"]
    wb = wandb_rows(ours + rafael)
    lines = ["# Slow SVReg pipeline: summary", "",
             f"Branch slow-svreg, commit {st.get('commit', '?')}; perf tier {st.get('perf', '?')}; "
             f"micro-batch {st.get('batch', '?')} clips (global 256); slow channels 16 of 128, slow_coeff 1.", "",
             "Probe: development mode (validation only; penalty / k chosen on one half of the valid trajectories, "
             "reported on the other half). Clean input, mean-pooled clip vector, mean R2 of alpha and zeta. "
             "No test-split number appears anywhere in this file.", "",
             "| run | epochs | ridge R2 [95% CI] | kNN R2 [95% CI] | val pooled std | slow / free ratio | val pooled erank | val pooled RankMe |",
             "|---|---|---|---|---|---|---|---|"]

    def row(label, epochs, probe_json, wb_entry):
        h = headline(probe_json) if probe_json else None
        if h is None and wb_entry.get("probe"):
            p = wb_entry["probe"]
            g = lambda m, s: p.get(f"headline/clean/mean/{m}/mean_r2{s}")
            h = {m: (g(m, ""), g(m, "_ci_low"), g(m, "_ci_high")) for m in ("ridge", "knn")}
        t = wb_entry.get("train", {})
        cell = lambda m: f"{fmt(h[m][0])} [{fmt(h[m][1])}, {fmt(h[m][2])}]" if h else "-"
        ratio = f"{fmt(t.get('val/slow_loss'), 2)} / {fmt(t.get('val/slow_loss_free'), 2)}" if "val/slow_loss" in t else "-"
        lines.append(f"| {label} | {epochs} | {cell('ridge')} | {cell('knn')} | {fmt(t.get('val/svreg_std_pooled'), 2)} | "
                     f"{ratio} | {fmt(t.get('repr/val_pooled/ctx/erank'), 1)} | {fmt(t.get('repr/val_pooled/ctx/rankme_centered'), 1)} |")

    for name in ours:
        epochs = st.get(f"epochs_{name}", "?")
        row(f"**{name}**" + (f" ({st[f'run_{name}']})" if st[f"run_{name}"] not in ("ok", "") else ""),
            epochs, st.get(f"probe_{name}"), wb.get(name, {}))
    for name in rafael:
        row(f"{name} (Rafael)", 6, None, wb.get(name, {}))
    if st.get("probe_reference"):
        row("two-scale seed0 (reference, same probe)", 30, st["probe_reference"], {})
    lines += ["", f"Screen choice: lambda = {st.get('best_lambda', '-')} "
                  f"(higher (ridge + kNN) / 2 on the validation half; ties go to the smaller lambda).", "",
              "Reading the columns: `val pooled std` is the SVReg floor's own diagnostic (target 1); "
              "`slow / free` is R_slow of the 16 slow channels against the same ratio of the other 112 "
              "(about 1 = no slowness, 0 = unchanged between windows); erank / RankMe are the effective dimensions "
              "of the clip vectors (RankMe only compares runs of one method).", "",
              f"Notes: {st.get('notes', '-')}"]
    Path(out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "find-probe":
        f = find_probe(*args)
        if f is None:
            sys.exit(1)
        print(f)
    elif cmd == "score":
        s = score(args[0])
        if s is None:
            sys.exit(f"{args[0]}: not a development-mode probe result with clean / mean ridge and kNN rows")
        print(" ".join(f"{v:.6f}" for v in s))
    elif cmd == "summary":
        summary(*args)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
