"""Tracked probe of a frozen encoder: one command, every number needed to compare encoders.

    scripts/launch_probe.sh --checkpoint checkpoints/<run>_<date>/ConvEncoder_<epoch>.pth [key=value ...]
    scripts/launch_probe.sh --seed 43                      # randomly initialised encoder (null reference)
    ... --noise 0,1.0        input-noise conditions to embed and evaluate (default: ft.noise_std, plus the
                             pretraining noise of the checkpoint when that differs)
    ... --shuffle-labels     control: every fit sees permuted training labels
    (without tmux / guard: uv run --no-sync python -m preventing_collapse.probe CONFIG ...)

What is computed, per input-noise condition, from embeddings of the frozen encoder that are stored once
(feature maps of all windows of the train / valid / test files, with their trajectory and parameters):

  headline   closed-form ridge and kNN regression on train-standardised features (fit on train, penalty / k
             chosen on valid per target, reported on the report split), for several poolings of the feature
             map, with 95 % intervals from a bootstrap over report-split TRAJECTORIES
  held-out   the same two probes on a seeded regrouping of the train + valid trajectories in which some
             (alpha, zeta) combinations are never seen by the fit (test-file trajectories are never used)

Report split (project brief: the test split is for the final evaluation only, never for tuning):
  default    development mode. The test files are not evaluated. The valid files are split by trajectory,
             within every (alpha, zeta) combination, into a half that selects the penalty / k and a half
             that is reported (`development_view`). Use this to compare checkpoints, poolings, criteria.
  --final    the final evaluation: selection on all valid files, reported on the test files. Run it once
             per encoder that goes into the report, after every choice has been made.
  sgd head   upstream's head optimisation re-run on raw and on standardised features
  features   effective rank, participation ratio, RankMe and per-dimension std of the probe features
  floor      the same ridge / kNN on per-channel mean and std of the RAW input clips, no encoder (cached per
             dataset and noise condition; `--raw-baseline-only` computes just this)
  upstream   `JepaFinetuner`'s own trained head (first condition only), for fidelity with the upstream
             protocol. Its score depends on the scale and offset of the features, not only on what they
             contain; do not rank methods by it.

Everything goes to `<head dir>/probe_results.json`, the wandb run summary and a wandb table; the run
(`job_type="probe"`, group of the pretraining run) records which checkpoint, pretraining run and git commit
the encoder came from. Embedding caches live in `<cache_path>/embeddings/<name>__noise<s>__<key>/`.
Details and the measured resolution of this probe: README, section "Probing".
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from physics_jepa.data import get_dataset  # noqa: E402
from physics_jepa.finetuner import JepaFinetuner  # noqa: E402
from physics_jepa.utils.hydra import compose  # noqa: E402

from . import probe_eval as PE  # noqa: E402
from .tracking import STEP_KEY, check_writable, group_from_checkpoint  # noqa: E402
from .train import check_dataset, check_wandb_login, describe_setup, start_guard_watchdog  # noqa: E402

CACHE_FORMAT = 2   # 2: feature maps + trajectory / parameter metadata of all windows, one file per split
COMPLETE_MARKER = "COMPLETE"
SPLITS = ("train", "valid", "test")
TARGETS = ("alpha", "zeta")  # order of `physical_params`: the HDF5 `scalars` keys in sorted order, without L


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def state_dict_sha256(state_dict):
    """Hash of the weights themselves (names, shapes, dtypes, values), independent of the file they came from."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        t = state_dict[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def dataset_fingerprint(data_dir, splits=("train", "valid", "test")):
    """Names and sizes of the HDF5 files of each split: a changed dataset gets a different cache key."""
    h = hashlib.sha256()
    for split in splits:
        files = sorted(p for p in (Path(data_dir) / "data" / split).glob("*.h*5"))
        for p in files:
            h.update(f"{split}/{p.name}:{p.stat().st_size};".encode())
    return h.hexdigest()


def embedding_key_info(cfg, encoder_sha256, data_fingerprint, noise_std):
    """Everything a stored embedding depends on. Changing any entry changes the cache key.

    Not covered, by design of what can be hashed cheaply:
      * the code that computes the embeddings, beyond CACHE_FORMAT: a change to the encoder's forward pass,
        the data pipeline (`physics_jepa/data.py`) or torch that alters the numbers without altering the
        weights needs a CACHE_FORMAT bump (or deleting the cache directory);
      * the dataset's content, beyond file names and sizes: a file rewritten in place with the same size
        is not noticed.
    """
    return {
        "format": CACHE_FORMAT,
        "encoder_sha256": encoder_sha256,
        "dataset_fingerprint": data_fingerprint,
        "dataset": {k: cfg.dataset.get(k, None) for k in ("name", "num_frames", "resolution", "offset", "num_chans", "num_examples")},
        "model": {"dims": list(cfg.model.dims), "num_res_blocks": list(cfg.model.num_res_blocks)},
        "noise_std": float(noise_std),
        # with input noise the stored embeddings are one random draw, which depends on the seed
        "seed_if_noisy": cfg.seed if float(noise_std) > 0 else None,
        "fields": None if cfg.ft.get("fields", None) is None else list(cfg.ft.fields),
    }


def repo_relative(path):
    """Paths inside the repository are stored relative to it (results files are meant to be committed)."""
    if path is None:
        return None
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def condition_name(noise_std):
    return "clean" if float(noise_std) == 0 else f"noise{float(noise_std):g}"


def cache_key(info):
    return hashlib.sha256(json.dumps(info, sort_keys=True, default=str).encode()).hexdigest()[:16]


def pretrain_provenance(checkpoint):
    """Where an encoder checkpoint came from: its run directory, the wandb run and the git commit that wrote it.

    Sources, in order: `last.pt` next to the checkpoint (wandb id; git commit for runs made after
    this was added), the run directory's `config.yaml`, and the local `wandb/*-<id>/files/config.yaml`
    of that run (git commit of older runs). Anything not found is None; nothing is guessed.
    """
    path = Path(checkpoint).resolve()
    info = {"checkpoint": repo_relative(path), "checkpoint_file_sha256": sha256_file(path), "run_dir": repo_relative(path.parent),
            "wandb": None, "git_commit": None, "git_dirty": None, "epoch_of_last_pt": None,
            "encoder_matches_last_pt": None, "seed": None, "perf": None, "train_run_name": None, "train_noise_std": None}
    last = path.parent / "last.pt"
    if last.is_file():
        try:
            state = torch.load(last, map_location="cpu", weights_only=False)
            info["wandb"] = state.get("wandb")
            info["epoch_of_last_pt"] = state.get("epoch") if state.get("step_in_epoch") is None else f"{state.get('epoch')} (step {state.get('step_in_epoch')})"
            git = state.get("git") or {}
            info["git_commit"], info["git_dirty"] = git.get("commit"), git.get("dirty")
            saved = state.get("components", {}).get("ConvEncoder")
            if saved is not None:
                mine = torch.load(path, map_location="cpu")
                info["encoder_matches_last_pt"] = state_dict_sha256(saved) == state_dict_sha256(mine)
        except Exception as e:  # provenance is bookkeeping: never fail the probe over it
            info["last_pt_error"] = f"{type(e).__name__}: {e}"
    cfg_file = path.parent / "config.yaml"
    if cfg_file.is_file():
        saved_cfg = yaml.safe_load(cfg_file.read_text()) or {}
        info["seed"], info["perf"] = saved_cfg.get("seed"), saved_cfg.get("perf")
        info["train_run_name"] = (saved_cfg.get("train") or {}).get("run_name")
        info["train_noise_std"] = (saved_cfg.get("train") or {}).get("noise_std")
    run_id = (info["wandb"] or {}).get("id")
    if run_id and info["git_commit"] is None:
        for cfg_path in sorted(REPO_ROOT.glob(f"wandb/*-{run_id}/files/config.yaml")):
            try:
                git = (yaml.safe_load(cfg_path.read_text()).get("git") or {}).get("value") or {}
                info["git_commit"], info["git_dirty"] = git.get("commit"), git.get("dirty")
                info["git_commit_source"] = str(cfg_path.relative_to(REPO_ROOT))
            except Exception:
                pass
    return info


def regression_metrics(pred, labels, stds):
    """Per-target metrics of standardised predictions / labels, (N, K) tensors. `stds` converts to original units."""
    pred, labels = torch.as_tensor(pred).double().cpu(), torch.as_tensor(labels).double().cpu()
    out = {}
    err2 = (pred - labels) ** 2
    out["mse_norm"] = err2.mean().item()
    for k, name in enumerate(TARGETS[: labels.shape[1]]):
        mse_norm = err2[:, k].mean().item()
        sst = ((labels[:, k] - labels[:, k].mean()) ** 2).sum().item()
        out[f"{name}/mse_norm"] = mse_norm
        out[f"{name}/mse"] = mse_norm * stds[k] ** 2
        out[f"{name}/rmse"] = (mse_norm ** 0.5) * stds[k]
        out[f"{name}/r2"] = 1.0 - err2[:, k].sum().item() / sst if sst > 0 else float("nan")
    return out


RAW_STATS_FORMAT = 1


def raw_statistic_features(stats):
    """Features of the no-encoder baseline from per-window input statistics.

    stats: (N, 2C) per-channel mean and standard deviation of the input clip over time and space (what
    `ProbeFinetuner.raw_statistics` stores). Returned: those, their log magnitude and their squares (N, 6C),
    so that a linear fit can use amplitudes on a linear, logarithmic or quadratic scale.
    """
    x = torch.as_tensor(stats).double()
    return torch.cat([x, torch.log(x.abs() + 1e-8), x ** 2], dim=1)


def evaluate_probes(data, poolings, head_cfg, shuffle_seed=None, n_boot=2000, seed=0, heldout_seed=0, log=print, with_sgd=True,
                    heldout_splits=("train", "valid")):
    """All probe numbers of one input condition from stored embeddings.

    data: {"train" | "valid" | "test": {"maps": (N, C, H, W) or (N, D), "labels": (N, 2) standardised,
           "params": (N, 2) raw (alpha, zeta), "traj": (N,) trajectory ids}}
    head_cfg: dict(lr, weight_decay, num_epochs, batch_size, accum_steps, min_lr, pooling) of the upstream head.
    shuffle_seed: not None = control run, every fit sees permuted fit labels.
    heldout_splits: the entries of `data` whose trajectories the held-out-combination analysis may regroup. Never
           the test files (project brief): ("train", "valid") for real data; `development_view` data holds only
           train and valid files, so all three of its entries may be used there.
    """
    y = {s: torch.as_tensor(d["labels"]).double() for s, d in data.items()}
    traj = {s: np.asarray(d["traj"]) for s, d in data.items()}
    y_fit = y["train"]
    if shuffle_seed is not None:
        y_fit = y_fit[torch.randperm(len(y_fit), generator=torch.Generator().manual_seed(shuffle_seed))]
    out = {"n_windows": {s: int(len(v)) for s, v in y.items()}, "n_trajectories": {s: len(set(t.tolist())) for s, t in traj.items()},
           "features": {}, "poolings": {}, "sgd_head": {}, "heldout_combinations": None}

    def both_probes(z_fit, y_fit_, z_valid, y_valid, z_test, y_test, traj_test, with_knn=True):
        res = {}
        pred, info = PE.ridge_probe(z_fit, y_fit_, z_valid, y_valid, z_test)
        res["ridge"] = {**info, "test": PE.summarize(pred, y_test, traj_test, TARGETS, n_boot, seed)}
        if with_knn:
            pred, info = PE.knn_probe(z_fit, y_fit_, z_valid, y_valid, z_test)
            res["knn"] = {**info, "test": PE.summarize(pred, y_test, traj_test, TARGETS, n_boot, seed)}
        return res

    features = {}
    for pooling in poolings:
        t0 = time.perf_counter()
        f = {s: PE.pool_features(d["maps"], pooling) for s, d in data.items()}
        features[pooling] = f
        std = PE.Standardizer(f["train"])                      # train statistics only
        z = {s: std(f[s]) for s in f}
        res = both_probes(z["train"], y_fit, z["valid"], y["valid"], z["test"], y["test"], traj["test"], with_knn=f["train"].shape[1] <= 8192)
        res["dim"] = int(f["train"].shape[1])
        out["poolings"][pooling] = res
        log(f"  probes on '{pooling}' features ({res['dim']}-d): {time.perf_counter() - t0:.1f} s")
        del z

    primary = head_cfg["pooling"] if head_cfg["pooling"] in features else poolings[0]
    f = features[primary]
    out["primary_pooling"] = primary
    for split in ("train", "test"):
        out["features"][split] = PE.feature_stats(f[split])

    # upstream's head optimisation on raw and on standardised features (same pooling as the upstream head)
    std = PE.Standardizer(f["train"])
    opt = {k: head_cfg[k] for k in ("lr", "weight_decay", "num_epochs", "batch_size", "accum_steps", "min_lr")} if with_sgd else {}
    for name, transform in (("raw", lambda x: x.float()), ("standardized", lambda x: std(x).float())) if with_sgd else ():
        t0 = time.perf_counter()
        head = PE.sgd_linear_head(transform(f["train"]), y_fit, seed=seed, **opt)
        with torch.no_grad():
            device = next(head.parameters()).device
            pred = {s: head(transform(f[s]).to(device)).double().cpu() for s in ("valid", "test")}
        out["sgd_head"][name] = {"valid_r2": PE.r2_per_target(pred["valid"], y["valid"]).tolist(),
                                 "test": PE.summarize(pred["test"], y["test"], traj["test"], TARGETS, n_boot, seed)}
        log(f"  sgd head on {name} '{primary}' features: {time.perf_counter() - t0:.1f} s")

    if shuffle_seed is None:
        # held-out parameter combinations: regroup the trajectories of `heldout_splits` (never the test files)
        splits = [s for s in heldout_splits if s in data]
        all_traj = np.concatenate([traj[s] for s in splits])
        all_y = torch.cat([y[s] for s in splits])
        all_params = np.concatenate([np.asarray(data[s]["params"]) for s in splits])
        combos = {}
        for t, p in zip(all_traj.tolist(), all_params.tolist()):
            combos.setdefault(t, tuple(p))
        split = PE.heldout_combination_split(combos, seed=heldout_seed)
        member = {name: np.isin(all_traj, split[name]) for name in ("fit", "valid", "test")}
        held = {"split": {k: v for k, v in split.items() if k not in ("fit", "valid", "test")},
                "n_trajectories": {k: len(split[k]) for k in ("fit", "valid", "test")},
                "n_windows": {k: int(member[k].sum()) for k in member}, "poolings": {}}
        held["split"]["test_trajectories"] = split["test"]
        held["split"]["valid_trajectories"] = split["valid"]
        for pooling in poolings:
            all_f = torch.cat([features[pooling][s] for s in splits])
            if all_f.shape[1] > 8192:
                continue   # the dual-form refit on the regrouped windows is not worth its cost here
            std = PE.Standardizer(all_f[member["fit"]])
            z = std(all_f)
            held["poolings"][pooling] = both_probes(z[member["fit"]], all_y[member["fit"]], z[member["valid"]], all_y[member["valid"]],
                                                    z[member["test"]], all_y[member["test"]], all_traj[member["test"]])
            del z
        out["heldout_combinations"] = held
    return out


def development_view(data, seed=0):
    """Development-mode data: the test files dropped, the valid files split in two by trajectory.

    Returns {"train": train, "valid": selection half, "test": reporting half} so that `evaluate_probes` runs
    unchanged; the "test" entry then holds VALID-file windows. The trajectories are ordered by (alpha, zeta)
    combination (seeded order within a combination) and every second one of that list is reported. A
    combination with several trajectories is therefore in both halves; one with a single trajectory is in
    one half only, so the halves do NOT in general cover the same combinations. The active_matter valid
    files hold 24 trajectories of 16 combinations (one file per combination, some with more than one
    trajectory): the halves are 12 + 12 trajectories and share only the combinations that have more
    than one trajectory; with one trajectory per combination they would share none.
    """
    traj = np.asarray(data["valid"]["traj"])
    params = np.asarray(data["valid"]["params"])
    combo_of = {}
    for t, p in zip(traj.tolist(), params.tolist()):
        combo_of.setdefault(t, tuple(float(v) for v in p))
    rng = np.random.default_rng(seed)
    ordered = sorted(combo_of, key=lambda t: (combo_of[t], t))
    ranks = dict(zip(ordered, rng.permutation(len(ordered)).tolist()))
    ordered.sort(key=lambda t: (combo_of[t], ranks[t]))
    report = set(ordered[1::2])
    in_report = np.isin(traj, list(report))

    def subset(d, mask):
        return {k: (v[mask] if hasattr(v, "__len__") and len(v) == len(mask) else v) for k, v in d.items()}

    return {"train": data["train"], "valid": subset(data["valid"], ~in_report), "test": subset(data["valid"], in_report)}


def results_rows(results):
    """Flat rows (one per evaluation x condition x pooling x method) for printing and for the wandb table."""
    rows = []
    reported = results.get("report_split", "test")   # "test", or the reporting half of valid in development mode

    def add(condition, evaluation, pooling, method, test, selected=""):
        row = {"condition": condition, "evaluation": evaluation, "pooling": pooling, "method": method, "selected": str(selected)}
        for name in list(TARGETS) + ["mean"]:
            row[f"{name}_r2"] = test[name]["r2"]
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = test[name]["ci95"]
            row[f"{name}_mse_norm"] = test[name].get("mse_norm")   # MSE of the standardised target ("mean": of both)
        row["mse_norm"] = test["mse_norm"]
        row["n_trajectories"] = test["n_trajectories"]
        rows.append(row)

    for condition, res in results["conditions"].items():
        raw = res.get("raw_statistics")
        if raw:   # the floor: what input amplitudes alone give, without any encoder
            for method in ("ridge", "knn"):
                add(condition, reported, "-", f"{method}, raw input statistics (no encoder)", raw["poolings"]["mean"][method]["test"])
            if raw.get("heldout_combinations"):
                for method in ("ridge", "knn"):
                    add(condition, "held-out combinations", "-", f"{method}, raw input statistics (no encoder)",
                        raw["heldout_combinations"]["poolings"]["mean"][method]["test"])
        for pooling, by_method in res["poolings"].items():
            for method in ("ridge", "knn"):
                if method in by_method:
                    add(condition, reported, pooling, method, by_method[method]["test"],
                        by_method[method].get("selected_lambda", by_method[method].get("selected_k")))
        for name, r in res["sgd_head"].items():
            add(condition, reported, res["primary_pooling"], f"sgd head, {name} features", r["test"])
        if res.get("heldout_combinations"):
            for pooling, by_method in res["heldout_combinations"]["poolings"].items():
                for method in ("ridge", "knn"):
                    add(condition, "held-out combinations", pooling, method, by_method[method]["test"],
                        by_method[method].get("selected_lambda", by_method[method].get("selected_k")))
    if results.get("upstream_head"):
        add(results["upstream_head"]["condition"], reported, results["upstream_head"]["pooling"],
            "upstream trained head (scale-confounded)", results["upstream_head"]["test"])
    return rows


def summary_key_prefix(row):
    """wandb summary prefix of one `results_rows` row: <headline|heldout>/<condition>/<pooling>/<method>."""
    prefix = f"{'heldout' if row['evaluation'] == 'held-out combinations' else 'headline'}/{row['condition']}/{row['pooling']}/{row['method'].split(',')[0].split(' (')[0].replace(' ', '_')}"
    if row["method"].startswith("sgd head"):
        prefix += "_" + row["method"].split(", ")[1].split(" ")[0]
    if "raw input statistics" in row["method"]:
        prefix = prefix.replace("/-/", "/raw_statistics/")
    return prefix


def rows_summary(rows):
    """The probe scores of the wandb run summary: per row and target (alpha, zeta, mean) the R2 with its interval
    and the normalised MSE, e.g. `headline/clean/mean/ridge/alpha_mse_norm`. scripts/svreg_results.py reads these."""
    summary = {}
    for r in rows:
        prefix = summary_key_prefix(r)
        for t in list(TARGETS) + ["mean"]:
            summary[f"{prefix}/{t}_r2"] = r[f"{t}_r2"]
            summary[f"{prefix}/{t}_r2_ci_low"], summary[f"{prefix}/{t}_r2_ci_high"] = r[f"{t}_ci_low"], r[f"{t}_ci_high"]
            if r.get(f"{t}_mse_norm") is not None:
                summary[f"{prefix}/{t}_mse_norm"] = r[f"{t}_mse_norm"]
    return summary


def format_rows(rows):
    lines = [f"{'condition':10s} {'evaluation':22s} {'pooling':8s} {'method':40s} {'alpha R2 [95% CI]':>24s} {'zeta R2 [95% CI]':>24s} {'mean R2 [95% CI]':>24s}"]
    for r in rows:
        cells = [f"{r[f'{t}_r2']:+.3f} [{r[f'{t}_ci_low']:+.3f}, {r[f'{t}_ci_high']:+.3f}]" for t in list(TARGETS) + ["mean"]]
        lines.append(f"{r['condition']:10s} {r['evaluation']:22s} {r['pooling']:8s} {r['method']:40s} " + " ".join(f"{c:>24s}" for c in cells))
    return "\n".join(lines)


class ProbeFinetuner(JepaFinetuner):
    """`JepaFinetuner` + stored feature maps with trajectory metadata, the probes of `probe_eval`, provenance."""

    job_type = "probe"  # read by BaseFinetuner.train for init_run

    def __init__(self, cfg, trained_model_path=None, shuffle_labels=False, noise_conditions=None,
                 poolings=("mean", "meanstd", "grid2", "grid7"), n_boot=2000, heldout_seed=0, final=False):
        super().__init__(cfg, trained_model_path=trained_model_path)
        # final=False: development mode, nothing is evaluated on the test files (see the module docstring)
        self.final = final
        self.report_split = "test" if final else "valid-half"
        self.heldout_splits = ("train", "valid") if final else ("train", "valid", "test")
        self.shuffle_labels = shuffle_labels
        self.noise_conditions = [float(n) for n in (noise_conditions or [cfg.ft.get("noise_std", 0.0)])]
        self.poolings = list(poolings)
        self.n_boot, self.heldout_seed = n_boot, heldout_seed
        self.encoder_sha256 = None
        self.probe_info = {}
        self._data = {}      # condition name -> {split: arrays}
        self._caches = {}
        self._splits = {}    # what the upstream head is trained / evaluated on
        self._head = None
        self.results = None

    # ---- encoder ----

    def load_model(self):
        if self.trained_model_path is None:
            # make the random encoder a function of the seed alone, not of how many random numbers
            # were drawn before this call (upstream builds it wherever the generator happens to be)
            torch.manual_seed(self.seed)
        encoder = super().load_model()
        digest = state_dict_sha256(encoder.state_dict())
        if self.encoder_sha256 is not None and digest != self.encoder_sha256:
            raise RuntimeError("the encoder weights changed between two load_model() calls of one probe run")
        self.encoder_sha256 = digest
        return encoder

    def _model_inference(self, ctx, encoder):
        """The raw (B, C, H, W) feature map: pooling happens after storage, so one cache serves every probe."""
        with torch.no_grad():
            maps = encoder(ctx)
            if torch.isnan(maps).any():
                raise ValueError(f"NaN values detected in encoded context. Shape: {maps.shape}")
        return maps

    def _head_input(self, maps):
        """What upstream's `_model_inference` would have stored for its head, derived from the maps."""
        maps = torch.as_tensor(maps)
        if self.cfg.ft.get("use_attentive_pooling", False):
            return maps.flatten(2).transpose(1, 2).contiguous().numpy()          # (N, tokens, C)
        if self.cfg.ft.get("pooling", "mean") == "mean":
            return PE.pool_features(maps, "mean").numpy()
        return maps.numpy()

    # ---- embeddings ----

    def embed_split(self, split, noise_std, encoder, max_batches=None):
        """Feature maps of every window of one split, in dataset order, with trajectory and parameter metadata."""
        cfg = self.cfg
        dataset = get_dataset(cfg.dataset.name, cfg.dataset.num_frames, split=split, resolution=cfg.dataset.get("resolution", None),
                              offset=cfg.dataset.get("offset", None), noise_std=noise_std)
        loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.ft.batch_size, shuffle=False, num_workers=4)
        maps, labels, params = [], [], []
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            params.append(batch[self.label_name].clone().float().numpy())
            enc, lab = self.inference_step(batch, encoder)       # upstream: device, padding, label standardisation
            maps.append(enc.detach().float().cpu().numpy())
            labels.append(lab.detach().float().cpu().numpy())
        n = sum(len(m) for m in maps)
        index = dataset.index[:n]                                # (file name, trajectory index in the file, first frame)
        return {"maps": np.concatenate(maps), "labels": np.concatenate(labels), "params": np.concatenate(params),
                "traj": np.array([f"{split}/{f}#{o}" for f, o, _ in index]), "t0": np.array([t for _, _, t in index], dtype=np.int64)}

    def embed_condition(self, noise_std):
        """Embeddings of train / valid / test for one input-noise level, from the cache or computed and cached."""
        import os
        cfg = self.cfg
        if self.encoder_sha256 is None:
            self.load_model()  # cheap; only to learn which weights this run is about
        data_dir = Path(os.environ["THE_WELL_DATA_DIR"]) / cfg.dataset.name
        key_info = embedding_key_info(cfg, self.encoder_sha256, dataset_fingerprint(data_dir), noise_std)
        max_batches = {"train": cfg.ft.get("num_train_steps", None), "valid": cfg.ft.get("num_val_steps", None), "test": cfg.ft.get("num_val_steps", None)}
        key_info["max_batches"] = max_batches if any(v is not None for v in max_batches.values()) else None   # smoke tests only
        key_info["batch_size_if_truncated"] = int(cfg.ft.batch_size) if key_info["max_batches"] else None
        key = cache_key(key_info)
        if self.trained_model_path is not None:
            ckpt = Path(self.trained_model_path)
            label = f"{ckpt.parent.name}__{ckpt.stem}"
        else:
            label = f"randominit-seed{self.seed}"
        cache_dir = Path(cfg.cache_path) / "embeddings" / f"{label}__{condition_name(noise_std)}__{key}"
        marker = cache_dir / COMPLETE_MARKER
        hit = marker.is_file()
        if cache_dir.exists() and not hit:
            print(f"embedding cache {cache_dir} is incomplete (no {COMPLETE_MARKER} marker): discarding it", flush=True)
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"embedding cache [{condition_name(noise_std)}]: {cache_dir} ({'hit' if hit else 'miss, computing'})", flush=True)
        t0 = time.perf_counter()
        if not hit:
            encoder = self.load_model()
            for p in encoder.parameters():
                p.requires_grad = False
            encoder.to(self.rank)
            for i, split in enumerate(SPLITS):
                torch.manual_seed(self.seed + 1000 * (i + 1))    # the input noise of a split depends on the seed only
                arrays = self.embed_split(split, noise_std, encoder, max_batches[split])
                with h5py.File(cache_dir / f"{split}.h5", "w") as f:
                    for name, value in arrays.items():
                        f.create_dataset(name, data=value.astype("S") if value.dtype.kind == "U" else value)
                print(f"  {split}: {len(arrays['maps'])} windows, {len(set(arrays['traj'].tolist()))} trajectories, map {arrays['maps'].shape[1:]}", flush=True)
            del encoder
            torch.cuda.empty_cache()
            (cache_dir / "key.json").write_text(json.dumps(key_info, indent=2, default=str))
            marker.write_text(f"written {time.strftime('%Y-%m-%d %H:%M:%S')}, {time.perf_counter() - t0:.0f} s\n")
        data = {}
        for split in SPLITS:
            with h5py.File(cache_dir / f"{split}.h5", "r", locking=False) as f:
                data[split] = {name: (f[name][:].astype("U") if f[name].dtype.kind == "S" else f[name][:]) for name in f}
        self._caches[condition_name(noise_std)] = {"dir": repo_relative(cache_dir), "key": key, "hit": hit,
                                                   "seconds": time.perf_counter() - t0, "key_info": key_info}
        return data

    def raw_statistics(self, noise_std):
        """Per-window mean and std of every input channel, for the no-encoder baseline; cached per dataset / noise.

        The windows, their order and (with a seed) their input noise are the ones `embed_condition` uses. The
        cache key does not involve an encoder: one cache serves every probe of this dataset and condition.
        """
        import os
        from physics_jepa.utils.data_utils import normalize_labels
        cfg = self.cfg
        data_dir = Path(os.environ["THE_WELL_DATA_DIR"]) / cfg.dataset.name
        max_batches = {"train": cfg.ft.get("num_train_steps", None), "valid": cfg.ft.get("num_val_steps", None), "test": cfg.ft.get("num_val_steps", None)}
        key_info = {"format": RAW_STATS_FORMAT, "dataset_fingerprint": dataset_fingerprint(data_dir),
                    "dataset": {k: cfg.dataset.get(k, None) for k in ("name", "num_frames", "resolution", "offset", "num_chans")},
                    "noise_std": float(noise_std), "seed_if_noisy": cfg.seed if float(noise_std) > 0 else None,
                    "max_batches": max_batches if any(v is not None for v in max_batches.values()) else None,
                    "batch_size_if_truncated": int(cfg.ft.batch_size) if any(v is not None for v in max_batches.values()) else None}
        cache_dir = Path(cfg.cache_path) / "raw_statistics" / f"{cfg.dataset.name}__{condition_name(noise_std)}__{cache_key(key_info)}"
        marker = cache_dir / COMPLETE_MARKER
        hit = marker.is_file()
        if cache_dir.exists() and not hit:
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"raw input statistics [{condition_name(noise_std)}]: {cache_dir} ({'hit' if hit else 'miss, computing'})", flush=True)
        t0 = time.perf_counter()
        if not hit:
            for i, split in enumerate(SPLITS):
                torch.manual_seed(self.seed + 1000 * (i + 1))    # as embed_condition: the same input noise
                dataset = get_dataset(cfg.dataset.name, cfg.dataset.num_frames, split=split, resolution=cfg.dataset.get("resolution", None),
                                      offset=cfg.dataset.get("offset", None), noise_std=noise_std)
                loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.ft.batch_size, shuffle=False, num_workers=4)
                stats, labels, params = [], [], []
                for b, batch in enumerate(loader):
                    if max_batches[split] is not None and b >= max_batches[split]:
                        break
                    ctx = batch["context"].double()                                   # (B, C, T, H, W)
                    stats.append(torch.cat([ctx.mean(dim=(2, 3, 4)), ctx.std(dim=(2, 3, 4))], dim=1).float().numpy())
                    params.append(batch[self.label_name].clone().float().numpy())
                    labels.append(normalize_labels(batch[self.label_name].clone(), stats=self.label_stats).float().numpy())
                n = sum(len(x) for x in stats)
                index = dataset.index[:n]
                with h5py.File(cache_dir / f"{split}.h5", "w") as f:
                    f.create_dataset("stats", data=np.concatenate(stats))
                    f.create_dataset("labels", data=np.concatenate(labels))
                    f.create_dataset("params", data=np.concatenate(params))
                    f.create_dataset("traj", data=np.array([f"{split}/{fn}#{o}" for fn, o, _ in index]).astype("S"))
                print(f"  {split}: {n} windows", flush=True)
            (cache_dir / "key.json").write_text(json.dumps(key_info, indent=2, default=str))
            marker.write_text(f"written {time.strftime('%Y-%m-%d %H:%M:%S')}, {time.perf_counter() - t0:.0f} s\n")
        data = {}
        for split in SPLITS:
            with h5py.File(cache_dir / f"{split}.h5", "r", locking=False) as f:
                data[split] = {"stats": f["stats"][:], "labels": f["labels"][:], "params": f["params"][:], "traj": f["traj"][:].astype("U")}
        info = {"dir": repo_relative(cache_dir), "hit": hit, "seconds": time.perf_counter() - t0, "key_info": key_info}
        return data, info

    def evaluate_raw_statistics(self, noise_std):
        """Ridge / kNN on the raw input statistics: the floor every encoder probe has to be read against."""
        data, info = self.raw_statistics(noise_std)
        data = self._view(data)
        channel_std = torch.as_tensor(data["train"]["stats"]).double()
        n_chan = channel_std.shape[1] // 2
        feats = {s: {"maps": raw_statistic_features(d["stats"]).float(), "labels": d["labels"], "params": d["params"], "traj": d["traj"]}
                 for s, d in data.items()}
        res = evaluate_probes(feats, ["mean"], {"pooling": "mean"}, shuffle_seed=self.seed if self.shuffle_labels else None,
                              n_boot=self.n_boot, seed=self.seed, heldout_seed=self.heldout_seed, log=lambda m: None, with_sgd=False,
                              heldout_splits=self.heldout_splits)
        return {"features": "per-channel mean and std of the input clip over time and space, their log magnitude and squares",
                "dim": int(feats["train"]["maps"].shape[1]), "cache": info,
                "input_channel_std_mean": channel_std[:, n_chan:].mean(0).tolist(),      # mean over windows of the per-window std
                "poolings": res["poolings"], "heldout_combinations": res["heldout_combinations"]}

    def _view(self, data):
        """All three splits in final mode; `development_view` (no test files) otherwise."""
        return data if self.final else development_view(data, seed=0)

    def get_embeddings(self):
        """Called by `BaseFinetuner.train`: the arrays upstream's head is trained and validated on (first condition)."""
        noise = self.noise_conditions[0]
        self.cfg.ft.noise_std = noise
        data = self._view(self.embed_condition(noise))
        self._data[condition_name(noise)] = data

        # from here on the run must not depend on whether the embeddings were computed or read back
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        train_y = data["train"]["labels"]
        if self.shuffle_labels:
            train_y = train_y[torch.randperm(len(train_y), generator=torch.Generator().manual_seed(self.seed)).numpy()]
            print("CONTROL RUN: training labels are permuted; valid / test labels are the true ones", flush=True)
        self._splits = {"train": (self._head_input(data["train"]["maps"]), train_y),
                        "val": (self._head_input(data["valid"]["maps"]), data["valid"]["labels"]),
                        "test": (self._head_input(data["test"]["maps"]), data["test"]["labels"])}
        provenance = pretrain_provenance(self.trained_model_path) if self.trained_model_path is not None else None
        self.probe_info = {
            "random_init": self.trained_model_path is None,
            "shuffle_labels": self.shuffle_labels,
            "encoder_sha256": self.encoder_sha256,
            "pretrain": provenance,
            "noise_conditions": self.noise_conditions,
            "poolings": self.poolings,
            "final": self.final,
            "report_split": self.report_split,
            "embedding_cache": dict(self._caches),
            "map_shape": list(data["train"]["maps"].shape[1:]),
            "num_examples": {k: int(len(v[0])) for k, v in self._splits.items()},
            "targets": list(TARGETS),
            "label_stats": {k: list(v) for k, v in self.label_stats.items()},
            "upstream_head": {"type": "attentive" if self.cfg.ft.get("use_attentive_pooling", False) else self.cfg.ft.head_type,
                              "pooling": "attentive" if self.cfg.ft.get("use_attentive_pooling", False) else self.cfg.ft.get("pooling", "mean"),
                              "condition": condition_name(noise)},
        }
        self.tracker.update_config({"probe": self.probe_info})
        return self._splits["train"][0], train_y, self._splits["val"][0], self._splits["val"][1]

    # ---- upstream head: per-epoch metrics ----

    def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        self._head, self._out_path, self._accum = model_components[-1], out_path, grad_accum_steps
        start = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        if self.tracker.active:
            self.tracker.run.define_metric("probe/*", step_metric=STEP_KEY)
            self.tracker.update_config({"probe": {**self.probe_info, "head_dir": repo_relative(out_path),
                                                  "num_head_params": sum(p.numel() for p in self._head.parameters())}})
        return start

    @torch.no_grad()
    def _predict(self, x, batch_size=4096):
        head = self._head
        was_training = head.training
        head.eval()
        out = [head(torch.as_tensor(x[i:i + batch_size]).to(self.rank)).float().cpu() for i in range(0, len(x), batch_size)]
        head.train(was_training)
        return torch.cat(out)

    def evaluate(self, splits=("train", "val", "test")):
        stds = self.label_stats["stds"]
        return {s: regression_metrics(self._predict(self._splits[s][0]), torch.as_tensor(self._splits[s][1]), stds) for s in splits}

    def val(self, model_components, loss_fn, epoch):
        out = super().val(model_components, loss_fn, epoch)  # upstream's val/loss row
        if self._splits and self.cfg.ft.task == "regression":
            metrics = self.evaluate(("train", "val"))  # the test split is only evaluated once, at the end
            row = {f"probe/upstream_head/{s}/{k}": v for s, m in metrics.items() for k, v in m.items()}
            row.update({STEP_KEY: self.tracker.global_step, "probe/epoch": epoch})
            self.tracker.log(row)
        return out

    # ---- everything ----

    def train(self):
        t_start = time.perf_counter()
        super().train()                                   # wandb run, first condition's embeddings, upstream head
        if self.cfg.ft.task != "regression" or not self._splits:
            return
        cfg, stds = self.cfg, self.label_stats["stds"]
        first = condition_name(self.noise_conditions[0])
        test_x, test_y = self._splits["test"]
        test_traj = self._data[first]["test"]["traj"]
        results = {
            "upstream_head": {
                "note": "upstream protocol; depends on feature scale / offset (unstandardised features, lr schedule ends before convergence)",
                "condition": first, "pooling": self.probe_info["upstream_head"]["pooling"],
                "final": self.evaluate(),
                "test": PE.summarize(self._predict(test_x), test_y, test_traj, TARGETS, self.n_boot, self.seed),
            },
            "baseline_train_mean": {}, "conditions": {},
            "report_split": self.report_split,   # in development mode the "test" entries hold the valid reporting half
        }
        mean_pred = torch.as_tensor(self._splits["train"][1]).double().mean(0, keepdim=True)
        for split, (x, y) in self._splits.items():
            results["baseline_train_mean"][split] = regression_metrics(mean_pred.expand(len(y), -1), torch.as_tensor(y), stds)

        head_cfg = dict(lr=float(cfg.ft.lr), weight_decay=float(cfg.ft.get("weight_decay", 0.01)), num_epochs=int(cfg.ft.num_epochs),
                        batch_size=int(cfg.ft.batch_size), accum_steps=int(self._accum), min_lr=float(cfg.ft.get("min_lr", 1e-6)),
                        pooling=cfg.ft.get("pooling", "mean"))
        for noise in self.noise_conditions:
            name = condition_name(noise)
            if name not in self._data:
                self._data[name] = self._view(self.embed_condition(noise))
            print(f"evaluating condition '{name}' (input noise std {noise:g})", flush=True)
            t0 = time.perf_counter()
            res = evaluate_probes(self._data[name], self.poolings, head_cfg, shuffle_seed=self.seed if self.shuffle_labels else None,
                                  n_boot=self.n_boot, seed=self.seed, heldout_seed=self.heldout_seed,
                                  log=lambda m: print(m, flush=True), heldout_splits=self.heldout_splits)
            res["raw_statistics"] = self.evaluate_raw_statistics(noise)
            res["noise_std"], res["seconds"] = noise, time.perf_counter() - t0
            results["conditions"][name] = res
            del self._data[name]                          # the maps of one condition are over a gigabyte
        self.cleanup_embedding_files()
        results["seconds_total"] = time.perf_counter() - t_start
        self.probe_info["embedding_cache"] = dict(self._caches)
        self.results = results
        rows = results_rows(results)

        out_dir = Path(self._out_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.probe_info["head_dir"] = repo_relative(out_dir)
        (out_dir / "probe_results.json").write_text(json.dumps({"probe": self.probe_info, "results": results, "table": rows}, indent=1, default=str))
        if self.tracker.active:
            import wandb
            summary = {"probe_seconds": results["seconds_total"], **rows_summary(rows)}
            for cname, res in results["conditions"].items():
                for split, stats in res["features"].items():
                    summary.update({f"features/{cname}/{split}/{k}": v for k, v in stats.items()})
            for split, m in results["upstream_head"]["final"].items():
                summary.update({f"upstream_head/{split}/{k}": v for k, v in m.items()})
            for split, m in results["baseline_train_mean"].items():
                summary.update({f"baseline_train_mean/{split}/{k}": v for k, v in m.items()})
            self.tracker.run.summary.update(summary)
            columns = list(rows[0].keys())
            self.tracker.run.log({"probe/results_table": wandb.Table(columns=columns, data=[[r[c] for c in columns] for r in rows])})
            self.tracker.update_config({"probe": self.probe_info})

        who = "random init" if self.trained_model_path is None else repo_relative(self.trained_model_path)
        print(f"\nprobe results ({who}{', SHUFFLED LABELS' if self.shuffle_labels else ''}); R2 on the {self.report_split} split, 95 % interval from a "
              f"bootstrap over {results['upstream_head']['test']['n_trajectories']} {self.report_split} trajectories", flush=True)
        print(format_rows(rows), flush=True)
        for cname, res in results["conditions"].items():
            fs = res["features"]["train"]
            print(f"features [{cname}, '{res['primary_pooling']}', train]: erank {fs['erank']:.2f} of {fs['dim']}, participation ratio {fs['pr']:.2f}, "
                  f"std mean {fs['std_mean']:.4g} min {fs['std_min']:.4g}, median |mean|/std {fs['abs_mean_over_std_median']:.2f}", flush=True)
        base = results["baseline_train_mean"]["test"]
        print(f"predict-the-training-mean baseline, {self.report_split}: mse_norm {base['mse_norm']:.4f} (R2 {base['alpha/r2']:+.4f} / {base['zeta/r2']:+.4f})", flush=True)
        print(f"written to {repo_relative(out_dir / 'probe_results.json')}  ({results['seconds_total']:.0f} s)", flush=True)


def default_run_name(cfg, checkpoint, shuffle_labels):
    head = "attentive" if cfg.ft.get("use_attentive_pooling", False) else f"{cfg.ft.head_type}-{cfg.ft.get('pooling', 'mean')}"
    if checkpoint is None:
        source = f"randominit-seed{cfg.seed}"
    else:
        p = Path(checkpoint)
        source = f"{group_from_checkpoint(p)}-{p.stem}"
    return f"probe-{head}-{source}{'-shuffled-labels' if shuffle_labels else ''}"


def encoder_file_from(checkpoint):
    """--checkpoint may be a resume checkpoint (last.pt): its encoder weights are written next to it once.

    Runs that end before the first train.save_every epoch have no ConvEncoder_<epoch>.pth of their own.
    """
    path = Path(checkpoint)
    if not path.is_file():
        return path
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return path
    if not (isinstance(state, dict) and "components" in state and "ConvEncoder" in state["components"]):
        return path
    where = "" if state.get("step_in_epoch") is None else f"-step{state['step_in_epoch']}"
    out = path.with_name(f"ConvEncoder_from-{path.stem.replace('.', '-')}-epoch{state['epoch']}{where}.pth")
    if not out.is_file():
        tmp = out.with_suffix(".tmp")
        torch.save(state["components"]["ConvEncoder"], tmp)
        tmp.rename(out)
    return out


def check_checkpoint(cfg, checkpoint):
    """Fail before anything heavy starts if the checkpoint is not an encoder state_dict for this model."""
    from physics_jepa.model import get_model_and_loss_cnn
    path = Path(checkpoint)
    if not path.is_file():
        raise SystemExit(f"checkpoint {path} does not exist")
    try:
        state = torch.load(path, map_location="cpu")
    except Exception as e:
        raise SystemExit(f"cannot read checkpoint {path}: {type(e).__name__}: {e}")
    if not isinstance(state, dict) or "components" in state:
        raise SystemExit(f"{path} is not an encoder state_dict (pass ConvEncoder_<epoch>.pth; a last.pt is converted by --checkpoint)")
    encoder, _, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans)
    try:
        encoder.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    except RuntimeError as e:
        raise SystemExit(f"{path} does not fit the encoder of this config: {str(e)[:500]}")


def parse_noise_list(text):
    try:
        values = [float(v) for v in text.split(",") if v.strip() != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated numbers such as 0,1.0, got {text!r}")
    if not values or any(v < 0 for v in values):
        raise argparse.ArgumentTypeError(f"expected non-negative noise levels, got {text!r}")
    return values


def parse_pooling_list(text):
    values = [v.strip() for v in text.split(",") if v.strip()]
    unknown = [v for v in values if v not in PE.POOLINGS]
    if not values or unknown:
        raise argparse.ArgumentTypeError(f"unknown pooling(s) {unknown or text!r}; known: {', '.join(PE.POOLINGS)}")
    return values


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=str)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--checkpoint", "--trained_model_path", dest="checkpoint", type=str, default=None,
                        help="encoder state_dict (ConvEncoder_<epoch>.pth); omit to probe a randomly initialised encoder")
    parser.add_argument("--seed", type=int, default=42, help="as upstream's finetune.py")
    parser.add_argument("--shuffle-labels", action="store_true", help="control run: permute the training labels")
    # comma-separated single values: a list option (nargs) would swallow the config overrides that follow it
    parser.add_argument("--noise", type=parse_noise_list, default=None, metavar="STD[,STD...]",
                        help="input-noise conditions, e.g. 0,1.0; the first one is also what the upstream head is trained on "
                             "(default: ft.noise_std, plus the checkpoint's pretraining noise when that differs)")
    parser.add_argument("--poolings", type=parse_pooling_list, default=["mean", "meanstd", "grid2", "grid7"], metavar="NAME[,NAME...]",
                        help=f"poolings of the feature map to probe, from {','.join(PE.POOLINGS)} "
                             "(flatten: 25088-d, dual-form ridge, minutes of linear algebra)")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples of the test trajectories")
    parser.add_argument("--heldout-seed", type=int, default=0, help="seed of the held-out-combination split")
    parser.add_argument("--name", type=str, default=None, help="run name (default: derived from head and checkpoint)")
    parser.add_argument("--dry_run", action="store_true", help="upstream flag: no wandb")
    parser.add_argument("--final", action="store_true",
                        help="final evaluation on the TEST files (project brief: only once, after all choices). "
                             "Default: development mode, reported on a held-back half of the valid files")
    parser.add_argument("--raw-baseline-only", action="store_true",
                        help="only compute the no-encoder baseline (ridge / kNN on raw input statistics) for the --noise "
                             "conditions, print it and write <out_path>/raw-statistics-baseline_<date>/raw_statistics.json; no wandb run")
    parser.add_argument("--preflight", action="store_true", help="run the start-up checks and exit")
    return parser


ENCODER_SHAPE_KEYS = (("model", "dims"), ("model", "num_res_blocks"), ("dataset", "num_frames"))


def adopt_encoder_shape(cfg, checkpoint, overrides=()):
    """Take the encoder's width, depth and frame count from the `config.yaml` saved next to the checkpoint.

    A probe is started from the reference config, which describes the reference encoder; a wider
    encoder or one trained on 16 frames would not load into it. Keys given as overrides on the
    command line win. Changes `cfg` in place and returns one line per changed key.
    """
    saved = Path(checkpoint).parent / "config.yaml"
    if not saved.is_file():
        return []
    saved_cfg = yaml.safe_load(saved.read_text()) or {}
    given = {o.lstrip("+").split("=", 1)[0] for o in overrides}
    lines = []
    for section, key in ENCODER_SHAPE_KEYS:
        value = (saved_cfg.get(section) or {}).get(key)
        current = OmegaConf.to_container(cfg[section])[key] if key in cfg[section] else None
        if value is None or f"{section}.{key}" in given or value == current:
            continue
        cfg[section][key] = value
        lines.append(f"{section}.{key}: {current} -> {value} (from {saved})")
    return lines


def main():
    args = build_parser().parse_intermixed_args()

    # same config handling as physics_jepa/finetune.py
    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    cfg.seed = args.seed
    if cfg.model.objective != "jepa":
        raise SystemExit(f"this entry point probes JEPA encoders; model.objective is {cfg.model.objective!r}")
    if args.checkpoint is not None:
        args.checkpoint = str(encoder_file_from(args.checkpoint))
        for line in adopt_encoder_shape(cfg, args.checkpoint, args.overrides):
            print(line, flush=True)
    noise = args.noise
    if noise is None:
        noise = [float(cfg.ft.get("noise_std", 0.0))]
        if args.checkpoint is not None:
            saved = Path(args.checkpoint).parent / "config.yaml"
            pretrain_noise = ((yaml.safe_load(saved.read_text()) or {}).get("train") or {}).get("noise_std") if saved.is_file() else None
            if pretrain_noise is not None and float(pretrain_noise) not in noise:
                noise.append(float(pretrain_noise))
    cfg.ft.run_name = args.name or default_run_name(cfg, args.checkpoint, args.shuffle_labels) + ("-final" if args.final else "")

    try:
        check_writable(cfg.out_path)
        check_writable(cfg.cache_path)
    except RuntimeError as e:
        raise SystemExit(str(e))
    check_dataset(cfg)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; the upstream trainer requires a GPU")
    if args.checkpoint is not None:
        check_checkpoint(cfg, args.checkpoint)
    check_wandb_login(cfg)
    if args.preflight:
        for line in describe_setup(cfg):
            if not line.strip().startswith("resume:"):
                print(line)
        print(f"  cache:     {Path(cfg.cache_path) / 'embeddings'}")
        print(f"  encoder:   {args.checkpoint or f'random initialisation (seed {args.seed})'}")
        print(f"  run name:  {cfg.ft.run_name}")
        print(f"  input noise conditions: {noise}; poolings: {args.poolings}")
        return
    Path(cfg.out_path).mkdir(parents=True, exist_ok=True)
    start_guard_watchdog()

    finetuner = ProbeFinetuner(cfg, trained_model_path=args.checkpoint, shuffle_labels=args.shuffle_labels, noise_conditions=noise,
                               poolings=args.poolings, n_boot=args.n_boot, heldout_seed=args.heldout_seed, final=args.final)
    print(f"report split: {finetuner.report_split}" + (" (FINAL evaluation on the test files)" if args.final else
          " (development mode: test files not evaluated; pass --final for the final evaluation)"), flush=True)
    if args.raw_baseline_only:
        conditions = {condition_name(n): {"raw_statistics": finetuner.evaluate_raw_statistics(n), "poolings": {}, "sgd_head": {},
                                          "primary_pooling": "-", "noise_std": n} for n in noise}
        rows = results_rows({"conditions": conditions, "upstream_head": None, "report_split": finetuner.report_split})
        out_dir = Path(cfg.out_path) / f"raw-statistics-baseline_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "raw_statistics.json").write_text(json.dumps({"conditions": conditions, "table": rows, "seed": cfg.seed, "report_split": finetuner.report_split}, indent=1, default=str))
        print(format_rows(rows), flush=True)
        for name, c in conditions.items():
            print(f"input per-channel std [{name}] (mean over training windows): {[round(v, 3) for v in c['raw_statistics']['input_channel_std_mean']]}", flush=True)
        print(f"written to {repo_relative(out_dir / 'raw_statistics.json')}", flush=True)
        return
    finetuner.train()


if __name__ == "__main__":
    main()
