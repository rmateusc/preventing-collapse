"""Shared wandb experiment tracking: every entry point calls `init_run` instead of `wandb.init`.

    tracker = init_run(cfg, job_type="pretrain", name=run_name, group=run_name, rank=rank)

`init_run` owns, in one place:
  * where runs go. Precedence, highest first:
        1. standard environment variables  WANDB_ENTITY, WANDB_PROJECT, WANDB_MODE,
                                           WANDB_RUN_GROUP, WANDB_NAME (+ WANDB_TAGS, which adds tags)
        2. the `wandb:` section of the config  (entity, project, mode, group, name, tags)
        3. defaults: entity "preventing-collapse", project "experiment", mode "online",
           and the name / group / tags passed by the calling entry point
    Credentials come from wandb's own login (~/.netrc); nothing here reads or stores the API key.
  * job_type ("pretrain" | "finetune" | "baseline") and group, so a pretraining run and the
    finetune / evaluation runs that use its checkpoint sit together in one project;
  * the run config: the fully resolved experiment config plus `git` (commit, branch, dirty flag)
    and `env` (host, torch / CUDA versions, command line);
  * the code state: `code_state.patch` in the run's files holds the uncommitted changes (tracked
    diff plus untracked, non-ignored text files), so `git checkout <commit> && git apply` of that
    file reproduces the source of the run. Git-ignored files and `.env*` are never included;
  * rank-0-only initialisation under DDP (other ranks, and dry runs, get an inert tracker);
  * the metric hooks: system metrics for every run, and for loops built on
    `physics_jepa.train.Trainer` gradient norm, throughput and embedding-collapse statistics.

The hooks only observe: they read detached activations and gradients, never draw random numbers
and never touch parameters, the optimizer or the data order, so they do not change training.

Metrics added to the rows `Trainer` logs every `report_every` steps / after each validation pass:
  trainer/global_step, trainer/epoch_progress, trainer/optimizer_updates
  train/grad_norm, train/grad_norm_max        L2 norm of the accumulated gradient at optimizer.step()
  perf/step_time_s, perf/data_time_s, perf/compute_time_s, perf/data_frac,
  perf/steps_per_s, perf/samples_per_s        wall-clock means over the steps since the last report
  repr/train/{ctx,tgt,pred}/...               embedding statistics of the reported batch (JEPA pretraining):
                                              std_mean, std_min, erank, pr, rankme, rankme_centered,
                                              corr_offdiag_abs (see repr_metrics.py)
  repr/val/{ctx,tgt,pred}/...                 same, pooled over all tokens of the validation pass
  repr/val_pooled/{ctx,tgt,pred}/...          one spatially averaged vector per validation sample
  val/time_s
  sys/...                                     see sysmon.py
"""
import fnmatch
import hashlib
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch
import wandb
from omegaconf import DictConfig, OmegaConf

from . import repr_metrics
from .sysmon import SystemWatcher

DEFAULT_ENTITY = "preventing-collapse"
DEFAULT_PROJECT = "experiment"
DEFAULT_MODE = "online"
REPO_ROOT = Path(__file__).resolve().parent.parent
STEP_KEY = "trainer/global_step"
METRIC_PREFIXES = ("train", "val", "repr", "perf", "sys", "trainer")
CODE_STATE_FILE = "code_state.patch"
CODE_STATE_MAX_BYTES = 2_000_000       # whole patch
CODE_STATE_MAX_FILE_BYTES = 300_000    # one untracked file


def git_info(root=REPO_ROOT):
    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10).stdout.strip()

    try:
        # no .strip() here: the first column of a porcelain line can be a blank
        status = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True, timeout=10).stdout
        return {
            "commit": git("rev-parse", "HEAD") or None,
            "branch": git("rev-parse", "--abbrev-ref", "HEAD") or None,
            "dirty": bool(status.strip()),
            "dirty_files": [line[3:] for line in status.splitlines()][:50],
        }
    except (OSError, subprocess.SubprocessError) as e:
        return {"commit": None, "branch": None, "dirty": None, "error": str(e)}


# Untracked files are only copied into the patch if they look like source (allowlist) and do not look
# like credentials (denylist). Tracked files are diffed as they are: they are already in the repository.
CODE_STATE_SOURCE_SUFFIXES = (".py", ".yaml", ".yml", ".toml", ".sh", ".md", ".cfg", ".txt")
CODE_STATE_DENY_PATTERNS = (".env*", ".netrc", "*credential*", "*secret*", "*token*", "*.pem", "*.key",
                            "id_rsa*", ".pypirc")


def untracked_file_allowed(rel):
    """Whether an untracked file may be copied into code_state.patch, judged by its name alone."""
    name = os.path.basename(rel).lower()
    if any(fnmatch.fnmatch(name, pattern) for pattern in CODE_STATE_DENY_PATTERNS):
        return False
    suffix = os.path.splitext(name)[1]
    if suffix == ".json":
        return rel.split("/", 1)[0] == "configs"   # config files only; other JSON is often credentials
    return suffix in CODE_STATE_SOURCE_SUFFIXES


def code_state_patch(root=REPO_ROOT):
    """Uncommitted source state as one patch against HEAD, plus what was left out.

    Returns (patch_text, info) or (None, info) when git is unavailable. Tracked changes come from
    `git diff HEAD`; untracked files from `git ls-files --others --exclude-standard`, so anything
    git-ignored (.env, checkpoints, wandb/, data/) is never read. Of the untracked files only those
    passing `untracked_file_allowed` are read; binary files, files over CODE_STATE_MAX_FILE_BYTES and
    files whose name is not valid UTF-8 are skipped too. Skipped files are listed by name only.
    """
    def git(*args, ok=(0,)):
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=30)
        if r.returncode not in ok:
            raise subprocess.SubprocessError(r.stderr.decode(errors="replace")[:200])
        return r.stdout

    info = {"file": None, "included_untracked": [], "skipped_untracked": [], "truncated": False}
    try:
        parts = [git("diff", "HEAD", "--no-color", "--no-ext-diff").decode(errors="replace")]
        for raw in sorted(f for f in git("ls-files", "--others", "--exclude-standard", "-z").split(b"\0") if f):
            try:
                rel = raw.decode("utf-8")
            except UnicodeDecodeError:
                info["skipped_untracked"].append(raw.decode("utf-8", errors="replace"))
                continue
            if not untracked_file_allowed(rel):
                info["skipped_untracked"].append(rel)
                continue
            full = Path(root) / rel
            try:
                data = full.read_bytes() if full.is_file() and not full.is_symlink() else None
            except OSError:
                data = None
            if data is None or len(data) > CODE_STATE_MAX_FILE_BYTES or b"\0" in data:
                info["skipped_untracked"].append(rel)
                continue
            # exit status 1 just means "files differ"
            parts.append(git("diff", "--no-index", "--no-color", "--", "/dev/null", rel, ok=(0, 1)).decode(errors="replace"))
            info["included_untracked"].append(rel)
    except (OSError, subprocess.SubprocessError) as e:
        info["error"] = str(e)
        return None, info
    patch = "".join(parts)
    encoded = patch.encode(errors="replace")
    if len(encoded) > CODE_STATE_MAX_BYTES:
        info["truncated"] = True  # a truncated patch does not apply; the flag says the record is incomplete
        encoded = encoded[:CODE_STATE_MAX_BYTES]
    patch = encoded.decode(errors="ignore")
    info["bytes"] = len(patch.encode())
    info["sha256"] = hashlib.sha256(patch.encode()).hexdigest()
    return patch, info


def save_code_state(run, root=REPO_ROOT):
    """Write the patch into the run's files (uploaded with the run) and return its description.

    Bookkeeping must never stop a training run: any failure becomes a warning and an `error` entry.
    """
    info = {"file": None}
    try:
        patch, info = code_state_patch(root)
        if patch is not None:
            path = os.path.join(run.dir, CODE_STATE_FILE)
            with open(path, "w") as f:
                f.write(patch)
            info["file"] = CODE_STATE_FILE
            run.save(path, base_path=run.dir, policy="now")
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        print(f"WARNING: could not record the code state of this run ({info['error']}); training continues", flush=True)
    return info


def check_writable(path):
    """Raise if `path` (which need not exist yet) cannot be created / written. Creates nothing."""
    p = Path(path).expanduser().absolute()
    probe = p
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    if not probe.is_dir() or not os.access(probe, os.W_OK | os.X_OK):
        raise RuntimeError(
            f"out_path {p} is not writable (checked {probe}). Checkpoints would fail later; set JEPA_OUT_PATH "
            f"(e.g. in .env) or pass out_path=<dir>.")


def epoch_length(num_batches, train_cfg):
    """Batches the upstream loop really runs per epoch: it breaks after batch index `train.steps` + 1."""
    steps = train_cfg.get("steps", None)
    return num_batches if steps is None else min(num_batches, int(steps) + 2)


def env_info():
    cuda = torch.cuda.is_available()
    return {
        "host": socket.gethostname(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "argv": list(sys.argv),
    }


def group_from_checkpoint(path, default=None):
    """Group name of the pretraining run that wrote `path`, so a finetune run joins its group.

    Trainer saves to `<out_path>/<run name>_<YYYY-mm-dd_HH-MM-SS>/<file>` and pretraining runs use
    their run name as group, so the group is the directory name without the timestamp.
    """
    if path is None:
        return default
    name = Path(path).parent.name
    stripped = re.sub(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", "", name)
    return stripped or default


def _plain(cfg):
    if cfg is None:
        return {}
    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)
    return dict(cfg)


def resolve_wandb_settings(cfg=None, name=None, group=None, tags=()):
    """Apply the precedence env > `wandb:` config section > defaults / entry-point arguments."""
    section = _plain(cfg).get("wandb") or {}

    def pick(env_var, key, default):
        return os.environ.get(env_var) or section.get(key) or default

    all_tags = list(tags) + list(section.get("tags") or [])
    all_tags += [t.strip() for t in os.environ.get("WANDB_TAGS", "").split(",") if t.strip()]
    return {
        "entity": pick("WANDB_ENTITY", "entity", DEFAULT_ENTITY),
        "project": pick("WANDB_PROJECT", "project", DEFAULT_PROJECT),
        "mode": pick("WANDB_MODE", "mode", DEFAULT_MODE),
        "group": pick("WANDB_RUN_GROUP", "group", group),
        "name": pick("WANDB_NAME", "name", name),
        "tags": list(dict.fromkeys(all_tags)),  # de-duplicated, order kept
    }


def init_run(cfg=None, job_type="pretrain", name=None, group=None, tags=(), rank=0, enabled=True,
             extra_config=None, system_log_interval_s=None):
    """Start the wandb run for this process and return its `RunTracker`.

    cfg        experiment config (OmegaConf or dict); logged resolved, and its `wandb:` section is read
    job_type   "pretrain", "finetune" or "baseline"
    name/group/tags   entry-point defaults (see the precedence in the module docstring)
    rank       DDP rank; only rank 0 creates a run
    enabled    False for dry runs: no wandb at all (an inert tracker is returned)
    extra_config   extra entries for the run config (e.g. the checkpoint a finetune run starts from)
    system_log_interval_s   for loops that are not built on `Trainer`: also log the sys/* metrics
               from a background thread at this interval (Trainer merges them into its own rows)
    """
    if rank != 0 or not enabled:
        return RunTracker(None, job_type)

    settings = resolve_wandb_settings(cfg, name=name, group=group, tags=tags)
    config = _plain(cfg)
    if "seed" in str(config.get("out_path", "")):
        # upstream sent these runs to a separate "physics-jepa-seeds" project; here they stay in the
        # one project and are marked with a tag instead
        settings["tags"] = list(dict.fromkeys(settings["tags"] + ["seeds"]))
    config.setdefault("seed", None)  # explicit even when unseeded
    config["git"] = git_info()
    config["env"] = env_info()
    if extra_config:
        config.update(extra_config)

    run = wandb.init(
        entity=settings["entity"],
        project=settings["project"],
        mode=settings["mode"],
        name=settings["name"],
        group=settings["group"],
        job_type=job_type,
        tags=settings["tags"] or None,
        config=config,
    )
    tracker = RunTracker(run, job_type)
    try:
        tracker.update_config({"git": {**config["git"], "code_state": save_code_state(run)}})
    except Exception as e:  # never let bookkeeping stop a training run
        print(f"WARNING: could not store the code-state record in the run config ({type(e).__name__}: {e})", flush=True)
    if system_log_interval_s:
        tracker.start_system_logging(system_log_interval_s)
    return tracker


class EmbeddingProbe:
    """Forward hooks on the JEPA encoder and predictor.

    `JepaTrainer.pred_fn` calls encoder(context), encoder(target), predictor(context embedding),
    in that order, so encoder calls alternate ctx / tgt and the predictor call closes the batch.
    In eval mode (validation) every batch is folded into running moments; in train mode only the
    batches selected with `capture_next` are kept.
    """

    def __init__(self, encoder, predictor):
        self.capture_next = False
        self._encoder_calls = 0
        self.captured = {}      # name -> detached output of the selected training batch
        self.val_tokens = {}    # name -> Moments over all tokens of the validation pass
        self.val_pooled = {}    # name -> Moments over per-sample pooled vectors
        self.val_t0 = None      # time of the first validation forward of the current pass
        self._handles = [
            encoder.register_forward_hook(self._encoder_hook),
            predictor.register_forward_hook(self._predictor_hook),
        ]

    def _encoder_hook(self, module, args, output):
        name = "ctx" if self._encoder_calls % 2 == 0 else "tgt"
        self._encoder_calls += 1
        self._record(module, name, output)

    def _predictor_hook(self, module, args, output):
        self._encoder_calls = 0
        self._record(module, "pred", output)

    def _record(self, module, name, output):
        if not module.training:
            if self.val_t0 is None:
                self.val_t0 = time.perf_counter()
            with torch.no_grad():
                self.val_tokens.setdefault(name, repr_metrics.Moments()).update(repr_metrics.to_rows(output))
                self.val_pooled.setdefault(name, repr_metrics.Moments()).update(repr_metrics.to_pooled_rows(output))
        elif self.capture_next:
            self.captured[name] = output.detach()

    def train_metrics(self):
        out = {}
        with torch.no_grad():
            for name, emb in self.captured.items():
                for k, v in repr_metrics.stats(repr_metrics.to_rows(emb)).items():
                    out[f"repr/train/{name}/{k}"] = v
        self.captured = {}
        return out

    def val_metrics(self):
        out = {}
        if self.val_t0 is not None:
            out["val/time_s"] = time.perf_counter() - self.val_t0
        for prefix, store in (("repr/val", self.val_tokens), ("repr/val_pooled", self.val_pooled)):
            for name, moments in store.items():
                for k, v in moments.stats().items():   # {} with fewer than 2 rows; includes rankme
                    out[f"{prefix}/{name}/{k}"] = v
        self.val_tokens, self.val_pooled, self.val_t0 = {}, {}, None
        return out


class RunTracker:
    """Handle returned by `init_run`. With `run is None` (dry run, DDP rank > 0) every method is inert."""

    def __init__(self, run, job_type="pretrain"):
        self.run = run
        self.job_type = job_type
        self.active = run is not None
        self.global_step = 0        # training batches processed over all epochs (kept across resume)
        self.updates = 0            # optimizer.step() calls
        self._grad_norms = []       # since the last report, 0-dim tensors (no GPU sync per step)
        self._win = {"n": 0, "data": 0.0, "compute": 0.0}
        self._t_mark = None         # end of the previous step
        self._t_step = None
        self._data_s = 0.0
        self._probe = None
        self._trainer = None
        self._steps_per_epoch = 1
        self.epoch_step_offset = 0  # batches of the current epoch done before a mid-epoch resume
        self._watcher = SystemWatcher().start() if self.active else None
        self._sys_thread = None

    # ---- generic API, usable from any loop ----

    def log(self, metrics):
        if self.active:
            self.run.log(metrics)

    def update_config(self, values):
        if self.active:
            self.run.config.update(values, allow_val_change=True)

    def system_metrics(self):
        return self._watcher.snapshot() if self.active else {}

    def start_system_logging(self, interval_s):
        """Log sys/* from a background thread (for loops that do not merge `system_metrics()` themselves)."""
        if not self.active or self._sys_thread is not None:
            return

        def loop():
            while True:
                time.sleep(interval_s)
                try:
                    self.run.log(self.system_metrics())
                except Exception:  # the run was finished
                    return

        self._sys_thread = threading.Thread(target=loop, name="sys-logger", daemon=True)
        self._sys_thread.start()

    def watch_embeddings(self, encoder, predictor):
        if self.active and self._probe is None:
            self._probe = EmbeddingProbe(encoder, predictor)

    def watch_optimizer(self, optimizer):
        if self.active:
            optimizer.register_step_pre_hook(self._before_optimizer_step)

    def state_dict(self):
        return {"global_step": self.global_step, "updates": self.updates}

    def load_state_dict(self, state):
        self.global_step = state.get("global_step", 0)
        self.updates = state.get("updates", 0)

    # ---- hooks called from physics_jepa.train.Trainer (marked "[local]" there) ----

    def on_train_start(self, trainer, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        if not self.active:
            return
        check_writable(trainer.cfg.out_path)  # fail now, not at the first checkpoint hours in
        self._trainer = trainer
        self._steps_per_epoch = epoch_length(len(trainer.train_loader), trainer.train_cfg)
        if self.job_type == "pretrain" and trainer.cfg.model.objective == "jepa":
            self.watch_embeddings(model_components[0], model_components[1])
        self.watch_optimizer(optimizer)
        self.run.define_metric(STEP_KEY)
        for prefix in METRIC_PREFIXES:
            self.run.define_metric(f"{prefix}/*", step_metric=STEP_KEY)
        self.update_config({"run": {
            "run_dir": str(out_path),
            "grad_accum_steps": grad_accum_steps,
            "steps_per_epoch": self._steps_per_epoch,
            "num_params": {c.__class__.__name__: sum(p.numel() for p in c.parameters()) for c in model_components},
        }})
        self._t_mark = time.perf_counter()

    def on_step_start(self, epoch, i):
        if not self.active:
            return
        now = time.perf_counter()
        self._data_s = now - self._t_mark if self._t_mark is not None else 0.0
        self._t_step = now
        if self._probe is not None:
            self._probe.capture_next = i % self._trainer.train_cfg.report_every == 0

    def on_step_end(self, epoch, i):
        self.global_step += 1
        if not self.active:
            return
        now = time.perf_counter()
        self._win["n"] += 1
        self._win["data"] += self._data_s
        self._win["compute"] += now - self._t_step
        self._t_mark = now
        if self._probe is not None:
            self._probe.capture_next = False

    def on_epoch_end(self, epoch):
        self.epoch_step_offset = 0
        if self.active:
            self._t_mark = time.perf_counter()  # don't count validation / checkpointing as data loading

    def train_metrics(self, epoch, i):
        """Merged into the row Trainer logs every `report_every` steps (called while step i is running)."""
        if not self.active:
            return {}
        out = {
            STEP_KEY: self.global_step,
            "trainer/epoch_progress": epoch + min(1.0, (i + self.epoch_step_offset) / max(1, self._steps_per_epoch)),
            "trainer/optimizer_updates": self.updates,
        }
        if self._grad_norms:
            norms = torch.stack(self._grad_norms)
            out["train/grad_norm"] = norms[-1].item()
            out["train/grad_norm_max"] = norms.max().item()
            self._grad_norms = []
        n = self._win["n"]
        if n > 0:  # completed steps since the previous report
            total = self._win["data"] + self._win["compute"]
            step_s = total / n
            trainer = self._trainer
            out.update({
                "perf/step_time_s": step_s,
                "perf/data_time_s": self._win["data"] / n,
                "perf/compute_time_s": self._win["compute"] / n,
                "perf/data_frac": self._win["data"] / max(1e-12, total),
                "perf/steps_per_s": 1.0 / max(1e-12, step_s),
                "perf/samples_per_s": trainer.train_cfg.batch_size * trainer.world_size / max(1e-12, step_s),
            })
            self._win = {"n": 0, "data": 0.0, "compute": 0.0}
        if self._probe is not None:
            out.update(self._probe.train_metrics())
        out.update(self.system_metrics())
        return out

    def val_metrics(self, epoch):
        """Merged into the row Trainer logs at the end of each validation pass."""
        if not self.active:
            return {}
        out = {STEP_KEY: self.global_step}
        if self._probe is not None:
            out.update(self._probe.val_metrics())
        out.update(self.system_metrics())
        return out

    def _before_optimizer_step(self, optimizer, args, kwargs):
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if grads:
            with torch.no_grad():
                self._grad_norms.append(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])))
        self.updates += 1
