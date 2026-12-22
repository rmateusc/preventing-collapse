"""Resumable checkpoints for `physics_jepa.train.Trainer` subclasses.

Upstream saves only model weights (every `save_every` epochs) and cannot continue a run.
`ResumableMixin` additionally writes `<run dir>/last.pt` with everything needed to continue:
weights, optimizer state, lr-schedule position, the pending accumulated gradients and the step
counters. It is written after EVERY epoch and, if `train.resume_save_every_steps` is set, also
every that many steps inside an epoch. Saving does not alter training and does not touch
upstream's own weight files.

Durability: the file is written to `last.pt.tmp`, fsynced, the previous `last.pt` is kept as
`last.prev.pt`, then the new file is renamed into place and the directory fsynced. Loading falls
back to `last.prev.pt` when `last.pt` is missing or unreadable.

Resuming from an end-of-epoch file continues at the next epoch. Resuming from a mid-epoch file
runs the rest of that epoch: as many batches as were left (taking `train.steps` into account),
drawn from a fresh shuffle (the original order is not reproducible), with upstream's step index
restarting at 0. So after a mid-epoch resume the gradient-accumulation windows are re-phased (the
pending partial window is applied at the first batch) and the reporting cadence shifts; the
number of batches per epoch is unchanged. No resumed run is bit-identical to an uninterrupted
one: the random state (shuffling, input noise, loss row shuffle) is not saved.
Not supported together with upstream's `train.start_step`.

Which checkpoint: `--resume auto` only considers run directories of the SAME run name, takes the
newest, and refuses if its saved config differs from the current one in any key that defines the
experiment (`dataset`, `model`, `train` except pure logging / saving cadence keys, `seed`), or
if that run already finished. An explicit path gets the same config check.
"""
import itertools
import os
import re
from pathlib import Path

import torch
import wandb
from omegaconf import DictConfig, OmegaConf

from .tracking import epoch_length, git_info

RESUME_FILE = "last.pt"
PREV_FILE = "last.prev.pt"
DATE_SUFFIX = r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}"
# train.* keys that change how often things are logged / saved, not what is computed
NON_DEFINING_TRAIN_KEYS = ("report_every", "save_every", "save_every_steps", "resume_save_every_steps",
                          "wandb_log_weights")


class ResumeError(RuntimeError):
    pass


def _plain(cfg):
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)


def run_name_of(cfg):
    """The run name `Trainer.train` builds (physics_jepa/train.py); run directories are `<name>_<date>`."""
    cfg = _plain(cfg)
    name = f"{cfg['dataset']['name']}-{cfg['dataset']['num_frames']}frames-{cfg['model']['name']}-{cfg['model']['objective']}"
    run_name = cfg["train"].get("run_name")
    return f"{name}-{run_name}" if run_name is not None else name


def experiment_signature(cfg):
    """The part of a config that defines the experiment (what must match to continue a run)."""
    cfg = _plain(cfg)
    train = {k: v for k, v in cfg.get("train", {}).items() if k not in NON_DEFINING_TRAIN_KEYS}
    return {"dataset": cfg.get("dataset"), "model": cfg.get("model"), "train": train, "seed": cfg.get("seed")}


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_differences(saved_cfg, current_cfg):
    """Human-readable differences between the experiment signatures of two configs ([] if none)."""
    a, b = _flatten(experiment_signature(saved_cfg)), _flatten(experiment_signature(current_cfg))
    missing = object()
    out = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key, missing), b.get(key, missing)
        if va != vb:
            show = lambda v: "<absent>" if v is missing else repr(v)
            out.append(f"{key}: checkpoint {show(va)}, now {show(vb)}")
    return out


def load_checkpoint(path, map_location="cpu"):
    """Load `path` (a last.pt); fall back to last.prev.pt next to it. Returns (state, path_used)."""
    path = Path(path)
    errors = []
    for candidate in (path, path.with_name(PREV_FILE)):
        if not candidate.is_file():
            errors.append(f"{candidate}: missing")
            continue
        try:
            state = torch.load(candidate, map_location=map_location, weights_only=False)
            if not isinstance(state, dict) or "components" not in state:
                raise ValueError("not a resume checkpoint")
        except Exception as e:  # truncated / corrupt file
            errors.append(f"{candidate}: {type(e).__name__}: {e}")
            continue
        if candidate != path:
            print(f"WARNING: {path} is unusable ({errors[0]}); falling back to {candidate}", flush=True)
        return state, candidate
    raise ResumeError("no usable resume checkpoint:\n  " + "\n  ".join(errors))


def is_finished(state, cfg):
    return state.get("step_in_epoch") is None and state["epoch"] + 1 >= int(_plain(cfg)["train"]["num_epochs"])


def _validate(state, used, cfg, check_config):
    if check_config:
        diffs = config_differences(state["config"], cfg)
        if diffs:
            raise ResumeError(
                f"{used} was written by a different experiment configuration:\n  " + "\n  ".join(diffs)
                + "\nUse the original overrides, or pass --resume-ignore-config with an explicit path.")
    if is_finished(state, cfg):
        raise ResumeError(f"{used}: this run already completed all {_plain(cfg)['train']['num_epochs']} epochs; nothing to resume.")


def find_resume_checkpoint(spec, cfg, check_config=True):
    """Resolve `--resume`. `spec` is "auto", a run directory, or a last.pt file. Returns the last.pt path.

    auto: newest run directory under cfg.out_path named `<this run's name>_<date>`; other runs'
    checkpoints in the same out_path are ignored. Raises ResumeError with the reason otherwise.
    """
    if spec != "auto":
        path = Path(spec)
        if path.is_dir():
            path = path / RESUME_FILE
        state, used = load_checkpoint(path)
        _validate(state, used, cfg, check_config)
        return path

    out_root = Path(_plain(cfg)["out_path"])
    name = run_name_of(cfg)
    pattern = re.compile(re.escape(name) + DATE_SUFFIX + "$")

    def newest_file(d):
        files = [d / f for f in (RESUME_FILE, PREV_FILE) if (d / f).is_file()]
        return max((f.stat().st_mtime for f in files), default=None)

    all_runs = [(d, newest_file(d)) for d in out_root.glob("*") if d.is_dir()]
    all_runs = [(d, t) for d, t in all_runs if t is not None]
    mine = sorted(((t, d) for d, t in all_runs if pattern.match(d.name)), reverse=True)
    if not mine:
        others = sorted({re.sub(DATE_SUFFIX + "$", "", d.name) for d, _ in all_runs})
        raise ResumeError(
            f"--resume auto: no checkpoint of run '{name}' under {out_root}."
            + (f" Checkpoints exist for other runs: {others}." if others else "")
            + " Pass the same overrides as the original run, or an explicit path.")
    path = mine[0][1] / RESUME_FILE
    state, used = load_checkpoint(path)
    _validate(state, used, cfg, check_config)
    return path


class _ShortFirstEpoch:
    """Stands in for a DataLoader; its first iteration yields only `n_first` batches."""

    def __init__(self, loader, n_first):
        self._loader = loader
        self._n_first = n_first

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __iter__(self):
        if self._n_first is None:
            return iter(self._loader)
        n, self._n_first = self._n_first, None
        return itertools.islice(iter(self._loader), n)


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


class ResumableMixin:
    """Mix in before a `Trainer` subclass, e.g. `class T(ResumableMixin, JepaTrainer)`."""

    def __init__(self, cfg, *args, resume=None, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._resume_path = Path(resume) if resume is not None else None
        self._step_offset = 0  # batches of the current epoch done before a mid-epoch resume

    def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
        self._ckpt_refs = (model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        start_epoch = 0
        if self._resume_path is not None:
            start_epoch, info = self._load_resume_checkpoint()
            self.tracker.update_config({"resume": info})
        super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
        return start_epoch

    def on_step_end(self, epoch, i):
        super().on_step_end(epoch, i)
        every = self.train_cfg.get("resume_save_every_steps", None)
        if self.rank == 0 and every is not None and (i + 1) % every == 0:
            self._save_resume_checkpoint(epoch, step_in_epoch=i + self._step_offset)

    def on_epoch_end(self, epoch):
        self._step_offset = 0
        if self.rank == 0:
            self._save_resume_checkpoint(epoch)
            self._log_weights_artifact(epoch)
        super().on_epoch_end(epoch)

    def _log_weights_artifact(self, epoch):
        """Upload the weight files upstream just wrote for `epoch` (every `save_every` epochs) to wandb.

        One artifact per run (`<run name>-weights`, type "model"), a new version per save, aliased
        `epoch<N>` and `latest`. Opt-in: `+train.wandb_log_weights=true` (default off, as in the final runs).
        """
        run = wandb.run
        if run is None or not self.train_cfg.get("wandb_log_weights", False):
            return
        components, _, _, run_dir, _ = self._ckpt_refs
        files = [run_dir / f"{c.__class__.__name__}_{epoch}.pth" for c in components]
        files = [f for f in files if f.is_file()]
        if not files:  # not a save epoch
            return
        name = re.sub(r"[^A-Za-z0-9._-]", "-", f"{run_name_of(self.cfg)}-weights")
        artifact = wandb.Artifact(name, type="model", metadata={"epoch": epoch, "seed": self.cfg.get("seed", None),
                                                                "git": self._git_at_start()})
        for f in files:
            artifact.add_file(str(f))
        artifact.add_file(str(run_dir / "config.yaml"))
        run.log_artifact(artifact, aliases=[f"epoch{epoch}", "latest"])
        print(f"logged {[f.name for f in files]} to wandb artifact {name}:epoch{epoch}", flush=True)

    def _epoch_length(self):
        return epoch_length(len(self.train_loader), self.train_cfg)

    def _git_at_start(self):
        if getattr(self, "_git_info", None) is None:
            info = git_info()
            self._git_info = {k: info.get(k) for k in ("commit", "branch", "dirty")}
        return self._git_info

    def _save_resume_checkpoint(self, epoch, step_in_epoch=None):
        components, optimizer, lr_scheduler, run_dir, grad_accum_steps = self._ckpt_refs
        if not run_dir.exists():  # same lazy creation as upstream, including its config.yaml
            run_dir.mkdir(parents=True)
            OmegaConf.save(self.cfg, run_dir / "config.yaml")
        run = wandb.run
        scaler = getattr(self, "grad_scaler", None)
        state = {
            "format": 2,
            # step_in_epoch None: `epoch` is complete, training continues at epoch + 1.
            # Otherwise: batches 0..step_in_epoch of `epoch` are done, the rest of it is still to run.
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "epoch_length": self._epoch_length(),
            "grad_accum_steps": grad_accum_steps,
            "components": {c.__class__.__name__: c.state_dict() for c in components},
            # upstream does not zero gradients at the epoch boundary: the tail of the accumulation
            # window is applied at the first step of the next epoch, so it is part of the state
            "grads": {
                c.__class__.__name__: {n: p.grad.detach().clone() for n, p in c.named_parameters() if p.grad is not None}
                for c in components
            },
            # fp16 (perf.amp): the pending gradients above are multiplied by the GradScaler's current scale
            "grad_scale": 1.0 if scaler is None else float(scaler.get_scale()),
            "grad_scaler": None if scaler is None else scaler.state_dict(),
            "grad_scaler_skipped_steps": None if scaler is None else getattr(scaler, "skipped_steps", 0),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": None if lr_scheduler is None else {"idx": lr_scheduler.idx, "len": len(lr_scheduler.schedule)},
            "tracker": self.tracker.state_dict(),
            # SIGReg (model.loss=gaussian_matching): position in the sequence of random projections
            "bcs_step": None if getattr(self, "bcs", None) is None else self.bcs.step,
            "wandb": None if run is None else {"id": run.id, "name": run.name, "group": run.group, "project": run.project,
                                               "entity": run.entity, "url": run.url},
            # which code wrote these weights (read by preventing_collapse.probe); taken once, at the first save
            "git": self._git_at_start(),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        final, prev, tmp = run_dir / RESUME_FILE, run_dir / PREV_FILE, run_dir / f"{RESUME_FILE}.tmp"
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        if final.exists():
            os.replace(final, prev)   # keep the previous checkpoint as a fallback
        os.replace(tmp, final)        # atomic: a crash leaves last.pt or last.prev.pt intact
        _fsync_dir(run_dir)
        where = f"epoch {epoch}" if step_in_epoch is None else f"epoch {epoch} step {step_in_epoch}"
        print(f"resume checkpoint for {where} saved to {final}", flush=True)

    def _load_resume_checkpoint(self):
        components, optimizer, lr_scheduler, _, grad_accum_steps = self._ckpt_refs
        state, path = load_checkpoint(self._resume_path, map_location=next(components[0].parameters()).device)
        names = [c.__class__.__name__ for c in components]
        if sorted(names) != sorted(state["components"]):
            raise ResumeError(f"{path}: has components {sorted(state['components'])}, model has {sorted(names)}")
        if state["grad_accum_steps"] != grad_accum_steps:
            raise ResumeError(f"{path}: saved with grad_accum_steps={state['grad_accum_steps']}, now {grad_accum_steps}")
        sched = state["lr_scheduler"]
        if (sched is None) != (lr_scheduler is None):
            raise ResumeError(f"{path}: lr scheduler presence differs from the current config")
        if sched is not None and sched["len"] != len(lr_scheduler.schedule):
            raise ResumeError(
                f"{path}: lr schedule had {sched['len']} updates, the current config gives "
                f"{len(lr_scheduler.schedule)} (num_epochs / batch size / steps changed?)")
        # Pending gradients are stored as the saving run held them: times its GradScaler scale (1 without
        # fp16). Bring them to this run's scale, so a checkpoint moves freely between fp16 and other tiers.
        scaler = getattr(self, "grad_scaler", None)
        if scaler is not None and state.get("grad_scaler") is not None:
            before = float(scaler.get_scale())
            scaler.load_state_dict(state["grad_scaler"])   # scale, growth interval and growth counter of the saving run
            scaler.skipped_steps = int(state.get("grad_scaler_skipped_steps") or 0)
            print(f"grad scaler restored from the checkpoint: scale {float(scaler.get_scale()):g} (a fresh one would start at {before:g}), "
                  f"{scaler.skipped_steps} skipped update(s) so far", flush=True)
        scale_now = 1.0 if scaler is None else float(scaler.get_scale())
        rescale = scale_now / float(state.get("grad_scale", 1.0))
        for component in components:
            name = component.__class__.__name__
            component.load_state_dict(state["components"][name])
            grads = state["grads"][name]
            for n, p in component.named_parameters():
                p.grad = grads[n].to(p.device) * rescale if n in grads else None
        optimizer.load_state_dict(state["optimizer"])
        if sched is not None:
            lr_scheduler.idx = sched["idx"]
        self.tracker.load_state_dict(state.get("tracker", {}))
        if getattr(self, "bcs", None) is not None and state.get("bcs_step") is not None:
            self.bcs.step = int(state["bcs_step"])
        saved_perf, now_perf = (state.get("config") or {}).get("perf"), _plain(self.cfg).get("perf")
        if saved_perf != now_perf:  # allowed: checkpoints are interchangeable between perf settings
            print(f"note: the checkpoint was written with perf={saved_perf}, this run uses perf={now_perf}", flush=True)
        perf_info = {"perf_changed": saved_perf != now_perf, "perf_at_save": saved_perf, "perf_now": now_perf}
        step_in_epoch = state.get("step_in_epoch")
        if step_in_epoch is None:
            start_epoch = state["epoch"] + 1
            print(f"resumed from {path}: continuing at epoch {start_epoch}", flush=True)
        else:
            start_epoch = state["epoch"]
            done = step_in_epoch + 1
            remaining = max(0, self._epoch_length() - done)
            self._step_offset = done
            self.tracker.epoch_step_offset = done
            self.train_loader = _ShortFirstEpoch(self.train_loader, remaining)
            print(f"resumed from {path}: finishing epoch {start_epoch} ({done} batches done, {remaining} left)", flush=True)
        # goes into the wandb config as `resume` (ResumableMixin.on_train_start), including a change of perf tier
        return start_epoch, {"checkpoint": str(path), "from_epoch": state["epoch"], "from_step_in_epoch": step_in_epoch,
                             "wandb": state["wandb"], **perf_info}
