"""Tracked, resumable entry point for JEPA pretraining.

Same arguments and same training computation as upstream's `python -m physics_jepa.train_jepa`
(which still works unchanged), plus:
  - loads `.env` from the repository root (dataset path, output paths, optional WANDB_* overrides);
  - `--resume auto|<run dir>|<last.pt>` to continue from the last checkpoint;
  - an optional top-level `seed` in the config (see `seed_everything`);
  - the opt-in speed settings of the `perf:` config section (see `preventing_collapse/perf.py`);
  - checks before anything heavy starts (dataset present, out_path writable, wandb login when
    online, resume checkpoint valid); `--preflight` runs only these and exits.

    uv run --no-sync python -m preventing_collapse.train configs/train_activematter_fall26.yaml [key=value ...]
"""
import argparse
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)  # before config composition: the config reads ${oc.env:...}

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from physics_jepa.train_jepa import JepaTrainer  # noqa: E402
from physics_jepa.utils.hydra import compose  # noqa: E402

from .ema import EmaTargetMixin  # noqa: E402
from .perf import PerfMixin  # noqa: E402
from .resume import ResumableMixin, ResumeError, find_resume_checkpoint  # noqa: E402
from .tracking import check_writable, resolve_wandb_settings  # noqa: E402


class ResumableJepaTrainer(ResumableMixin, EmaTargetMixin, PerfMixin, JepaTrainer):
    pass


def seed_everything(seed):
    """Seed the python, numpy and torch (CPU + CUDA) generators.

    Upstream pretraining sets no seed, so every run differs in weight initialisation, shuffling,
    input noise and the row shuffle inside the loss. With a seed these all start from a fixed
    state (the data-loader workers derive their seeds from the torch generator). This makes runs
    repeatable in distribution, not bit-identical: cuDNN / CUDA kernels are left non-deterministic.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_dataset(cfg):
    root = os.environ.get("THE_WELL_DATA_DIR")
    if not root:
        raise SystemExit("THE_WELL_DATA_DIR is not set. Run scripts/setup_local.sh DATASET_ROOT (writes .env) or export it.")
    train_dir = Path(root) / cfg.dataset.name / "data" / "train"
    if not any(train_dir.glob("*.hdf5")) and not any(train_dir.glob("*.h5")):
        raise SystemExit(f"no HDF5 files in {train_dir} (THE_WELL_DATA_DIR={root}); see 'Local setup' in docs/setup.md.")


def describe_setup(cfg, resume=None):
    """The paths and wandb destination this run resolves to (printed by --preflight / the launcher)."""
    w = resolve_wandb_settings(cfg)
    return [
        "preflight ok",
        f"  data:      {Path(os.environ.get('THE_WELL_DATA_DIR', '<unset>')) / cfg.dataset.name / 'data'}",
        f"  out_path:  {cfg.out_path}",
        f"  resume:    {resume}",
        f"  wandb:     {w['mode']}, {w['entity']}/{w['project']}",
    ]


def check_wandb_login(cfg):
    """With wandb online, fail now if there is no usable login (a detached tmux session cannot prompt)."""
    settings = resolve_wandb_settings(cfg)
    if cfg.dry_run or settings["mode"] != "online":
        return
    import wandb

    try:
        viewer = wandb.Api(timeout=20).viewer
    except Exception as e:
        raise SystemExit(
            f"wandb is set to online but the login check failed ({type(e).__name__}: {str(e)[:200]}).\n"
            "Log in once with `uv run --no-sync wandb login`, or run with WANDB_MODE=offline (or wandb.mode=offline).")
    allowed = [getattr(viewer, "username", None), *(getattr(viewer, "teams", None) or [])]
    if settings["entity"] not in allowed:
        raise SystemExit(
            f"wandb user '{allowed[0]}' is not a member of entity '{settings['entity']}' (has: {allowed}). "
            "Set WANDB_ENTITY / wandb.entity, or use WANDB_MODE=offline.")


def start_guard_watchdog():
    """If started by scripts/thermal_guard.sh, stop this process when the guard disappears.

    The guard exports THERMAL_GUARD_PID. It cannot clean up when it is SIGKILLed, and a heavy job
    must not keep running unguarded, so the job checks on the guard itself. (This cannot help
    while the job is frozen by SIGSTOP; see the guard's header for that case.)
    """
    pid = os.environ.get("THERMAL_GUARD_PID")
    if not pid or not pid.isdigit():
        return None
    pid = int(pid)

    def loop():
        while True:
            time.sleep(2)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                print(f"thermal guard (pid {pid}) is gone: stopping, a heavy job must not run unguarded", file=sys.stderr, flush=True)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            except PermissionError:
                pass

    thread = threading.Thread(target=loop, name="guard-watchdog", daemon=True)
    thread.start()
    return thread


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=str)
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--dry_run", action="store_true", help="upstream flag: train without wandb")
    parser.add_argument("--resume", type=str, default=None, help='"auto", a run directory, or a last.pt file')
    parser.add_argument("--resume-ignore-config", action="store_true",
                        help="with an explicit --resume path: continue even if the saved config differs")
    parser.add_argument("--preflight", action="store_true", help="run the start-up checks and exit")
    args = parser.parse_intermixed_args()  # options may come before or after the overrides

    # same config handling as physics_jepa/train_jepa.py
    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    cfg.model.objective = "jepa"

    # fail now rather than at the first checkpoint or inside a detached session
    try:
        check_writable(cfg.out_path)
    except RuntimeError as e:
        raise SystemExit(str(e))
    check_dataset(cfg)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; the upstream trainer requires a GPU")
    resume = None
    if args.resume is not None:
        if args.resume == "auto" and args.resume_ignore_config:
            raise SystemExit("--resume-ignore-config needs an explicit checkpoint path, not 'auto'")
        try:
            # A resumed training is logged as a NEW wandb run in the same group (the group defaults
            # to the run name); its curves continue on the trainer/global_step axis.
            resume = find_resume_checkpoint(args.resume, cfg, check_config=not args.resume_ignore_config)
        except ResumeError as e:
            raise SystemExit(f"cannot resume: {e}")
    check_wandb_login(cfg)
    if args.preflight:
        for line in describe_setup(cfg, resume):
            print(line)
        return
    Path(cfg.out_path).mkdir(parents=True, exist_ok=True)
    start_guard_watchdog()

    # `seed: null` (the default) keeps upstream's behaviour: nothing is seeded
    if cfg.get("seed", None) is not None:
        seed_everything(int(cfg.seed))
        print(f"seeded python / numpy / torch with {cfg.seed}", flush=True)

    trainer = ResumableJepaTrainer(cfg, resume=resume)
    trainer.train()


if __name__ == "__main__":
    main()
