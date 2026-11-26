"""CPU-only toy setup that drives the real `Trainer.training_loop` without a GPU or dataset.

Batches use the 'embeddings' key, for which `Trainer.step` moves nothing to a device, so the
whole loop (accumulation, scheduler, reporting, validation, checkpoint saving, hooks) runs on CPU.
"""
import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parent.parent
UPSTREAM_COMMIT = "de6ed6c"  # "Vendor baseline code from helenqu/physical-representation-learning"
DIM, EMB = 6, 8


class ToyData(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, DIM, generator=g)
        self.y = self.x + 0.1 * torch.randn(n, DIM, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"embeddings": self.x[i], "y": self.y[i]}


class Enc(torch.nn.Linear):
    pass


class Pred(torch.nn.Linear):
    pass


def toy_cfg(out_path, **train):
    base = dict(
        num_epochs=3, batch_size=4, target_global_batch_size=12,  # -> 3 accumulation steps
        report_every=2, save_every=1, lr=1e-2, min_lr=1e-4, weight_decay=0.05,
        lr_scheduler="cosine", run_name="toy",
    )
    base.update(train)
    return OmegaConf.create({
        "dataset": {"name": "toy", "num_frames": 4},
        "model": {"name": "lin", "objective": "jepa"},
        "train": base,
        "out_path": str(out_path),
        "dry_run": True,
        "seed": None,
    })


def toy_loss(trace):
    """VICReg-flavoured loss that, like upstream's, draws from the global torch RNG."""
    def loss_fn(pred, tgt):
        idx = torch.randperm(pred.shape[0])
        pred, tgt = pred[idx], tgt[idx]
        repr_loss = torch.nn.functional.mse_loss(pred, tgt)
        std_loss = torch.relu(1.0 - torch.sqrt(pred.var(dim=0) + 1e-4)).mean()
        loss = 2 * repr_loss + 4 * std_loss
        trace.append(loss.item())
        return {"loss": loss, "repr_loss": repr_loss, "std_loss": std_loss}
    return loss_fn


def make_toy_trainer_class(trainer_cls):
    """A Trainer subclass with a CPU `__init__` and a JEPA-shaped `pred_fn`; everything else is `trainer_cls`."""
    class ToyTrainer(trainer_cls):
        def __init__(self, cfg, stage="train", n_train=32, n_val=8):
            self.cfg = cfg
            self.train_cfg = cfg[stage]
            self.rank, self.world_size = 0, 1
            self.train_loader = DataLoader(ToyData(n_train, 1), batch_size=cfg[stage].batch_size, shuffle=True, drop_last=True)
            self.val_loader = DataLoader(ToyData(n_val, 2), batch_size=cfg[stage].batch_size, shuffle=False)
            self.is_iterable_dataset = False

        def pred_fn(self, batch, model_components, loss_fn):
            encoder, predictor = model_components
            ctx, tgt = encoder(batch["embeddings"]), encoder(batch["y"])
            pred = predictor(ctx)
            return pred, loss_fn(pred, tgt)

    return ToyTrainer


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_training(trainer, seed=0):
    """Seed, build the toy model + the optimizer exactly as `Trainer.train` does, run the loop."""
    seed_all(seed)
    components = [Enc(DIM, EMB), Pred(EMB, EMB)]
    trace = []
    cfg = trainer.train_cfg
    optimizer = torch.optim.AdamW(
        [p for c in components for p in c.parameters()], lr=cfg.lr, weight_decay=cfg.get("weight_decay", 0.05), betas=(0.9, 0.95))
    from preventing_collapse.resume import run_name_of
    trainer.training_loop(components, toy_loss(trace), optimizer, run_name_of(trainer.cfg))  # the name Trainer.train builds
    return {
        "weights": [{k: v.clone() for k, v in c.state_dict().items()} for c in components],
        "grads": [[None if p.grad is None else p.grad.clone() for p in c.parameters()] for c in components],
        "optimizer": optimizer.state_dict(),
        "trace": trace,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state()[1].copy(),
        "python_rng": random.getstate(),
    }


def load_upstream_train_module():
    """physics_jepa/train.py exactly as vendored from upstream, loaded from git next to the current one."""
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{UPSTREAM_COMMIT}:physics_jepa/train.py"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    name = "physics_jepa._upstream_train"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "physics_jepa"
    module.__file__ = f"<{UPSTREAM_COMMIT}:physics_jepa/train.py>"
    sys.modules[name] = module
    exec(compile(r.stdout, module.__file__, "exec"), module.__dict__)
    return module
