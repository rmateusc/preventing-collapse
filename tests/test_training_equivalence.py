"""The locally modified training loop must compute exactly what upstream's loop computes.

Only `physics_jepa/train.py` is taken from git (commit `toy.UPSTREAM_COMMIT`, the vendored upstream
copy) and loaded next to the working-tree version. Everything it imports (data, model and utils
modules, wandb, torch) comes from the working tree / the installed environment, so these tests pin
the training loop, not the whole package.

Without that commit the comparison cannot be made, and the tests FAIL, since silently skipping would
look like a pass. Set ALLOW_MISSING_UPSTREAM_COMMIT=1 to skip instead (e.g. in a shallow clone or
an exported tree).
"""
import os

import numpy as np
import pytest
import torch

import toy
from physics_jepa import train as current
from preventing_collapse.resume import ResumableMixin
from preventing_collapse.tracking import RunTracker, init_run

upstream = toy.load_upstream_train_module()


def missing_upstream_action(module, environ):
    """What to do about the reference: None (available), "skip" (explicit opt-out) or "fail"."""
    if module is not None:
        return None
    return "skip" if environ.get("ALLOW_MISSING_UPSTREAM_COMMIT") == "1" else "fail"


def require_upstream():
    action = missing_upstream_action(upstream, os.environ)
    if action == "skip":
        pytest.skip(f"git commit {toy.UPSTREAM_COMMIT} not available and ALLOW_MISSING_UPSTREAM_COMMIT=1")
    if action == "fail":
        pytest.fail(f"git commit {toy.UPSTREAM_COMMIT} (vendored upstream train.py) is not available, so the "
                    "equivalence of the training loop cannot be checked. Set ALLOW_MISSING_UPSTREAM_COMMIT=1 to skip.")


@pytest.fixture(autouse=True)
def require_upstream_reference(request):
    if not request.node.get_closest_marker("no_reference"):
        require_upstream()


@pytest.mark.no_reference
def test_missing_reference_fails_unless_opted_out():
    assert missing_upstream_action(object(), {}) is None
    assert missing_upstream_action(None, {}) == "fail"
    assert missing_upstream_action(None, {"ALLOW_MISSING_UPSTREAM_COMMIT": "0"}) == "fail"
    assert missing_upstream_action(None, {"ALLOW_MISSING_UPSTREAM_COMMIT": "1"}) == "skip"


def assert_same(a, b):
    assert a["trace"] == b["trace"], "loss trace differs"
    assert len(a["trace"]) > 20
    for wa, wb in zip(a["weights"], b["weights"]):
        assert wa.keys() == wb.keys()
        for k in wa:
            assert torch.equal(wa[k], wb[k]), f"weight {k} differs"
    for ga, gb in zip(a["grads"], b["grads"]):
        for x, y in zip(ga, gb):
            assert (x is None and y is None) or torch.equal(x, y), "pending gradient differs"
    assert torch.equal(a["torch_rng"], b["torch_rng"]), "torch RNG state differs"
    assert np.array_equal(a["numpy_rng"], b["numpy_rng"])
    assert a["python_rng"] == b["python_rng"]
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for k in sa:
        for name in sa[k]:
            va, vb = sa[k][name], sb[k][name]
            assert torch.equal(va, vb) if torch.is_tensor(va) else va == vb
    assert a["optimizer"]["param_groups"][0]["lr"] == b["optimizer"]["param_groups"][0]["lr"]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    require_upstream()  # module-scoped fixtures run before the autouse check above
    cfg = toy.toy_cfg(tmp_path_factory.mktemp("upstream"))
    trainer = toy.make_toy_trainer_class(upstream.Trainer)(cfg)
    return toy.run_training(trainer)


def test_upstream_reference_is_deterministic(reference, tmp_path):
    trainer = toy.make_toy_trainer_class(upstream.Trainer)(toy.toy_cfg(tmp_path))
    assert_same(reference, toy.run_training(trainer))


def test_inert_tracker(reference, tmp_path):
    trainer = toy.make_toy_trainer_class(current.Trainer)(toy.toy_cfg(tmp_path))
    trainer.tracker = RunTracker(None)
    assert_same(reference, toy.run_training(trainer))


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_active_tracker(reference, tmp_path, monkeypatch, mode):
    monkeypatch.setenv("WANDB_MODE", mode)
    cfg = toy.toy_cfg(tmp_path)
    cfg.dry_run = False  # as in a real tracked run: upstream's wandb.log calls are live too
    trainer = toy.make_toy_trainer_class(current.Trainer)(cfg)
    trainer.tracker = init_run(cfg, job_type="pretrain", name="equivalence-test", group="tests")
    assert trainer.tracker.active
    result = toy.run_training(trainer)
    assert_same(reference, result)
    if mode == "offline":  # the hooks really ran
        assert trainer.tracker.global_step == 3 * 8
        assert trainer.tracker.updates > 0
        assert trainer.tracker._probe is not None


def test_resumable_trainer_with_step_checkpoints(reference, tmp_path):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=3)
    cls = toy.make_toy_trainer_class(current.Trainer)

    class T(ResumableMixin, cls):
        pass

    trainer = T(cfg)
    trainer.tracker = RunTracker(None)
    assert_same(reference, toy.run_training(trainer))
    assert len(list(tmp_path.glob("*/last.pt"))) == 1 and len(list(tmp_path.glob("*/last.prev.pt"))) == 1


def test_upstream_weight_files_identical(tmp_path):
    """The per-epoch weight files upstream writes are byte-for-byte the same tensors."""
    outs = []
    for name, module in (("up", upstream), ("cur", current)):
        cfg = toy.toy_cfg(tmp_path / name)
        trainer = toy.make_toy_trainer_class(module.Trainer)(cfg)
        toy.run_training(trainer)
        files = sorted((tmp_path / name).glob("*/*.pth"))
        outs.append({f.name: torch.load(f) for f in files})
    assert outs[0].keys() == outs[1].keys() and len(outs[0]) == 4  # Enc/Pred for epochs 1 and 2
    for fname in outs[0]:
        for k in outs[0][fname]:
            assert torch.equal(outs[0][fname][k], outs[1][fname][k])


def test_comparison_detects_a_perturbing_hook(reference, tmp_path, monkeypatch):
    """Sanity check of this file: a hook that draws one random number per step must be caught."""
    def noisy_step_end(self, epoch, i):
        torch.rand(1)

    monkeypatch.setattr(RunTracker, "on_step_end", noisy_step_end)
    trainer = toy.make_toy_trainer_class(current.Trainer)(toy.toy_cfg(tmp_path))
    trainer.tracker = RunTracker(None)
    with pytest.raises(AssertionError):
        assert_same(reference, toy.run_training(trainer))
