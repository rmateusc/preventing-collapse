"""Resumable checkpoints: epoch accounting, checkpoint selection, durability."""
import os
import time

import pytest
import torch

import toy
from physics_jepa import train as current
from preventing_collapse import resume as R
from preventing_collapse.tracking import RunTracker, epoch_length

L = 8  # batches per epoch in the toy setup (32 samples, batch 4)


class Crash(Exception):
    pass


def make_trainer(cfg, resume=None, crash_at=None):
    base = toy.make_toy_trainer_class(current.Trainer)

    class T(R.ResumableMixin, base):
        def on_train_start(self, model_components, optimizer, lr_scheduler, out_path, grad_accum_steps):
            start = super().on_train_start(model_components, optimizer, lr_scheduler, out_path, grad_accum_steps)
            self.loaded = {  # state right after a possible checkpoint load
                "weights": [{k: v.clone() for k, v in c.state_dict().items()} for c in model_components],
                "grads": [{n: p.grad.clone() for n, p in c.named_parameters() if p.grad is not None} for c in model_components],
                "sched_idx": lr_scheduler.idx,
            }
            self.lr_scheduler = lr_scheduler
            return start

        def on_step_end(self, epoch, i):
            super().on_step_end(epoch, i)  # may save last.pt
            self.seen.append((epoch, i))
            if crash_at == (epoch, i):
                raise Crash()

    trainer = T(cfg, resume=resume)
    trainer.tracker = RunTracker(None)
    trainer.seen = []
    return trainer


def run(cfg, resume=None, crash_at=None, seed=0):
    trainer = make_trainer(cfg, resume=resume, crash_at=crash_at)
    if crash_at is None:
        toy.run_training(trainer, seed=seed)
    else:
        with pytest.raises(Crash):
            toy.run_training(trainer, seed=seed)
    return trainer


def batches_per_epoch(trainer):
    out = {}
    for epoch, _ in trainer.seen:
        out[epoch] = out.get(epoch, 0) + 1
    return out


def test_resume_from_end_of_epoch(tmp_path):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=None)
    full = run(toy.toy_cfg(tmp_path / "full", resume_save_every_steps=None))
    crashed = run(cfg, crash_at=(1, 2))
    path = R.find_resume_checkpoint("auto", cfg)
    state, _ = R.load_checkpoint(path)
    assert (state["epoch"], state["step_in_epoch"]) == (0, None)

    resumed = run(cfg, resume=path, seed=1)
    assert batches_per_epoch(resumed) == {1: L, 2: L}
    assert resumed.tracker.global_step == 3 * L                      # counters continue
    assert resumed.lr_scheduler.idx == full.lr_scheduler.idx         # same number of optimizer updates
    for loaded, saved in zip(resumed.loaded["weights"], state["components"].values()):
        assert all(torch.equal(loaded[k], saved[k]) for k in saved)
    for loaded, saved in zip(resumed.loaded["grads"], state["grads"].values()):
        assert loaded.keys() == saved.keys() and len(saved) > 0     # pending accumulation window restored
        assert all(torch.equal(loaded[k], saved[k]) for k in saved)
    assert resumed.loaded["sched_idx"] == state["lr_scheduler"]["idx"]
    assert crashed.seen[-1] == (1, 2)


@pytest.mark.parametrize("steps, expected_len", [(None, L), (4, 6)])
def test_mid_epoch_resume_runs_exactly_the_rest_of_the_epoch(tmp_path, steps, expected_len):
    extra = {} if steps is None else {"steps": steps}
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=3, **extra)
    assert epoch_length(L, cfg.train) == expected_len
    uninterrupted = run(toy.toy_cfg(tmp_path / "full", resume_save_every_steps=3, **extra))
    assert batches_per_epoch(uninterrupted) == {0: expected_len, 1: expected_len, 2: expected_len}

    run(cfg, crash_at=(1, 4))                      # last.pt was written after batch index 2 of epoch 1
    path = R.find_resume_checkpoint("auto", cfg)
    state, _ = R.load_checkpoint(path)
    assert (state["epoch"], state["step_in_epoch"], state["epoch_length"]) == (1, 2, expected_len)

    resumed = run(cfg, resume=path, seed=1)
    assert batches_per_epoch(resumed) == {1: expected_len - 3, 2: expected_len}
    assert resumed.tracker.global_step == 3 * expected_len


def test_two_interruptions_in_the_same_epoch(tmp_path):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    run(cfg, crash_at=(1, 3))                      # saved after batch 3 -> 4 done
    first = R.find_resume_checkpoint("auto", cfg)
    time.sleep(1.1)  # a resumed run gets a new run directory (named by the second)
    again = run(cfg, resume=first, crash_at=(1, 1), seed=1)   # 2 more done, saved with the offset
    second = R.find_resume_checkpoint("auto", cfg)
    assert second != first
    state, _ = R.load_checkpoint(second)
    assert (state["epoch"], state["step_in_epoch"]) == (1, 5)
    assert again.tracker.epoch_step_offset == 4

    final = run(cfg, resume=second, seed=2)
    assert batches_per_epoch(final) == {1: L - 6, 2: L}
    assert final.tracker.global_step == 3 * L


def test_finished_run_is_not_resumed(tmp_path):
    cfg = toy.toy_cfg(tmp_path)
    run(cfg)
    with pytest.raises(R.ResumeError, match="already completed"):
        R.find_resume_checkpoint("auto", cfg)
    with pytest.raises(R.ResumeError, match="already completed"):
        R.find_resume_checkpoint(str(next(tmp_path.glob("*/last.pt"))), cfg)


def test_auto_only_matches_the_same_experiment(tmp_path):
    cfg_a = toy.toy_cfg(tmp_path, run_name="a")
    cfg_b = toy.toy_cfg(tmp_path, run_name="b")
    run(cfg_a, crash_at=(1, 2))
    path_a = R.find_resume_checkpoint("auto", cfg_a)
    with pytest.raises(R.ResumeError, match="no checkpoint of run 'toy-4frames-lin-jepa-b'.*other runs.*jepa-a"):
        R.find_resume_checkpoint("auto", cfg_b)

    time.sleep(1.1)  # run directories are named by the second
    run(cfg_b, crash_at=(1, 2))                    # newer, different run: must not be picked for "a"
    assert R.find_resume_checkpoint("auto", cfg_a) == path_a
    assert R.find_resume_checkpoint("auto", cfg_b).parent.name.startswith("toy-4frames-lin-jepa-b_")

    changed = toy.toy_cfg(tmp_path, run_name="a", lr=5e-3, num_epochs=5)
    with pytest.raises(R.ResumeError) as err:
        R.find_resume_checkpoint("auto", changed)
    assert "train.lr: checkpoint 0.01, now 0.005" in str(err.value)
    assert "train.num_epochs: checkpoint 3, now 5" in str(err.value)
    with pytest.raises(R.ResumeError, match="train.lr"):
        R.find_resume_checkpoint(str(path_a), changed)                       # explicit path: same check
    assert R.find_resume_checkpoint(str(path_a.parent), changed, check_config=False) == path_a

    cadence = toy.toy_cfg(tmp_path, run_name="a", report_every=50, save_every=7, resume_save_every_steps=11)
    assert R.find_resume_checkpoint("auto", cadence) == path_a               # logging / saving cadence may change
    seeded = toy.toy_cfg(tmp_path, run_name="a")
    seeded.seed = 3
    with pytest.raises(R.ResumeError, match="seed: checkpoint None, now 3"):
        R.find_resume_checkpoint("auto", seeded)


def test_previous_checkpoint_is_kept_and_used_as_fallback(tmp_path, capsys):
    cfg = toy.toy_cfg(tmp_path, resume_save_every_steps=2)
    run(cfg, crash_at=(0, 5))                      # saves after batches 1, 3, 5
    path = R.find_resume_checkpoint("auto", cfg)
    prev = path.with_name(R.PREV_FILE)
    assert R.load_checkpoint(path)[0]["step_in_epoch"] == 5
    assert torch.load(prev, weights_only=False)["step_in_epoch"] == 3
    assert not path.with_name("last.pt.tmp").exists()

    with open(path, "r+b") as f:                   # a write cut short by a power loss
        f.truncate(os.path.getsize(path) // 2)
    state, used = R.load_checkpoint(path)
    assert used == prev and state["step_in_epoch"] == 3
    assert "falling back" in capsys.readouterr().out
    resumed = run(cfg, resume=R.find_resume_checkpoint("auto", cfg), seed=1)
    assert batches_per_epoch(resumed) == {0: L - 4, 1: L, 2: L}

    path.unlink()                                  # crash between the two renames
    assert R.load_checkpoint(path)[1] == prev
    prev.unlink()
    with pytest.raises(R.ResumeError, match="no usable resume checkpoint"):
        R.load_checkpoint(path)


def test_epoch_progress_is_continuous_after_mid_epoch_resume(tmp_path):
    tracker = RunTracker(None)
    tracker.active = True
    tracker._watcher = type("W", (), {"snapshot": lambda self: {}})()
    tracker._steps_per_epoch = 10
    tracker.epoch_step_offset = 4
    assert tracker.train_metrics(2, 0)["trainer/epoch_progress"] == pytest.approx(2.4)
    assert tracker.train_metrics(2, 3)["trainer/epoch_progress"] == pytest.approx(2.7)
    tracker.on_epoch_end(2)
    assert tracker.train_metrics(3, 3)["trainer/epoch_progress"] == pytest.approx(3.3)
