"""hpc/submit_final.sh: every row of its table is a config that composes, and the dry run prints what it would submit."""
import os
import subprocess

import pytest

import toy
from physics_jepa.utils.hydra import compose

SCRIPT = toy.REPO / "hpc" / "submit_final.sh"
ENV = {**os.environ, "USER": "tester"}


def run(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=ENV, cwd=toy.REPO)


def table():
    rows = [line.split(None, 3) for line in run("list").stdout.splitlines()[1:]]
    return {r[0]: (r[2], [] if r[3] == "-" else r[3].split()) for r in rows}


def test_every_experiment_composes_and_selects_a_known_loss():
    rows = table()
    assert len(rows) == 25
    for name, (config, overrides) in rows.items():
        cfg = compose(str(toy.REPO / config), overrides)
        assert cfg.model.get("loss", None) in (None, "two_scale", "svreg", "infonce", "barlow", "byol"), name
        assert 256 % cfg.train.batch_size == 0, name
    cfg = compose(str(toy.REPO / rows["twoscale-lie-b32"][0]), rows["twoscale-lie-b32"][1])
    assert list(cfg.model.dims) == [16, 32, 64, 128, 128] and cfg.train.lie_aug.enabled


@pytest.mark.parametrize("args,expected", [
    (("screen", "byol"), ["--time 2:00:00", "train.num_epochs=6", "train.run_name=tester-final-byol-6ep-s0", "perf=gb10_safe"]),
    (("full", "conjoint"), ["--time 18:00:00", "train.num_epochs=30", "train.run_name=tester-final-conjoint-s0", "seed=0"]),
    (("long", "twoscale-b32", "1"), ["train.num_epochs=60", "train.run_name=tester-final-twoscale-b32-60ep-s1", "seed=1",
                                     "train.batch_size=32"]),
    (("smoke", "barlow"), ["--fresh", "+train.steps=200", "train.run_name=tester-final-smoke-barlow"]),
])
def test_dry_run_prints_the_submission(args, expected):
    r = run("--dry-run", *args)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("hpc/submit_train.sh ")
    for part in expected:
        assert part in r.stdout


def test_groups_and_errors():
    assert len(run("--dry-run", "smoke", "new").stdout.splitlines()) == 9
    assert len(run("--dry-run", "screen", "s1").stdout.splitlines()) == 9
    assert len(run("--dry-run", "screen", "a100").stdout.splitlines()) == 4
    noise = run("--dry-run", "screen", "noise").stdout.splitlines()
    assert len(noise) == 3 and sum("train.noise_std=0 " in line for line in noise) == 2
    assert run("--dry-run", "screen", "nope").returncode == 1
    assert run("--dry-run", "full", "byol", "x").returncode == 1
