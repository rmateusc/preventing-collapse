"""hpc/submit_svreg.sh: which jobs the SVReg launcher submits, tested through --dry-run and, for the
whole path down to sbatch, with a stub sbatch (as tests/test_hpc_scripts.py does). No Slurm, no GPU.

The script must also run under macOS's bash 3.2 (no associative arrays, no empty-array expansion
under `set -u`), which is what runs these tests on a laptop.
"""
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from test_hpc_scripts import clean_env, make_stub

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "hpc" / "submit_svreg.sh"
SVREG_CFG = "configs/train_activematter_svreg.yaml"
VICREG_CFG = "configs/train_activematter_fall26.yaml"
RUN_PREFIX = "active_matter-4frames-cnn-jepa-"


def launch(tmp_path, *args, **env_extra):
    env = clean_env(PC_SCRATCH=str(tmp_path / "scratch"), USER="tester", **env_extra)
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, cwd=REPO, capture_output=True, text=True, timeout=60)


def dry(tmp_path, *args):
    """The commands of a dry run, each as its list of arguments."""
    r = launch(tmp_path, "--dry-run", *args)
    assert r.returncode == 0, r.stderr
    return [shlex.split(line) for line in r.stdout.splitlines()]


def option(cmd, name):
    return cmd[cmd.index(name) + 1]


def overrides(cmd):
    return {a.split("=", 1)[0]: a.split("=", 1)[1] for a in cmd if "=" in a and not a.startswith("--")}


def hours(text):
    h, m, s = (int(v) for v in text.split(":"))
    return h + m / 60 + s / 3600


def run_dir(tmp_path, run_name, date, epochs=()):
    d = tmp_path / "scratch" / "checkpoints" / f"{RUN_PREFIX}{run_name}_{date}"
    d.mkdir(parents=True)
    (d / "last.pt").write_text("")
    for e in epochs:
        (d / f"ConvEncoder_{e}.pth").write_text("")
        (d / f"ConvPredictor_{e}.pth").write_text("")
    return d


# --- screen ----------------------------------------------------------------------------------------

def test_screen_2a_is_the_reference_and_the_three_levels(tmp_path):
    cmds = dry(tmp_path, "screen", "2a")
    assert [overrides(c)["train.run_name"] for c in cmds] == [
        "tester-vicreg-6ep-s0", "tester-svreg-tok-l10-6ep-s0", "tester-svreg-pool-l10-6ep-s0", "tester-svreg-both-l10-6ep-s0"]
    for cmd in cmds:
        o = overrides(cmd)
        assert cmd[0] == "hpc/submit_train.sh" and "--fresh" not in cmd and "--chain" not in cmd
        assert (o["train.num_epochs"], o["seed"], o["perf"], o["train.save_every"]) == ("6", "0", "gb10_safe", "2")
        assert o["wandb.tags"] == "[svreg,screen]"
        assert 1.7 * 1.2 <= hours(option(cmd, "--time")) <= 1.7 * 2        # 6 epochs ~ 1.7 h: headroom, not a multiple
        assert option(cmd, "--name") == "pc-" + o["train.run_name"][len("tester-"):]
    reference, *svreg = cmds
    assert option(reference, "--config") == VICREG_CFG and not any(k.startswith("train.svreg") for k in overrides(reference))
    assert [option(c, "--config") for c in svreg] == [SVREG_CFG] * 3
    assert [overrides(c)["train.svreg.level"] for c in svreg] == ["tokens", "pooled", "both"]
    assert all(overrides(c)["train.svreg.coeff"] == "10" and overrides(c)["train.svreg.directions"] == "random" for c in svreg)


@pytest.mark.parametrize("short, level", [("tok", "tokens"), ("pool", "pooled"), ("both", "both")])
def test_stage_2b_ids_for_every_level(tmp_path, short, level):
    ids = [f"{short}-l1", f"{short}-l100", f"{short}-axes-l10"]
    if short != "tok":
        ids.append(f"{short}-t03-l10")                                     # a lower floor for the pooled level
    cmds = dry(tmp_path, "screen", *ids)
    assert cmds == dry(tmp_path, "screen", f"2b-{short}")                  # the stage name expands to the same ids
    got = [(overrides(c)["train.svreg.level"], overrides(c)["train.svreg.coeff"], overrides(c)["train.svreg.directions"]) for c in cmds]
    assert got == [(level, "1", "random"), (level, "100", "random"), (level, "10", "axes"), (level, "10", "random")][:len(ids)]
    assert [overrides(c)["train.run_name"] for c in cmds] == [f"tester-svreg-{i}-6ep-s0" for i in ids]
    assert [overrides(c).get("train.svreg.target_std") for c in cmds] == [None, None, None, "0.3"][:len(ids)]


def test_unknown_id_submits_nothing(tmp_path):
    r = launch(tmp_path, "--dry-run", "screen", "pool-l10", "pool-l7")
    assert r.returncode == 1 and "unknown experiment or stage 'pool-l7'" in r.stderr and r.stdout == ""
    r = launch(tmp_path, "--dry-run", "full", "nope", "0")
    assert r.returncode == 1 and "unknown experiment 'nope'" in r.stderr and r.stdout == ""
    r = launch(tmp_path, "--dry-run", "sweep")
    assert r.returncode == 1 and "unknown subcommand" in r.stderr
    assert launch(tmp_path, "screen").returncode == 1 and launch(tmp_path).returncode == 2


def test_list_shows_every_experiment(tmp_path):
    r = launch(tmp_path, "list")
    assert r.returncode == 0, r.stderr
    ids = [line.split()[0] for line in r.stdout.splitlines()[1:]]
    assert len(ids) == 15 and ids[:4] == ["vicreg", "tok-l10", "pool-l10", "both-l10"] and len(set(ids)) == 15
    assert {"pool-t03-l10", "both-t03-l10"} <= set(ids) and "tok-t03-l10" not in ids


# --- smoke, full -----------------------------------------------------------------------------------

def test_smoke_is_three_fresh_200_step_runs(tmp_path):
    cmds = dry(tmp_path, "smoke")
    assert [overrides(c)["train.svreg.level"] for c in cmds] == ["tokens", "pooled", "both"]
    for cmd in cmds:
        o = overrides(cmd)
        assert "--fresh" in cmd and option(cmd, "--config") == SVREG_CFG
        assert option(cmd, "--sbatch") == "--no-requeue"                   # a requeued --fresh job would start over
        assert (o["train.num_epochs"], o["+train.steps"], o["train.report_every"]) == ("1", "200", "20")
        assert o["train.run_name"] == f"tester-svreg-smoke-{o['train.svreg.level']}" and o["wandb.tags"] == "[svreg,smoke]"
        assert hours(option(cmd, "--time")) <= 0.75


def test_full_is_30_epochs_per_seed_with_continuations(tmp_path):
    cmds = dry(tmp_path, "full", "pool-axes-l10", "0", "1", "2")
    assert [overrides(c)["train.run_name"] for c in cmds] == [f"tester-svreg-pool-axes-l10-s{s}" for s in (0, 1, 2)]
    for seed, cmd in enumerate(cmds):
        o = overrides(cmd)
        assert (o["train.num_epochs"], o["seed"], o["perf"], o["wandb.tags"]) == ("30", str(seed), "gb10_safe", "[svreg,full]")
        assert (o["train.svreg.level"], o["train.svreg.directions"]) == ("pooled", "axes")
        assert int(option(cmd, "--chain")) >= 1 and "--fresh" not in cmd
        assert 9.5 * 1.1 <= hours(option(cmd, "--time")) <= 9.5 * 1.5      # 30 epochs ~ 8-9.5 h
    r = launch(tmp_path, "--dry-run", "full", "pool-l10", "tok-l10")
    assert r.returncode == 1 and "not a number" in r.stderr and r.stdout == ""
    assert launch(tmp_path, "--dry-run", "full", "pool-l10").returncode == 1


def test_screen_and_full_of_one_id_never_share_a_run_name(tmp_path):
    """hpc/train.sh finds "its" checkpoint by run name: a 30-epoch run must not meet the 6-epoch screen's."""
    ids = [line.split()[0] for line in launch(tmp_path, "list").stdout.splitlines()[1:]]
    screens = {overrides(c)["train.run_name"] for c in dry(tmp_path, "screen", *ids)}
    fulls = {overrides(c)["train.run_name"] for i in ids for c in dry(tmp_path, "full", i, "0")}
    assert len(screens) == len(fulls) == len(ids) and not screens & fulls


# --- the whole path: submit_svreg.sh -> submit_train.sh -> sbatch.sh -> sbatch ----------------------

def stub_sbatch(tmp_path):
    record, counter = tmp_path / "sbatch_calls", tmp_path / "counter"
    counter.write_text("100")
    make_stub(tmp_path / "bin" / "sbatch", f'n=$(( $(cat {counter}) + 1 )); echo $n > {counter}\n'
                                           f'echo "CONTINUE_AFTER=${{PC_CONTINUE_AFTER:-}} $*" >> {record}\necho "$n"\n')
    return record


def submit(tmp_path, *args):
    import os
    record = stub_sbatch(tmp_path)
    r = launch(tmp_path, *args, PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", PC_MAIL="")
    return r, record.read_text().splitlines() if record.exists() else []


def test_dry_run_submits_nothing_and_a_real_screen_reaches_sbatch(tmp_path):
    r, calls = submit(tmp_path, "--dry-run", "screen", "2a")
    assert r.returncode == 0 and calls == [] and len(r.stdout.splitlines()) == 4
    r, calls = submit(tmp_path, "screen", "pool-l10")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 1
    assert "--time=2:30:00" in calls[0] and "--job-name=pc-svreg-pool-l10-6ep-s0" in calls[0] and "--gres=gpu:1" in calls[0]
    assert calls[0].endswith(f"hpc/train.sh --config {SVREG_CFG} train.svreg.level=pooled train.svreg.coeff=10 "
                             "train.svreg.directions=random train.num_epochs=6 seed=0 perf=gb10_safe train.save_every=2 "
                             "train.run_name=tester-svreg-pool-l10-6ep-s0 wandb.tags=[svreg,screen]")
    assert "hpc/submit_svreg.sh probe tester-svreg-pool-l10-6ep-s0" in r.stdout


def test_full_run_chain_and_smoke_through_sbatch(tmp_path):
    r, calls = submit(tmp_path, "full", "vicreg", "3")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 3                                           # the job and its continuations
    assert calls[0].startswith("CONTINUE_AFTER= ") and "--dependency" not in calls[0]
    assert calls[1].startswith("CONTINUE_AFTER=101 ") and "--dependency=afterany:101" in calls[1]
    for call in calls:
        assert "--fresh" not in call and "--no-requeue" not in call   # continues from last.pt however it restarts
        assert call.endswith(f"hpc/train.sh --config {VICREG_CFG} train.num_epochs=30 seed=3 perf=gb10_safe "
                             "train.save_every=2 train.run_name=tester-vicreg-s3 wandb.tags=[svreg,full]")
    (tmp_path / "sbatch_calls").unlink()
    r, calls = submit(tmp_path, "smoke")
    assert r.returncode == 0 and len(calls) == 3
    assert all("--no-requeue" in c and "hpc/train.sh --fresh --config" in c and "+train.steps=200" in c for c in calls)


def test_run_sbatch_requeues_and_appends_its_log():
    text = (REPO / "hpc" / "run.sbatch").read_text()
    assert re.search(r"^#SBATCH --requeue$", text, re.M) and re.search(r"^#SBATCH --open-mode=append$", text, re.M)


# --- probe -----------------------------------------------------------------------------------------

def test_probe_defaults_to_the_last_saved_epoch_in_development_mode(tmp_path):
    d = run_dir(tmp_path, "tester-svreg-pool-l10-6ep-s0", "2026-12-09_10-00-00", epochs=(1, 3, 5))
    run_dir(tmp_path, "tester-svreg-pool-l10-6ep-s0-other", "2026-12-09_10-00-00", epochs=(9,))    # another run
    run_dir(tmp_path, "tester-svreg-pool-l1-6ep-s0", "2026-12-09_10-00-00", epochs=(7,))
    (cmd,) = dry(tmp_path, "probe", "tester-svreg-pool-l10-6ep-s0")
    assert cmd[:2] == ["hpc/sbatch.sh", "--gpu"] and "--final" not in cmd
    i = cmd.index("hpc/run.sbatch")
    assert cmd[i + 1:] == ["python", "-m", "preventing_collapse.probe", VICREG_CFG, "--checkpoint", str(d / "ConvEncoder_5.pth"),
                           "wandb.tags=[probe,svreg]"]
    assert "--job-name=pc-probe-svreg-pool-l10-6ep-s0-e5" in cmd and "--time=2:00:00" in cmd
    assert "--no-requeue" in cmd[:i]                                   # a requeued probe would start over


def test_probe_epochs_of_a_continued_run_are_found_in_all_its_directories(tmp_path):
    first = run_dir(tmp_path, "tester-svreg-both-l10-s1", "2026-12-09_10-00-00", epochs=(1, 3))
    second = run_dir(tmp_path, "tester-svreg-both-l10-s1", "2026-12-09_14-00-00", epochs=(5, 11))
    cmds = dry(tmp_path, "probe", "tester-svreg-both-l10-s1", "3", "11")
    assert [option(c, "--checkpoint") for c in cmds] == [str(first / "ConvEncoder_3.pth"), str(second / "ConvEncoder_11.pth")]
    (default,) = dry(tmp_path, "probe", "tester-svreg-both-l10-s1")
    assert option(default, "--checkpoint") == str(second / "ConvEncoder_11.pth")     # 11 > 5 > 3 numerically, not as text
    (by_dir,) = dry(tmp_path, "probe", str(first))                                    # a run directory instead of a name
    assert option(by_dir, "--checkpoint") == str(first / "ConvEncoder_3.pth")
    (by_wandb_name,) = dry(tmp_path, "probe", RUN_PREFIX + "tester-svreg-both-l10-s1", "5")
    assert option(by_wandb_name, "--checkpoint") == str(second / "ConvEncoder_5.pth")


def test_probe_fails_clearly_when_the_run_or_epoch_is_missing_or_ambiguous(tmp_path):
    r = launch(tmp_path, "--dry-run", "probe", "tester-svreg-pool-l10-6ep-s0")
    assert r.returncode == 1 and "no run directory of 'tester-svreg-pool-l10-6ep-s0'" in r.stderr and r.stdout == ""
    a = run_dir(tmp_path, "tester-svreg-pool-l10-6ep-s0", "2026-12-09_10-00-00", epochs=(1, 3))
    r = launch(tmp_path, "--dry-run", "probe", "tester-svreg-pool-l10-6ep-s0", "1", "4")
    assert r.returncode == 1 and "no ConvEncoder_4.pth" in r.stderr and "saved epochs: 1 3" in r.stderr and r.stdout == ""
    b = run_dir(tmp_path, "tester-svreg-pool-l10-6ep-s0", "2026-12-09_12-00-00", epochs=(3,))     # the same epoch twice
    r = launch(tmp_path, "--dry-run", "probe", "tester-svreg-pool-l10-6ep-s0")
    assert r.returncode == 1 and "exists in 2 run directories" in r.stderr and str(a) in r.stderr and str(b) in r.stderr
    assert r.stdout == ""
    run_dir(tmp_path, "tester-svreg-tok-l10-6ep-s0", "2026-12-09_10-00-00")                        # no encoder saved yet
    r = launch(tmp_path, "--dry-run", "probe", "tester-svreg-tok-l10-6ep-s0")
    assert r.returncode == 1 and "no ConvEncoder_<epoch>.pth" in r.stderr
    assert launch(tmp_path, "--dry-run", "probe").returncode == 1


def test_only_final_probe_touches_the_test_split_and_says_so(tmp_path):
    run_dir(tmp_path, "tester-svreg-pool-l10-s0", "2026-12-09_10-00-00", epochs=(27, 29))
    for args in (["probe", "tester-svreg-pool-l10-s0"], ["probe", "tester-svreg-pool-l10-s0", "27", "29"]):
        r = launch(tmp_path, "--dry-run", *args)
        assert r.returncode == 0 and r.stderr == "" and r.stdout
        for cmd in (shlex.split(line) for line in r.stdout.splitlines()):
            assert "--final" not in cmd and cmd[-1] == "wandb.tags=[probe,svreg]"
            assert not any("final" in a for a in cmd if a.startswith("--job-name"))
    r = launch(tmp_path, "--dry-run", "final-probe", "tester-svreg-pool-l10-s0")
    assert r.returncode == 0, r.stderr
    (cmd,) = [shlex.split(line) for line in r.stdout.splitlines()]
    assert cmd.count("--final") == 1 and cmd[cmd.index("--final") - 1].endswith("ConvEncoder_29.pth")
    assert "--no-requeue" in cmd[:cmd.index("hpc/run.sbatch")]
    assert cmd[-1] == "wandb.tags=[probe,svreg,final]" and "--job-name=pc-probe-svreg-pool-l10-s0-final-e29" in cmd
    assert "WARNING" in r.stderr and "TEST split" in r.stderr and "final table" in r.stderr


def test_probe_job_reaches_sbatch_with_the_probe_command(tmp_path):
    d = run_dir(tmp_path, "tester-svreg-pool-l10-6ep-s0", "2026-12-09_10-00-00", epochs=(5,))
    r, calls = submit(tmp_path, "probe", "tester-svreg-pool-l10-6ep-s0")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 1 and "--final" not in calls[0]
    assert "--partition=c12m85-a100-1 --gres=gpu:1" in calls[0] and "--cpus-per-task=8 --mem=64G --time=2:00:00 --no-requeue" in calls[0]
    assert calls[0].endswith(f"hpc/run.sbatch python -m preventing_collapse.probe {VICREG_CFG} "
                             f"--checkpoint {d}/ConvEncoder_5.pth wandb.tags=[probe,svreg]")


def test_probe_cli_has_the_final_flag_the_launcher_passes():
    """`--final` is the probe's own switch for the test split; development mode is its default."""
    from preventing_collapse import probe as PR
    parser = PR.build_parser()
    assert parser.parse_intermixed_args(["cfg.yaml", "--checkpoint", "x.pth", "wandb.tags=[probe,svreg]"]).final is False
    args = parser.parse_intermixed_args(["cfg.yaml", "--checkpoint", "x.pth", "--final", "wandb.tags=[probe,svreg,final]"])
    assert args.final is True and args.overrides == ["wandb.tags=[probe,svreg,final]"]


def test_saved_epochs_match_what_the_trainer_writes():
    """The launcher's default epoch relies on upstream's file name and saving rule."""
    source = (REPO / "physics_jepa" / "train.py").read_text()
    assert 'f"{component.__class__.__name__}_{epoch}.pth"' in source
    assert "(epoch+1) % self.train_cfg.save_every == 0 and epoch > 0" in source
    assert 'f"{run_name}_{date_str}"' in source
