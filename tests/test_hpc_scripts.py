"""hpc/ (NYU Torch): the decisions the batch scripts make, tested without Slurm, Apptainer or a GPU.

Hermetic: python, sbatch, sacct, apptainer and nvidia-smi are stubs that only record their arguments
(and environment) and answer as told. Nothing is started.
"""
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

import toy
from preventing_collapse import resume as R

REPO = Path(__file__).resolve().parent.parent
HPC = REPO / "hpc"

NO_CHECKPOINT = "--resume auto: no checkpoint of run"
FINISHED = "already completed all"


def make_stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PC_", "SLURM_", "SBATCH_", "JEPA_", "THE_WELL_", "TMUX"))}
    env.update(extra)
    return env


def test_scripts_parse():
    for script in sorted(HPC.glob("*.sh")) + sorted(HPC.glob("*.sbatch")):
        r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert r.returncode == 0, f"{script.name}: {r.stderr}"


# --- hpc/train.sh: continue, start or skip ---------------------------------------------------------

def test_train_sh_matches_the_messages_resume_py_prints(tmp_path):
    text = (HPC / "train.sh").read_text()
    assert f'"{FINISHED}"' in text and f'"{NO_CHECKPOINT}"' in text
    cfg = toy.toy_cfg(tmp_path)
    with pytest.raises(R.ResumeError) as e:
        R.find_resume_checkpoint("auto", cfg)
    assert NO_CHECKPOINT in str(e.value)
    with pytest.raises(R.ResumeError) as e:
        R._validate({"epoch": cfg.train.num_epochs - 1, "step_in_epoch": None}, "run/last.pt", cfg, check_config=False)
    assert FINISHED in str(e.value)


PREFLIGHT_ANSWERS = {
    "resumable": ("preflight ok\n  resume:    /out/run_2026/last.pt", 0),
    "finished": (f"cannot resume: /out/run/last.pt: this run {FINISHED} 30 epochs; nothing to resume.", 1),
    "none": (f"cannot resume: {NO_CHECKPOINT} 'x' under /out. Pass the same overrides as the original run.", 1),
    "broken": ("no HDF5 files in /data/active_matter/data/train", 1),
}


def run_train_sh(tmp_path, answer, *args):
    record = tmp_path / "calls"
    out, code = PREFLIGHT_ANSWERS[answer]
    stub = tmp_path / "python"
    make_stub(stub, f'echo "$*" >> {record}\n'
                    f'if [[ " $* " == *" --preflight "* ]]; then echo "{out}" >&2; exit {code}; fi\nexit 0\n')
    r = subprocess.run(["bash", str(HPC / "train.sh"), *args], cwd=REPO, capture_output=True, text=True, timeout=60,
                       env=clean_env(PC_PYTHON=str(stub), JEPA_OUT_PATH="/out"))
    calls = record.read_text().splitlines() if record.exists() else []
    return r, calls


def test_train_sh_continues_an_interrupted_run(tmp_path):
    r, calls = run_train_sh(tmp_path, "resumable", "seed=0")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 2 and "--preflight" in calls[0] and "--resume auto" in calls[0]
    assert calls[1].endswith("configs/train_activematter_fall26.yaml seed=0 --resume auto")


def test_train_sh_starts_a_run_without_checkpoint(tmp_path):
    r, calls = run_train_sh(tmp_path, "none", "--config", "configs/other.yaml", "seed=0")
    assert r.returncode == 0, r.stderr
    assert calls[-1] == "-m preventing_collapse.train configs/other.yaml seed=0"


def test_train_sh_does_nothing_for_a_finished_run(tmp_path):
    r, calls = run_train_sh(tmp_path, "finished")
    assert r.returncode == 0 and "nothing to do" in r.stdout
    assert len(calls) == 1                                        # the preflight only


def test_train_sh_stops_on_any_other_preflight_error(tmp_path):
    r, calls = run_train_sh(tmp_path, "broken")
    assert r.returncode == 1 and "no HDF5 files" in r.stderr
    assert len(calls) == 1


def test_train_sh_fresh_and_explicit_resume_skip_the_decision(tmp_path):
    r, calls = run_train_sh(tmp_path, "broken", "--fresh", "seed=0")
    assert r.returncode == 0 and calls == ["-m preventing_collapse.train configs/train_activematter_fall26.yaml seed=0"]
    (tmp_path / "calls").unlink()
    r, calls = run_train_sh(tmp_path, "broken", "--resume", "/out/run_2026")
    assert r.returncode == 0 and calls == ["-m preventing_collapse.train configs/train_activematter_fall26.yaml --resume /out/run_2026"]


# --- hpc/run.sbatch + hpc/container.sh: continuation jobs ------------------------------------------

def fake_cluster(tmp_path, previous_state):
    scratch = tmp_path / "scratch"
    env_dir = scratch / "env"
    env_dir.mkdir(parents=True)
    (env_dir / "overlay.ext3").write_text("")
    (env_dir / "sif_path").write_text("/images/test.sif\n")
    bin_dir = tmp_path / "bin"
    record = tmp_path / "apptainer_args"
    make_stub(bin_dir / "sacct", f'echo "{previous_state}"\n')
    make_stub(bin_dir / "nvidia-smi", "echo 'No devices were found'; exit 6\n")
    make_stub(bin_dir / "apptainer", f'printf "%s\\n" "$@" > {record}\n')
    env = clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", PC_SCRATCH=str(scratch), PC_REPO=str(REPO),
                    SLURM_JOB_ID="12", SLURM_CPUS_PER_TASK="3", PC_CONTINUE_AFTER="11", PC_SACCT_WAIT="0")
    return env, record


@pytest.mark.parametrize("state, runs", [("TIMEOUT", True), ("PREEMPTED", True), ("NODE_FAIL", True), ("", True),
                                         ("COMPLETING", True),   # stays transitional: give up waiting, continue
                                         ("COMPLETED", False), ("FAILED", False), ("CANCELLED by 1234", False),
                                         ("OUT_OF_MEMORY", False)])
def test_continuation_runs_only_after_an_interruption(tmp_path, state, runs):
    env, record = fake_cluster(tmp_path, state)
    r = subprocess.run(["bash", str(HPC / "run.sbatch"), "hpc/train.sh", "seed=0"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert record.exists() == runs, r.stdout
    if runs:
        args = record.read_text().splitlines()
        assert args[:2] == ["exec", "--overlay"] and args[2] == f"{tmp_path}/scratch/env/overlay.ext3:ro"
        assert "--nv" not in args                                 # nvidia-smi lists no GPU: a CPU job
        assert "/images/test.sif" in args and args[-2:] == ["hpc/train.sh", "seed=0"]


def test_continuation_waits_for_the_final_state(tmp_path):
    env, record = fake_cluster(tmp_path, "")
    calls = tmp_path / "sacct_calls"
    make_stub(tmp_path / "bin" / "sacct", f'echo x >> {calls}\n'
                                          f'if (( $(wc -l < {calls}) < 3 )); then echo COMPLETING; else echo COMPLETED; fi\n')
    r = subprocess.run(["bash", str(HPC / "run.sbatch"), "hpc/train.sh"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "ended COMPLETED: nothing to continue" in r.stdout and not record.exists()
    assert len(calls.read_text().splitlines()) == 3


def test_container_sh_refuses_the_login_node(tmp_path):
    env, record = fake_cluster(tmp_path, "")
    del env["SLURM_JOB_ID"]
    r = subprocess.run(["bash", str(HPC / "container.sh"), "python", "-V"], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "not inside a Slurm job" in r.stderr and not record.exists()


# --- hpc/submit_train.sh: the chain ------------------------------------------------------------------

def test_submit_train_chains_continuations(tmp_path):
    record = tmp_path / "sbatch_calls"
    counter = tmp_path / "counter"
    counter.write_text("100")
    bin_dir = tmp_path / "bin"
    make_stub(bin_dir / "sbatch",
              f'n=$(( $(cat {counter}) + 1 )); echo $n > {counter}\n'
              f'echo "CONTINUE_AFTER=${{PC_CONTINUE_AFTER:-}} $*" >> {record}\necho "$n;torch"\n')
    env = clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"),
                    PC_ACCOUNT="torch_pr_test", PC_MAIL="")
    r = subprocess.run(["bash", str(HPC / "submit_train.sh"), "--chain", "2", "--gpu", "h100", "--fresh",
                        "seed=0", "train.run_name=x"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "submitted: 101 102 103" in r.stdout
    calls = record.read_text().splitlines()
    assert len(calls) == 3
    first, second, third = calls
    for call in calls:
        assert "--account=torch_pr_test" in call and "--constraint=h100" in call and "--gres=gpu:1" in call
        assert "--mail-user" not in call                          # PC_MAIL empty: no e-mails
        assert call.endswith("seed=0 train.run_name=x")
    assert first.startswith("CONTINUE_AFTER= ") and "--dependency" not in first and "hpc/train.sh --fresh seed=0" in first
    assert second.startswith("CONTINUE_AFTER=101 ") and "--dependency=afterany:101" in second and "--fresh" not in second
    assert third.startswith("CONTINUE_AFTER=102 ") and "--dependency=afterany:102" in third
    assert re.search(r"--output=\S*/scratch/logs/%x-%j\.out", first)
    assert (tmp_path / "scratch" / "logs").is_dir()               # created before submitting


def test_sbatch_sh_needs_an_account(tmp_path):
    bin_dir = tmp_path / "bin"
    make_stub(bin_dir / "sbatch", "exit 0\n")
    env = clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"))
    r = subprocess.run(["bash", str(HPC / "sbatch.sh"), "hpc/setup_env.sbatch"], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "no Slurm account" in r.stderr
