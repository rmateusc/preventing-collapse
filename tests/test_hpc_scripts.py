"""hpc/ (NYU HPC Cloud Bursting / Torch): the decisions the scripts make, tested without Slurm,
Apptainer or a GPU.

Hermetic: python, sbatch, srun, sacct, apptainer and nvidia-smi are stubs that only record their
arguments (and environment) and answer as told. Nothing is started.
"""
import gzip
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
                                         ("OUT_OF_MEMORY", False),
                                         # still alive after the wait (requeued): it continues its run itself
                                         ("RUNNING", False), ("PENDING", False), ("REQUEUED", False)])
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
        assert args[args.index("--bind") + 1] == f"{tmp_path}/scratch"


def test_a_previous_job_that_is_still_alive_is_not_continued_in_parallel(tmp_path):
    env, record = fake_cluster(tmp_path, "PENDING")
    r = subprocess.run(["bash", str(HPC / "run.sbatch"), "hpc/train.sh"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "job 11 is still PENDING" in r.stdout and not record.exists()


@pytest.mark.parametrize("earlier_starts, limit, runs", [(None, None, True), (3, None, True), (4, None, False),
                                                        (1, "0", False), (9, "9", True)])
def test_run_sbatch_stops_after_too_many_restarts(tmp_path, earlier_starts, limit, runs):
    """`#SBATCH --requeue` alone would restart a job for ever (PC_MAX_RESTARTS, default 3).

    Counted: how often the script itself started for this job id. SLURM_RESTART_COUNT is ignored, because
    on Cloud Bursting it also counts failed node start-ups of a job that never ran (set to 44 here)."""
    env, record = fake_cluster(tmp_path, "")
    del env["PC_CONTINUE_AFTER"]
    env["SLURM_RESTART_COUNT"] = "44"
    starts = tmp_path / "scratch" / "logs" / ".starts" / "12"
    if earlier_starts is not None:
        starts.parent.mkdir(parents=True)
        starts.write_text(f"{earlier_starts}\n")
    if limit is not None:
        env["PC_MAX_RESTARTS"] = limit
    r = subprocess.run(["bash", str(HPC / "run.sbatch"), "hpc/train.sh"], env=env, capture_output=True, text=True, timeout=60)
    assert record.exists() == runs
    assert starts.read_text().strip() == str((earlier_starts or 0) + 1)
    if runs:
        assert r.returncode == 0, r.stderr
    else:
        assert r.returncode == 1 and f"already started {earlier_starts} times" in r.stderr and "PC_MAX_RESTARTS" in r.stderr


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
                    PC_ACCOUNT="torch_pr_test", PC_MAIL="", PC_SBATCH_GPU="--partition=gpu-p --gres=gpu:1")
    r = subprocess.run(["bash", str(HPC / "submit_train.sh"), "--chain", "2", "--fresh",
                        "seed=0", "train.run_name=x"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "submitted: 101 102 103" in r.stdout
    calls = record.read_text().splitlines()
    assert len(calls) == 3
    first, second, third = calls
    for call in calls:
        assert "--account=torch_pr_test" in call and "--partition=gpu-p --gres=gpu:1" in call
        assert "--mail-user" not in call                          # PC_MAIL empty: no e-mails
        assert call.endswith("seed=0 train.run_name=x")
    assert first.startswith("CONTINUE_AFTER= ") and "--dependency" not in first and "hpc/train.sh --fresh seed=0" in first
    assert second.startswith("CONTINUE_AFTER=101 ") and "--dependency=afterany:101" in second and "--fresh" not in second
    assert third.startswith("CONTINUE_AFTER=102 ") and "--dependency=afterany:102" in third
    assert re.search(r"--output=\S*/scratch/logs/%x-%j\.out", first)
    assert (tmp_path / "scratch" / "logs").is_dir()               # created before submitting


def record_sbatch(tmp_path, *args, **env_extra):
    """Run hpc/sbatch.sh with a stub sbatch; return (result, sbatch arguments, sbatch environment)."""
    bin_dir = tmp_path / "bin"
    make_stub(bin_dir / "sbatch", f'printf "%s\\n" "$@" > {tmp_path}/args\nenv > {tmp_path}/env\necho 7\n')
    env = clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"), **env_extra)
    r = subprocess.run(["bash", str(HPC / "sbatch.sh"), *args], env=env, capture_output=True, text=True, timeout=60)
    args_out = (tmp_path / "args").read_text().splitlines() if (tmp_path / "args").exists() else []
    env_out = dict(l.split("=", 1) for l in (tmp_path / "env").read_text().splitlines() if "=" in l) \
        if (tmp_path / "env").exists() else {}
    return r, args_out, env_out


def test_sbatch_sh_defaults_to_the_course_account_and_partitions(tmp_path):
    r, args, _ = record_sbatch(tmp_path, "--cpu", "--time=1:00", "hpc/setup_env.sbatch")
    assert r.returncode == 0, r.stderr
    assert "--account=ds_ga_1008_002-2026fa" in args and "--export=ALL" in args
    assert args[-3:] == ["--partition=n2c48m24", "--time=1:00", "hpc/setup_env.sbatch"]   # user's options last: they win
    r, args, _ = record_sbatch(tmp_path, "--gpu", "x.sbatch", SBATCH_ACCOUNT="torch_pr_1_2")
    assert "--account=torch_pr_1_2" in args and "--partition=c12m85-a100-1" in args and "--gres=gpu:1" in args
    r, args, _ = record_sbatch(tmp_path, "x.sbatch")
    assert not any(a.startswith("--partition") for a in args)     # neither --cpu nor --gpu: Slurm's default


def test_sbatch_sh_from_inside_a_job_submits_a_clean_one(tmp_path):
    """An Open OnDemand / Jupyter terminal is a Slurm job: its variables must not reach the new job."""
    r, _, env = record_sbatch(tmp_path, "--cpu", "x.sbatch", SLURM_JOB_ID="5", SLURM_MEM_PER_CPU="4000",
                              SLURM_CPUS_PER_TASK="2", SLURM_CONF="/etc/slurm-burst/slurm.conf")
    assert r.returncode == 0, r.stderr
    assert not {"SLURM_JOB_ID", "SLURM_MEM_PER_CPU", "SLURM_CPUS_PER_TASK"} & set(env)
    assert env["SLURM_CONF"] == "/etc/slurm-burst/slurm.conf"
    assert env["THE_WELL_DATA_DIR"] == f"{tmp_path}/scratch/data/the_well"      # hpc/config.sh's paths do


def test_submit_setup_chains_smoke_test_and_download(tmp_path):
    record = tmp_path / "calls"
    counter = tmp_path / "counter"
    counter.write_text("200")
    make_stub(tmp_path / "bin" / "sbatch", f'n=$(( $(cat {counter}) + 1 )); echo $n > {counter}\n'
                                           f'echo "$*" >> {record}\necho "$n"\n')
    env = clean_env(PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"))
    r = subprocess.run(["bash", str(HPC / "submit_setup.sh"), "--download"], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    setup, smoke, download = record.read_text().splitlines()
    assert "--partition=n2c48m24" in setup and setup.endswith("hpc/setup_env.sbatch") and "--dependency" not in setup
    assert "--partition=c12m85-a100-1 --gres=gpu:1" in smoke and "--dependency=afterok:201" in smoke
    assert smoke.endswith("python hpc/smoke_test.py --compile")
    assert "--partition=n2c48m24" in download and "--dependency=afterok:201" in download
    assert download.endswith("hpc/download_data.sh")


# --- hpc/shell.sh ------------------------------------------------------------------------------------

def run_shell_sh(tmp_path, *args, **env_extra):
    make_stub(tmp_path / "bin" / "srun", f'printf "%s\\n" "$@" > {tmp_path}/args\nenv > {tmp_path}/env\n')
    env = clean_env(PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"), **env_extra)
    r = subprocess.run(["bash", str(HPC / "shell.sh"), *args], env=env, capture_output=True, text=True, timeout=60)
    srun_args = (tmp_path / "args").read_text().splitlines() if (tmp_path / "args").exists() else None
    srun_env = (tmp_path / "env").read_text() if (tmp_path / "env").exists() else ""
    return r, srun_args, srun_env


def test_shell_sh_from_an_ood_terminal_starts_a_new_job(tmp_path):
    r, args, env = run_shell_sh(tmp_path, SLURM_JOB_ID="5", SLURM_JOBID="5")
    assert r.returncode == 0, r.stderr
    assert "--partition=interactive" in args and "--pty" in args and "--mem=1G" in args    # its nodes have 1.5 GB
    assert "SLURM_JOB_ID=" not in env and "SLURM_JOBID=" not in env   # else srun starts a step of job 5
    r, args, _ = run_shell_sh(tmp_path, "--gpu", SLURM_JOB_ID="5")
    assert "--partition=c12m85-a100-1" in args and "--gres=gpu:1" in args
    r, args, _ = run_shell_sh(tmp_path, "--cpu", "--mem", "20G", SLURM_JOB_ID="5")
    assert "--partition=n2c48m24" in args and "--mem=20G" in args and "--cpus-per-task=4" in args


def test_shell_sh_refuses_a_plain_ssh_shell(tmp_path):
    r, args, _ = run_shell_sh(tmp_path)
    assert r.returncode == 1 and "tmux" in r.stderr and args is None
    r, args, _ = run_shell_sh(tmp_path, TMUX="/tmp/tmux-1/default,1,0")
    assert r.returncode == 0 and args is not None


# --- hpc/setup_env.sbatch: image, overlay, writable mode ---------------------------------------------

def fake_build(tmp_path, fakeroot_works):
    scratch = tmp_path / "scratch"
    uv_dir = scratch / "env" / "downloads" / "uv-0.13.8"
    uv_dir.mkdir(parents=True)
    make_stub(uv_dir / "uv", "exit 0\n")                          # already downloaded: no network
    template = tmp_path / "overlay-test.ext3.gz"
    with gzip.open(template, "wb") as f:
        f.write(b"ext3 image")
    sif = tmp_path / "image.sif"
    sif.write_text("")
    record = tmp_path / "apptainer_calls"
    make_stub(tmp_path / "bin" / "apptainer",
              f'echo "$*" >> {record}\n'
              'if [[ $1 == --version ]]; then echo "apptainer version 1.4"; exit 0; fi\n'
              f'if [[ " $* " == *" --fakeroot "* ]]; then exit {0 if fakeroot_works else 1}; fi\nexit 0\n')
    env = clean_env(PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", PC_SCRATCH=str(scratch), PC_REPO=str(REPO),
                    PC_OVERLAY_TEMPLATE=str(template), PC_SIF=str(sif), SLURM_TMPDIR=str(tmp_path / "local"),
                    SLURM_JOB_ID="9")
    (tmp_path / "local").mkdir()
    r = subprocess.run(["bash", str(HPC / "setup_env.sbatch")], env=env, capture_output=True, text=True, timeout=60)
    calls = record.read_text().splitlines() if record.exists() else []
    return r, calls, scratch / "env"


@pytest.mark.parametrize("fakeroot_works", [True, False])
def test_setup_env_finds_how_to_write_the_overlay(tmp_path, fakeroot_works):
    r, calls, env_dir = fake_build(tmp_path, fakeroot_works)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (env_dir / "overlay.ext3").read_bytes() == b"ext3 image"
    build = [c for c in calls if "_build_env.sh" in c]
    assert len(build) == 1
    assert ("--fakeroot" in build[0]) == fakeroot_works
    assert f"--overlay {env_dir}/overlay.ext3:rw" in build[0] and build[0].endswith(f"bash {REPO}/hpc/_build_env.sh")
    assert (env_dir / "sif_path").read_text().strip() == str(tmp_path / "image.sif")
    assert "with --fakeroot" in r.stdout if fakeroot_works else "without --fakeroot" in r.stdout


def test_pc_find_sif(tmp_path):
    a, b = tmp_path / "a.sif", tmp_path / "b.sif"
    b.write_text("")
    script = f'source {HPC}/config.sh; pc_find_sif'
    found = lambda **e: subprocess.run(["bash", "-c", script], env=clean_env(**e), capture_output=True, text=True).stdout.strip()
    assert found(PC_SIF_CANDIDATES=f"{a} {b}") == str(b)            # first candidate that exists
    assert found(PC_SIF="/explicit.sif", PC_SIF_CANDIDATES=f"{b}") == "/explicit.sif"


# --- hpc/run.sbatch: push notifications --------------------------------------------------------------

def run_notifying_job(tmp_path, url, container_body="exit 0\n", **env_extra):
    """run.sbatch as job 12 "pc-test", its output going to its log like under Slurm. Returns
    (result, log text, [(curl args, body), ...])."""
    env, _ = fake_cluster(tmp_path, env_extra.pop("previous_state", ""))
    if "PC_CONTINUE_AFTER" not in env_extra:
        del env["PC_CONTINUE_AFTER"]
    env.update(SLURM_JOB_NAME="pc-test", **env_extra)
    if url is not None:
        env["PC_NOTIFY_URL"] = url
    calls = tmp_path / "curl"
    calls.mkdir()
    make_stub(tmp_path / "bin" / "curl", f'n=$(ls {calls} | grep -c args)\nprintf "%s\\n" "$@" > {calls}/$n.args\n'
                                         f'cat > {calls}/$n.body\nexit ${{CURL_EXIT:-0}}\n')
    make_stub(tmp_path / "bin" / "apptainer", container_body)
    log = tmp_path / "scratch" / "logs" / "pc-test-12.out"
    log.parent.mkdir(parents=True)
    with open(log, "w") as out:
        r = subprocess.run(["bash", str(HPC / "run.sbatch"), "hpc/train.sh", "seed=0"], env=env, cwd=tmp_path,
                           stdout=out, stderr=subprocess.PIPE, text=True, timeout=60)
    n = len(list(calls.glob("*.args")))
    sent = [((calls / f"{i}.args").read_text().splitlines(), (calls / f"{i}.body").read_text()) for i in range(n)]
    return r, log.read_text(), sent


def test_run_sbatch_notifies_start_and_end(tmp_path):
    progress = r'printf "loss 0.9\\n 10%%|#  | 20/200\\r 50%%|## | 100/200\\r100%%|###| 200/200\\n"'
    r, log, sent = run_notifying_job(tmp_path, "https://ntfy.sh/pc-topic", progress + "\nexit 0\n")
    assert r.returncode == 0, r.stderr
    assert len(sent) == 2
    (start_args, start), (end_args, end) = sent
    assert start.startswith("pc-test 12 started on ") and "hpc/train.sh seed=0" in start
    assert any(a.startswith("Title: pc-test 12 started on") for a in start_args)
    assert start_args[-1] == "https://ntfy.sh/pc-topic"
    assert end.startswith("pc-test 12 finished after 0:00 h")
    assert "100%|###| 200/200" in end and "100/200" not in end   # only the bar's last state
    assert "[run]" not in end and end.rstrip().endswith("log: " + str(tmp_path / "scratch/logs/pc-test-12.out"))


def test_run_sbatch_failure_notification_is_valid_json(tmp_path):
    import json
    body = 'printf "Traceback\\n\\tfile \\"x.py\\", \\\\ path\\n\\033[31mValueError: bad \\"x\\"\\033[0m\\n"\nexit 3\n'
    r, log, sent = run_notifying_job(tmp_path, "https://hooks.slack.com/services/T/B/C", body)
    assert r.returncode == 3
    assert len(sent) == 2
    for args, payload in sent:
        assert "Content-Type: application/json" in args
        json.loads(payload)                                       # quotes, backslashes, tabs, ESC: still valid
    text = json.loads(sent[1][1])["text"]
    assert text.startswith("pc-test 12 FAILED (exit status 3) after") and 'ValueError: bad "x"' in text
    discord = run_notifying_job(tmp_path / "d", "https://discord.com/api/webhooks/1/abc")[2]
    assert "content" in json.loads(discord[0][1])


def test_run_sbatch_without_url_or_with_a_broken_one(tmp_path):
    r, _, sent = run_notifying_job(tmp_path / "none", None)
    assert r.returncode == 0 and sent == []
    r, _, sent = run_notifying_job(tmp_path / "down", "https://ntfy.sh/x", CURL_EXIT="22")
    assert r.returncode == 0 and len(sent) == 2                   # the job's result does not depend on it
    assert "notification not sent" in r.stderr


def test_run_sbatch_notifications_of_continuation_jobs(tmp_path):
    r, _, sent = run_notifying_job(tmp_path / "skip", "https://ntfy.sh/x", previous_state="COMPLETED",
                                   PC_CONTINUE_AFTER="11")
    assert r.returncode == 0 and sent == []                       # nothing to continue: nothing to report
    r, _, sent = run_notifying_job(tmp_path / "cont", "https://ntfy.sh/x", previous_state="NODE_FAIL",
                                   PC_CONTINUE_AFTER="11")
    assert "continues job 11, which ended NODE_FAIL" in sent[0][1]


def test_run_sbatch_reports_a_job_stopped_by_slurm(tmp_path):
    # Slurm's SIGTERM reaches every process of the job: here the command signals the batch script itself.
    r, _, sent = run_notifying_job(tmp_path, "https://ntfy.sh/x", "kill -TERM $PPID\nexit 143\n")
    assert r.returncode == 143
    assert sent[1][1].startswith("pc-test 12 stopped by Slurm")


def test_notify_sh(tmp_path):
    make_stub(tmp_path / "bin" / "curl", f'cat > {tmp_path}/body\n')
    env = clean_env(PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", PC_SCRATCH=str(tmp_path / "scratch"))
    r = subprocess.run(["bash", str(HPC / "notify.sh")], env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "PC_NOTIFY_URL is not set" in r.stderr
    env["PC_NOTIFY_URL"] = "https://ntfy.sh/x"
    r = subprocess.run(["bash", str(HPC / "notify.sh"), "hello"], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "sent" and (tmp_path / "body").read_text().startswith("hello")


# --- hpc/status.sh -----------------------------------------------------------------------------------

SACCT_ROWS = """58214|ood-jupyter|n2c48m24|CANCELLED by 0|2026-12-05T11:50:00|00:40:00|0:0
58215|pc-setup|n2c48m24|COMPLETED|2026-12-05T12:11:00|00:01:14|0:0
58300|pc-train|c12m85-a100-1|NODE_FAIL|2026-12-05T13:00:00|00:25:00|0:0
58301|pc-oops|c12m85-a100-1|FAILED|2026-12-05T14:00:00|00:01:00|1:0
59649|pc-dryrun|c12m85-a100-1|RUNNING|2026-12-06T10:00:00|00:05:00|0:0
"""


def test_status_sh(tmp_path):
    scratch = tmp_path / "scratch"
    logs = scratch / "logs"
    logs.mkdir(parents=True)
    (logs / "pc-dryrun-59649.out").write_text("[run] start\n 10%|#| 20/200\r 25%|##| 50/200 [01:00<03:00, 1.20s/it]")
    (logs / "pc-oops-58301.out").write_text("[run] start\nTraceback\n  raise ValueError\nValueError: boom\n[run] exit status 1\n")
    (logs / "pc-train-58300.out").write_text("epoch 3\n")
    run_dir = scratch / "checkpoints" / "run-a_2026-12-05"
    run_dir.mkdir(parents=True)
    (run_dir / "last.pt").write_text("")
    bin_dir = tmp_path / "bin"
    (tmp_path / "sacct_rows").write_text(SACCT_ROWS)
    make_stub(bin_dir / "sacct", f'cat {tmp_path}/sacct_rows\n')
    make_stub(bin_dir / "squeue", 'if [[ " $* " == *" -h "* ]]; then printf "59649|pc-dryrun|gres/gpu:1\\n'
                                  '59641|ood-jupyter|N/A\\n"; else echo "  JOBID NAME"; fi\n')
    make_stub(bin_dir / "srun", f'printf "%s\\n" "$@" > {tmp_path}/srun_args\nenv > {tmp_path}/srun_env\n'
                                'printf "97, 12000\\n95, 12000\\n0, 12000\\n98, 12000\\n96, 12000\\n"\n')
    make_stub(bin_dir / "sshare", 'echo " ds_ga_1008_002-2026fa||cpu=999,gres/gpu=999"\n'
                                  'echo "tester|cpu=360000,gres/gpu=18000|cpu=600,mem=0,gres/gpu=30,gres/gpumem=0"\n')
    env = clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", PC_SCRATCH=str(scratch), USER="tester",
                    SLURM_JOB_ID="59641", SLURM_JOBID="59641")
    r = subprocess.run(["bash", str(HPC / "status.sh")], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    history = out.split("== jobs of the last 2 days")[1].split("==")[0]
    assert "ood-jupyter" not in history
    assert re.search(r"58215 +pc-setup .* COMPLETED .*0:0 +ok", history)
    assert re.search(r"58300 .* NODE_FAIL .*node lost", history) and "12-05 13:00" in history
    assert "50/200 [01:00<03:00, 1.20s/it]" in out
    assert "GPU: 97% 95% 0% 98% 96%   memory 11.7 GB" in out
    srun_args = (tmp_path / "srun_args").read_text().splitlines()
    assert "--jobid=59649" in srun_args and "--overlap" in srun_args
    assert "SLURM_JOB_ID=" not in (tmp_path / "srun_env").read_text()   # a step of 59649, not of this terminal
    bad = out.split("did not end well")[1]
    assert "ValueError: boom" in bad and "epoch 3" in bad
    assert "min ago   run-a_2026-12-05" in out or re.search(r"\d+ min ago +run-a_2026-12-05", out)
    assert "GPU hours: 0.5 used of 300, 299.5 left" in out
    assert "CPU hours: 10.0 used of 6000, 5990.0 left" in out
