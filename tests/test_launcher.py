"""scripts/launch_train.sh: the preflight and the tmux job must see the same path / wandb variables.

Hermetic: the launcher is copied into a fake repository whose `.venv/bin/python` and `tmux` are
stubs that only record their environment and arguments. Nothing is started.
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parent.parent / "scripts" / "launch_train.sh"
PASSED = ["THE_WELL_DATA_DIR", "JEPA_OUT_PATH", "JEPA_CACHE_PATH", "WANDB_MODE", "WANDB_PROJECT"]


def make_stub(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def fake_repo(tmp_path, preflight_exit=0):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(LAUNCHER, repo / "scripts" / "launch_train.sh")
    make_stub(repo / "scripts" / "thermal_guard.sh", "exit 0\n")
    (repo / ".env").write_text("THE_WELL_DATA_DIR=/from/dotenv\n")
    record = tmp_path / "record"
    record.mkdir()
    make_stub(repo / ".venv" / "bin" / "python",
              f'printf "%s\\n" "$@" > {record}/python_args\n'
              + "".join(f'echo "{v}=${{{v}:-<unset>}}" >> {record}/python_env\n' for v in PASSED)
              + f'echo "preflight ok"; echo "  data:      ${{THE_WELL_DATA_DIR:-<unset>}}/active_matter/data"; echo "  out_path:  ${{JEPA_OUT_PATH:-<unset>}}"\nexit {preflight_exit}\n')
    bin_dir = tmp_path / "bin"
    make_stub(bin_dir / "tmux", f'if [[ $1 == has-session ]]; then exit 1; fi\nprintf "%s\\n" "$@" > {record}/tmux_args\n')
    make_stub(bin_dir / "nvidia-smi", "exit 0\n")
    make_stub(bin_dir / "pgrep", "exit 1\n")   # hermetic: a thermal guard really running on this machine must not fail the test
    return repo, record, bin_dir


def launch(repo, bin_dir, extra_env, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "JEPA_", "THE_WELL_"))}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env.update(extra_env)
    return subprocess.run(["bash", str(repo / "scripts" / "launch_train.sh"), *args], env=env, capture_output=True, text=True, timeout=60)


def test_job_gets_the_same_variables_as_the_preflight(tmp_path):
    repo, record, bin_dir = fake_repo(tmp_path)
    shell_env = {"THE_WELL_DATA_DIR": "/from/shell/data", "JEPA_OUT_PATH": "/from/shell/out", "WANDB_MODE": "offline"}
    r = launch(repo, bin_dir, shell_env, "train.num_epochs=1")
    assert r.returncode == 0, r.stderr
    preflight_env = dict(line.split("=", 1) for line in (record / "python_env").read_text().splitlines())
    tmux_args = (record / "tmux_args").read_text().splitlines()
    passed = dict(tmux_args[i + 1].split("=", 1) for i, a in enumerate(tmux_args) if a == "-e")
    for var in PASSED:
        if preflight_env[var] == "<unset>":
            assert var not in passed        # unset in the shell: the job falls back to .env, like the preflight
        else:
            assert passed[var] == preflight_env[var] == shell_env[var]
    assert set(passed) == set(shell_env)
    # the resolved paths are shown to the user
    assert "data:      /from/shell/data/active_matter/data" in r.stdout and "out_path:  /from/shell/out" in r.stdout
    assert "--preflight" in (record / "python_args").read_text()
    assert "train.num_epochs=1" in tmux_args[-1] and "thermal_guard.sh" in tmux_args[-1]


def test_nothing_is_started_when_the_preflight_fails(tmp_path):
    repo, record, bin_dir = fake_repo(tmp_path, preflight_exit=1)
    r = launch(repo, bin_dir, {})
    assert r.returncode == 1 and "preflight failed, nothing was started" in r.stderr
    assert not (record / "tmux_args").exists()
