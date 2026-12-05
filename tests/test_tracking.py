"""Settings precedence, representation metrics, code-state capture, small helpers."""
import math
import subprocess

import pytest
import torch
from omegaconf import OmegaConf

from preventing_collapse import repr_metrics as M
from preventing_collapse import tracking as T


# ---- where runs go: env > config > defaults ----

def test_defaults():
    s = T.resolve_wandb_settings(None)
    assert (s["entity"], s["project"]) == ("preventing-collapse", "experiment")
    assert s["mode"] == "offline"  # conftest sets WANDB_MODE=offline for every test


def test_default_mode_is_online(monkeypatch):
    monkeypatch.delenv("WANDB_MODE")
    assert T.resolve_wandb_settings(None)["mode"] == "online"


def test_config_overrides_defaults_and_entry_point_arguments(monkeypatch):
    monkeypatch.delenv("WANDB_MODE")
    cfg = OmegaConf.create({"wandb": {"entity": "e-cfg", "project": "p-cfg", "mode": "disabled",
                                      "group": "g-cfg", "name": None, "tags": ["t-cfg"]}})
    s = T.resolve_wandb_settings(cfg, name="n-arg", group="g-arg", tags=["t-arg"])
    assert s == {"entity": "e-cfg", "project": "p-cfg", "mode": "disabled", "group": "g-cfg",
                 "name": "n-arg", "tags": ["t-arg", "t-cfg"]}


def test_env_overrides_config(monkeypatch):
    cfg = OmegaConf.create({"wandb": {"entity": "e-cfg", "project": "p-cfg", "mode": "online", "group": "g-cfg", "name": "n-cfg", "tags": ["a"]}})
    for var, value in {"WANDB_ENTITY": "e-env", "WANDB_PROJECT": "p-env", "WANDB_MODE": "offline",
                       "WANDB_RUN_GROUP": "g-env", "WANDB_NAME": "n-env", "WANDB_TAGS": "a, b"}.items():
        monkeypatch.setenv(var, value)
    s = T.resolve_wandb_settings(cfg, name="n-arg", group="g-arg")
    assert s == {"entity": "e-env", "project": "p-env", "mode": "offline", "group": "g-env", "name": "n-env", "tags": ["a", "b"]}


def test_only_rank_zero_and_enabled_runs_are_tracked():
    assert not T.init_run(None, rank=1).active
    tracker = T.init_run(None, enabled=False)
    assert not tracker.active and tracker.run is None
    assert tracker.train_metrics(0, 0) == {} and tracker.val_metrics(0) == {} and tracker.system_metrics() == {}


def test_init_run_records_config_seed_git_and_code_state(tmp_path):
    cfg = OmegaConf.create({"out_path": "/x/seed-sweep/run", "train": {"lr": 1.0}})
    tracker = T.init_run(cfg, job_type="baseline", name="n", group="g", tags=["t"])
    run = tracker.run
    assert run.job_type == "baseline" and run.group == "g" and run.name == "n"
    assert set(run.tags) == {"t", "seeds"}          # 'seed' in out_path -> a tag, not another project
    config = dict(run.config)
    assert config["train"] == {"lr": 1.0}
    assert "seed" in config and config["seed"] is None   # unseeded runs say so explicitly
    assert set(config["git"]) >= {"commit", "branch", "dirty", "code_state"}
    assert {"torch", "host", "argv"} <= set(config["env"])


def test_group_from_checkpoint():
    assert T.group_from_checkpoint("/c/am-4frames-cnn-jepa-x_2026-11-25_23-10-01/ConvEncoder_29.pth") == "am-4frames-cnn-jepa-x"
    assert T.group_from_checkpoint(None, default="d") == "d"


# ---- representation metrics on matrices with known answers ----

def test_isotropic_covariance():
    s = M.covariance_stats(torch.eye(4) * 4.0)
    assert s["std_mean"] == pytest.approx(2.0) and s["std_min"] == pytest.approx(2.0)
    assert s["erank"] == pytest.approx(4.0) and s["pr"] == pytest.approx(4.0)
    assert s["corr_offdiag_abs"] == pytest.approx(0.0)


def test_rank_one_covariance_is_full_collapse_onto_a_line():
    v = torch.tensor([1.0, 2.0, 3.0])
    s = M.covariance_stats(torch.outer(v, v))
    assert s["erank"] == pytest.approx(1.0, abs=1e-6) and s["pr"] == pytest.approx(1.0, abs=1e-6)
    assert s["corr_offdiag_abs"] == pytest.approx(1.0)
    assert s["std_min"] == pytest.approx(1.0) and s["std_mean"] == pytest.approx(2.0)


def test_two_unequal_directions():
    s = M.covariance_stats(torch.diag(torch.tensor([3.0, 1.0, 0.0])))
    p = torch.tensor([0.75, 0.25])
    assert s["erank"] == pytest.approx(math.exp(-(p * p.log()).sum().item()))
    assert s["pr"] == pytest.approx(16.0 / 10.0)
    assert s["std_min"] == pytest.approx(0.0)       # a dead dimension


def test_constant_embeddings():
    s = M.stats(torch.ones(10, 3))
    assert s["std_mean"] == 0.0 and s["erank"] == 1.0 and s["pr"] == 1.0


def test_moments_over_batches_equal_the_covariance_of_all_rows():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 5, generator=g, dtype=torch.float64) @ torch.randn(5, 5, generator=g, dtype=torch.float64)
    m = M.Moments()
    for chunk in x.split(7):
        m.update(chunk)
    assert torch.allclose(m.covariance(), torch.cov(x.T), atol=1e-10)
    assert M.Moments().covariance() is None


def test_row_views():
    x = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    rows = M.to_rows(x)
    assert rows.shape == (40, 3) and torch.equal(rows[0], x[0, :, 0, 0]) and torch.equal(rows[-1], x[1, :, 3, 4])
    assert torch.allclose(M.to_pooled_rows(x), x.mean(dim=(2, 3)))
    assert M.to_pooled_rows(torch.ones(4, 3)).shape == (4, 3)
    assert M.to_rows(torch.ones(2, 3, 2, 2, 2)).shape == (16, 3)


# ---- helpers ----

def test_epoch_length():
    assert T.epoch_length(1618, {}) == 1618
    assert T.epoch_length(1618, {"steps": 40}) == 42   # upstream breaks after batch index steps + 1
    assert T.epoch_length(10, {"steps": 40}) == 10


def test_check_writable(tmp_path):
    T.check_writable(tmp_path / "a" / "b")             # creatable, nothing created
    assert not (tmp_path / "a").exists()
    with pytest.raises(RuntimeError, match="not writable"):
        T.check_writable("/proc/definitely/not/here")


# ---- code state: what is needed to rebuild the source of a run, and nothing secret ----

def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "t@example.com")
    git(r, "config", "user.name", "t")
    (r / "tracked.py").write_text("a = 1\n")
    (r / ".gitignore").write_text("ignored/\n*.secret\n")
    git(r, "add", ".")
    git(r, "commit", "-q", "-m", "init")
    return r


def test_code_state_patch_reproduces_the_working_tree(repo, tmp_path, monkeypatch):
    (repo / "tracked.py").write_text("a = 2\n")
    (repo / "new_module.py").write_text("b = 1\n")
    (repo / "configs").mkdir()
    (repo / "configs" / "subset.json").write_text('{"subset_indices": [1]}\n')
    (repo / "ignored").mkdir()
    (repo / "ignored" / "big.txt").write_text("IGNORED-CONTENT\n")
    (repo / "api.secret").write_text("IGNORED-SECRET\n")
    # untracked and NOT git-ignored: must still stay out of the patch
    leaks = {
        ".env": "WANDB_API_KEY=UNTRACKED-SECRET\n", ".env.local": "TOKEN=UNTRACKED-SECRET\n",
        "credentials.json": '{"k": "UNTRACKED-SECRET"}\n', ".netrc": "machine x password UNTRACKED-SECRET\n",
        "service_account.json": '{"k": "UNTRACKED-SECRET"}\n', "my_token.txt": "UNTRACKED-SECRET\n",
        "aws_secret.py": "K = 'UNTRACKED-SECRET'\n", "server.pem": "UNTRACKED-SECRET\n", "deploy.key": "UNTRACKED-SECRET\n",
        "id_rsa": "UNTRACKED-SECRET\n", ".pypirc": "password = UNTRACKED-SECRET\n", "notes.rst": "UNTRACKED-SECRET\n",
        "data.csv": "UNTRACKED-SECRET\n", "no_extension": "UNTRACKED-SECRET\n",
    }
    for name, text in leaks.items():
        (repo / name).write_text(text)
    (repo / "blob.py").write_bytes(b"\x00\x01\x02")
    monkeypatch.setattr(T, "CODE_STATE_MAX_FILE_BYTES", 1000)
    (repo / "huge.txt").write_text("x" * 2000)

    patch, info = T.code_state_patch(repo)
    assert "a = 2" in patch and "b = 1" in patch and "subset_indices" in patch
    assert "SECRET" not in patch and "IGNORED" not in patch
    assert info["included_untracked"] == ["configs/subset.json", "new_module.py"]
    assert info["skipped_untracked"] == sorted([*leaks, "blob.py", "huge.txt"])   # names only
    assert "SECRET" not in str(info) or all("SECRET" not in v for v in leaks)      # nothing but names is recorded
    assert not info["truncated"]

    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo), str(clone))
    (tmp_path / "state.patch").write_text(patch)
    git(clone, "apply", str(tmp_path / "state.patch"))
    assert (clone / "tracked.py").read_text() == "a = 2\n" and (clone / "new_module.py").read_text() == "b = 1\n"


@pytest.mark.parametrize("name, allowed", [
    ("pkg/mod.py", True), ("configs/a.yaml", True), ("b.yml", True), ("pyproject.toml", True), ("scripts/run.sh", True),
    ("README.md", True), ("setup.cfg", True), ("requirements.txt", True), ("configs/x.json", True),
    ("credentials.json", False), ("pkg/data.json", False), (".netrc", False), ("a/.netrc", False), (".pypirc", False),
    ("Credentials.yaml", False), ("api_SECRET.py", False), ("token.txt", False), ("refresh_tokens.md", False),
    ("cert.pem", False), ("private.key", False), ("id_rsa", False), ("id_rsa.pub", False), (".env", False),
    (".env.production", False), (".env.example", False), ("notebook.ipynb", False), ("weights.pth", False), ("Makefile", False),
])
def test_untracked_file_allowed(name, allowed):
    assert T.untracked_file_allowed(name) is allowed


def test_code_state_survives_a_non_utf8_filename(repo):
    import os
    bad = os.fsencode(str(repo)) + b"/caf\xe9.py"
    with open(bad, "wb") as f:
        f.write(b"x = 1\n")
    (repo / "ok.py").write_text("y = 1\n")
    patch, info = T.code_state_patch(repo)
    assert info["included_untracked"] == ["ok.py"]
    assert len(info["skipped_untracked"]) == 1 and info["skipped_untracked"][0].endswith(".py")
    import json
    json.dumps(info)                               # still storable in the run config
    assert "y = 1" in patch and "x = 1" not in patch


def test_code_state_failure_never_stops_a_run(monkeypatch, capsys):
    def boom(root=None):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "boom")

    monkeypatch.setattr(T, "code_state_patch", boom)
    tracker = T.init_run(OmegaConf.create({"train": {}}), name="n")     # must not raise
    assert tracker.active
    info = dict(tracker.run.config)["git"]["code_state"]
    assert "UnicodeDecodeError" in info["error"] and info["file"] is None
    assert "WARNING: could not record the code state" in capsys.readouterr().out


def test_code_state_patch_is_size_capped(repo, monkeypatch):
    monkeypatch.setattr(T, "CODE_STATE_MAX_BYTES", 50)
    (repo / "tracked.py").write_text("a = 3\n" * 100)
    patch, info = T.code_state_patch(repo)
    assert info["truncated"] and len(patch.encode()) <= 50


def test_code_state_file_is_saved_with_the_run():
    tracker = T.init_run(OmegaConf.create({"train": {}}), name="n")
    info = dict(tracker.run.config)["git"]["code_state"]
    if info.get("file"):  # running inside the project's git repository
        import os
        assert os.path.isfile(os.path.join(tracker.run.dir, T.CODE_STATE_FILE))
        assert ".env" not in info["included_untracked"]


def test_system_watcher_measures_time_frozen_by_sigstop():
    """sys/guard_paused_s_total: a SIGSTOPped process sees a gap in its 1 Hz ticker."""
    import os, signal, sys, time
    code = ("import time, sys\n"
            "from preventing_collapse.sysmon import SystemWatcher\n"
            "w = SystemWatcher(interval=0.2, stall_threshold=1.0).start()\n"
            "print('up', flush=True); sys.stdin.readline()\n"
            "s = w.snapshot(); print(s['sys/guard_pauses_total'], s['sys/guard_paused_s_total'], flush=True)\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "up"
        time.sleep(0.6)
        os.kill(p.pid, signal.SIGSTOP)
        time.sleep(2.5)
        os.kill(p.pid, signal.SIGCONT)
        time.sleep(0.6)
        p.stdin.write("\n"); p.stdin.flush()
        pauses, seconds = p.stdout.readline().split()
        assert int(pauses) == 1 and 2.0 <= float(seconds) <= 3.2
    finally:
        if p.poll() is None:
            p.kill()
