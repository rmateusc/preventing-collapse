import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def clean_wandb_env(monkeypatch, tmp_path):
    """No test may reach a wandb server or pick up the developer's WANDB_* settings."""
    for var in [v for v in os.environ if v.startswith("WANDB_")]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    monkeypatch.setenv("WANDB_SILENT", "true")
    (tmp_path / "wandb").mkdir()
    yield
    import wandb
    if wandb.run is not None:
        wandb.finish()


@pytest.fixture(autouse=True)
def probes_on_cpu(monkeypatch):
    """The suite is CPU-only: the probe linear algebra must not pick up a GPU that happens to be there."""
    from preventing_collapse import probe_eval
    monkeypatch.setattr(probe_eval, "DEFAULT_DEVICE", "cpu")


def pytest_configure(config):
    config.addinivalue_line("markers", "no_reference: test does not need the upstream reference commit")
