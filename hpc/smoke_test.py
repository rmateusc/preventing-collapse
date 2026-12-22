"""Check the cluster environment before queueing real work: one minute, any job type.

    hpc/submit_setup.sh            (runs it on a GPU after the environment build), or on its own:
    hpc/sbatch.sh --gpu --cpus-per-task=4 --mem=16G --time=0:20:00 --job-name=pc-smoke hpc/run.sbatch python hpc/smoke_test.py --compile
    hpc/sbatch.sh --cpu --cpus-per-task=2 --mem=8G --time=0:10:00 --job-name=pc-smoke-cpu hpc/run.sbatch python hpc/smoke_test.py

Prints one line per check and exits 1 if a required one fails. Required: the packages import, the
paths are on scratch and the output folders writable, git works (the tracker records the commit and
diff of every run), and in a GPU job: CUDA works and a forward / backward of the model's 7x7x7
depthwise Conv3d runs. Reported only: whether the dataset is there yet, whether a C compiler exists
(torch.compile, i.e. perf=gb10_fast, needs one) and, with --compile, whether torch.compile really works.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
failures = []


def report(ok, name, detail="", required=True):
    tag = "ok  " if ok else ("FAIL" if required else "warn")
    print(f"[{tag}] {name}: {detail}", flush=True)
    if not ok and required:
        failures.append(name)


def check_imports():
    import h5py
    import the_well  # noqa: F401
    import torch
    import wandb

    import physics_jepa.train_jepa  # noqa: F401
    import preventing_collapse.train  # noqa: F401

    report(True, "imports", f"python {platform.python_version()} ({sys.executable}), torch {torch.__version__} "
                            f"(CUDA runtime {torch.version.cuda}), h5py {h5py.__version__}, wandb {wandb.__version__}")
    report(Path(preventing_collapse.train.__file__).resolve().is_relative_to(REPO), "editable install",
           f"preventing_collapse from {Path(preventing_collapse.train.__file__).parent}")


def check_paths():
    home = Path.home().resolve()
    for var in ["THE_WELL_DATA_DIR", "JEPA_OUT_PATH", "JEPA_CACHE_PATH", "WANDB_DIR", "HF_HOME",
                "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"]:
        value = os.environ.get(var)
        if not value:
            report(False, f"path {var}", "not set (hpc/config.sh not sourced?)")
            continue
        on_home = Path(value).resolve().is_relative_to(home)
        report(not on_home, f"path {var}", value + ("  <- under $HOME: fills the home quota" if on_home else ""))
    for var in ["JEPA_OUT_PATH", "JEPA_CACHE_PATH", "WANDB_DIR"]:
        path = Path(os.environ.get(var, "/nonexistent"))
        try:
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path):
                pass
            report(True, f"writable {var}", str(path))
        except OSError as e:
            report(False, f"writable {var}", f"{path}: {e}")
    data = Path(os.environ.get("THE_WELL_DATA_DIR", "/nonexistent")) / "active_matter" / "data"
    counts = {split: len(list((data / split).glob("*.hdf5"))) for split in ("train", "valid", "test")}
    report(all(counts.values()), "dataset", f"{data}: {counts} hdf5 files"
           + ("" if all(counts.values()) else "  (download: see hpc/README.md)"), required=False)


def check_tools():
    git = shutil.which("git")
    if git:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        report(r.returncode == 0, "git", f"{git}, commit {r.stdout.strip() or r.stderr.strip()[:200]}")
    else:
        report(False, "git", "not in the container: runs would be logged without commit / code state")
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    report(bool(cc), "C compiler", cc or "none: torch.compile (perf=gb10_fast) cannot work; "
                                       "perf=reference / gb10_safe do not need it", required=False)


def check_gpu(compile_too):
    import torch

    if not torch.cuda.is_available():
        report(False, "CUDA", f"not available (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}); "
                              "needs --gres=gpu:1 on the job and --nv on apptainer")
        return
    props = torch.cuda.get_device_properties(0)
    report(True, "CUDA", f"{props.name}, {props.total_memory / 2**30:.0f} GiB, capability {props.major}.{props.minor}, "
                         f"cuDNN {torch.backends.cudnn.version()}")
    # the layer that dominates the reference step (docs/performance.md): native depthwise 7x7x7 Conv3d
    conv = torch.nn.Conv3d(128, 128, 7, padding=3, groups=128).cuda()
    x = torch.randn(8, 128, 2, 28, 28, device="cuda", requires_grad=True)
    for _ in range(2):
        conv(x).square().mean().backward()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        conv(x).square().mean().backward()
    torch.cuda.synchronize()
    report(True, "depthwise Conv3d fwd+bwd", f"{(time.perf_counter() - t) / 5 * 1e3:.1f} ms per call (batch 8, 128 ch)")
    if compile_too:
        try:
            f = torch.compile(lambda a: torch.nn.functional.gelu(a) * 2)
            y = f(torch.randn(64, 64, device="cuda"))
            torch.cuda.synchronize()
            report(bool(torch.isfinite(y).all()), "torch.compile", "works (perf=gb10_fast possible)", required=False)
        except Exception as e:
            report(False, "torch.compile", f"{type(e).__name__}: {str(e)[:300]}", required=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true", help="also try torch.compile on the GPU (~1 min)")
    args = parser.parse_args()
    print(f"smoke test on {platform.node()}, job {os.environ.get('SLURM_JOB_ID', 'none')}", flush=True)
    try:
        check_imports()
    except Exception as e:
        report(False, "imports", f"{type(e).__name__}: {e}")
    check_paths()
    check_tools()
    gpu_job = shutil.which("nvidia-smi") is not None and "GPU " in subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    if gpu_job:
        check_gpu(args.compile)
    else:
        print("[skip] GPU checks: no GPU in this job", flush=True)
    print("smoke test " + ("FAILED: " + ", ".join(failures) if failures else "passed"), flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
