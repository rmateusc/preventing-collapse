# Environment record

Latest owner-reported HPC validation at b80126a: Python 3.11.18, PyTorch 2.8.0+cu126, NumPy 2.4.6 and Matplotlib 3.11.2; all 82 then-current tests passed. Matplotlib installation did not upgrade existing dependencies. These are owner-supplied observations, not independent agent access or a complete lockfile. See [the evidence record](docs/hpc_validation_followup.md).

The reported working HPC stack is Python 3.11, PyTorch 2.8.0 (CUDA 12.6 build), torchvision 0.23.0, The Well and the dependencies in `requirements.txt`, inside the existing Singularity/Conda overlay. These versions are owner-reported; the installed environment has not been exported or independently inspected by the agent.

- Core dependencies: `requirements.txt` (unchanged upstream lower bounds, not a lockfile).
- Optional headless plotting dependency: `requirements-visualization.txt` (Matplotlib; installed version must be recorded).
- [Setup, activation, protection of existing overlays, and exact environment export commands](docs/hpc_environment.md).
- [CPU-first environment/integration checks before GPU requests](docs/hpc_smoke_tests.md).

Run modules from the repository root. There is no editable-install package metadata. Actual project compute occurs on NYU Cloud Bursting through the existing `/ext3/env.sh` activation and read-only overlay; do not install the full stack or download Active Matter on the local Mac. Review missing-package installation on HPC separately, use a single writer or cloned environment, and never modify an overlay while jobs use it. Export actual Conda/pip versions and image identity before claiming an exact reproducible environment. Matplotlib is optional for `--no-plots` diagnostics.
