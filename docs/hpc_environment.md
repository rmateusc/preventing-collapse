# HPC environment and portable execution

## Scope and existing environment

These are commands for a project owner to execute on NYU Cloud Bursting. They have not been run by the coding agent. Do not execute installation or data commands on the Mac. Preserve the existing installation and historical `jobs/baseline.sbatch`, `jobs/baseline_test.sbatch`, and `jobs/vicreg_full.sbatch`.

The owner reports this working stack; it is not a locally verified environment lock:

| Component | Reported setting |
|---|---|
| Course allocation | `ds_ga_1008_002-2026fa` |
| GPU partition | `c12m85-a100-1` |
| GPU | One A100 |
| Singularity image | `/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif` |
| Persistent overlay | `$PROJECT_ROOT/env/dl_project.ext3` |
| Miniforge environment | `dl_project` |
| Python | 3.11.18 (latest owner report) |
| PyTorch / CUDA build | 2.8.0+cu126 / 12.6 |
| torchvision | 0.23.0 (earlier owner report) |
| NumPy | 2.4.6 (latest owner report) |
| Matplotlib | 3.11.2; installed without other dependency upgrades per owner |
| Activation | `/ext3/env.sh` inside the overlay |
| Dataset dependency | `the-well`; installed version unknown |
| Logging | Offline W&B by default |

`requirements.txt` was inspected: it uses lower bounds and an unpinned `the-well`, not exact environment versions. Do not infer a historical lockfile from it. HPC site policy, image availability, quotas, and installed CLI versions must be checked on the actual cluster.

## Project directories and preflight

Set these in the HPC shell before the following commands. For the original owner, the default root is `/scratch/af5338/dl_project`.

```bash
export PROJECT_ROOT="/scratch/$USER/dl_project"
export REPO_ROOT="$PROJECT_ROOT/physical-representation-learning"
export CONTAINER_IMAGE="/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif"
export CONTAINER_OVERLAY="$PROJECT_ROOT/env/dl_project.ext3"
export THE_WELL_DATA_DIR="$PROJECT_ROOT/data"

command -v singularity
command -v git
test -r "$CONTAINER_IMAGE"
bash "$REPO_ROOT/scripts/hpc/init_project.sh"
```

The initialization script only creates missing directories and displays filesystem space. Also inspect your site's scratch quota; `df` does not detect per-user quota exhaustion. Reserve space for the overlay, environment packages, dataset, Hugging Face cache, checkpoints, and embeddings. Determine dataset size from the pinned remote revision before acquisition; no unmeasured capacity estimate is asserted here.

Use the existing repository checkout. If provisioning a new teammate checkout, clone the private project into the configured `REPO_ROOT` only when that destination does not exist, using the teammate's own GitHub access. Never embed access tokens in scripts.

## Reuse first; provision only an absent overlay

If the overlay exists, **skip creation and installation**. Do not attach it read-write while another job is using it. Normal jobs use `:ro`.

For a new installation, review storage availability and choose an overlay size suitable for the environment. The following example allocates 16 GiB and explicitly refuses an existing destination:

```bash
test ! -e "$CONTAINER_OVERLAY" || { echo 'Overlay exists; stop and reuse it'; exit 1; }
df -h "$PROJECT_ROOT/env"
singularity overlay create --help
singularity overlay create --size 16384 --create-dir /ext3 "$CONTAINER_OVERLAY"
```

Confirm that the installed Singularity supports `--create-dir`, and that the resulting `/ext3` is writable by your user. If site policy requires a prebuilt ext3 template or different ownership setup, use the NYU-supported procedure; do not overwrite the working overlay or guess privilege commands.

Provisioning is a manual, single-writer operation. Enter the **new** overlay read-write:

```bash
singularity exec --overlay "$CONTAINER_OVERLAY":rw \
    --bind "$PROJECT_ROOT:$PROJECT_ROOT" "$CONTAINER_IMAGE" /bin/bash
```

Inside that container, use a site-approved Miniforge Linux installer downloaded separately from the official [Miniforge releases](https://github.com/conda-forge/miniforge/releases). Pin and record its release and verify its published checksum before execution. Substitute the real installer path below; the commands deliberately do not fetch a moving installer automatically.

```bash
test ! -e /ext3/miniforge3 || { echo 'Miniforge already exists; stop'; exit 1; }
bash /path/to/verified/Miniforge3-Linux-installer.sh -b -p /ext3/miniforge3
source /ext3/miniforge3/etc/profile.d/conda.sh
conda create -y -n dl_project python=3.11
conda activate dl_project
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r "$REPO_ROOT/requirements.txt"
python -m pip check
```

The core wheel command follows the [official PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/). This attempts to recreate the reported core stack; unpinned dependencies may resolve differently. Record the resulting environment. No editable installation is needed; run modules from the repository root. If `REPO_ROOT` was not inherited, set it to the actual mounted checkout before dependency installation.

Create activation only if absent, inside the new overlay:

```bash
(set -o noclobber; cat > /ext3/env.sh <<'ACTIVATE'
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate dl_project
ACTIVATE
)
source /ext3/env.sh
python -c 'import torch, torchvision, h5py, hydra, the_well; print(torch.__version__, torchvision.__version__, torch.version.cuda)'
exit
```

The generic runner checks `/ext3/env.sh` on execution and fails if it is missing. It does not create or repair an environment.

## Export the actual installed environment

Run against the existing overlay read-only; the destination uses a fresh timestamp directory. These outputs stay on scratch, not in the implementation commit.

```bash
export ENV_EXPORT="$PROJECT_ROOT/provenance/environment-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$ENV_EXPORT"
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --cpu -- bash -c '
    conda env export > "$ENV_EXPORT/conda-environment.yml"
    conda list --explicit > "$ENV_EXPORT/conda-explicit.txt"
    python -m pip freeze > "$ENV_EXPORT/pip-freeze.txt"
    python -m pip check > "$ENV_EXPORT/pip-check.txt"
    python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)" > "$ENV_EXPORT/torch-build.txt"
'
singularity --version > "$ENV_EXPORT/singularity-version.txt"
sha256sum "$CONTAINER_IMAGE" > "$ENV_EXPORT/image.sha256"
git -C "$REPO_ROOT" rev-parse HEAD > "$ENV_EXPORT/source-revision.txt"
```

Review exports for private URLs, credentials, or personal paths before sharing a sanitized scientific environment record. Hash the overlay only when no writer is attached if recording its identity.

## Active Matter acquisition and verification

Reuse the existing `$THE_WELL_DATA_DIR/active_matter` first. Never download locally. The official [Active Matter Hugging Face repository](https://huggingface.co/datasets/polymathic-ai/active_matter/tree/main) contains the dataset; [Hugging Face download documentation](https://huggingface.co/docs/hub/en/datasets-downloading) describes the dataset CLI. No model weights are needed.

On HPC, inspect `hf download --help`, the remote layout and size, and select an immutable dataset revision. `huggingface_hub` supplies `hf`; if absent, install it only in a separately reviewed environment provisioning step, recording its version. Do not mutate an overlay in use by jobs.

Inside the activated container, with the data root mounted, the acquisition template is:

```bash
export HF_HOME="$PROJECT_ROOT/huggingface-cache"
export DATASET_REVISION='REPLACE_WITH_VERIFIED_DATASET_COMMIT'
test "$DATASET_REVISION" != REPLACE_WITH_VERIFIED_DATASET_COMMIT || { echo 'Set a verified dataset revision first'; exit 1; }
# Refuse an existing destination; this workflow never repairs/overwrites it.
test ! -e "$THE_WELL_DATA_DIR/active_matter" || { echo 'Dataset exists; verify and reuse it'; exit 1; }
hf download polymathic-ai/active_matter --repo-type dataset \
    --revision "$DATASET_REVISION" --include 'data/train/*' 'data/valid/*' '*.yaml' \
    --local-dir "$THE_WELL_DATA_DIR/active_matter"
```

Train and validation only are acquired for development. Do not download/access test data until explicitly authorized under the finalized protocol. Verify the selected revision actually has the expected paths before running; if not, stop rather than rearranging splits. Record the revision and download command in scratch provenance. A failed partial download requires explicit inspection before any retry; the guard intentionally refuses an existing directory.

Verify existing or newly acquired data without starting training:

```bash
test -d "$THE_WELL_DATA_DIR/active_matter/data/train"
test -d "$THE_WELL_DATA_DIR/active_matter/data/valid"
find "$THE_WELL_DATA_DIR/active_matter/data/train" "$THE_WELL_DATA_DIR/active_matter/data/valid" \
    -type f \( -name '*.h5' -o -name '*.hdf5' \) -print
```

Inventory files and check HDF5 readability, scalar names/order, trajectory lengths, and dataset revision on HPC before constructing the evaluation protocol. File presence alone does not validate counts, split independence, content integrity, or label alignment. Hashes can identify local artifacts but need a trusted manifest to establish download integrity. Do not use arbitrary subsets to force reported assignment counts. The standardized dataset verification interface belongs to Commit 2.1.

## Portable explicit-command launcher

`jobs/experiment.sbatch` delegates to `scripts/hpc/run_container.sh`. Both use configurable roots, preserve argv without `eval`, and run the existing overlay read-only. The runner binds project/repository/data roots, sets offline W&B unless explicitly overridden, logs the source revision, dirty status, timestamp, host, and command, then sources activation and executes exactly the supplied command. It does not change training configuration, architecture, or checkpoint behavior.

Before any submission, create the log directory: SLURM opens logs before executing the job. Resource/output overrides are `sbatch` options, not shell expansions in `#SBATCH` directives.

Check-only example (no container process or Python command is executed; paths and Singularity availability are checked):

```bash
bash "$REPO_ROOT/scripts/hpc/run_container.sh" --check-only -- \
    python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml
```

The following is an **owner-executed training submission example**, not a request to launch training. It preserves the full-job configuration overrides while writing a separate run destination:

```bash
mkdir -p "$PROJECT_ROOT/logs"
bash "$REPO_ROOT/scripts/hpc/job_control.sh" submit \
    "$PROJECT_ROOT/provenance/submissions/vicreg-future-$(date -u +%Y%m%dT%H%M%SZ)" -- \
    --export=ALL --job-name=vicreg-future --time=14:00:00 \
    --output="$PROJECT_ROOT/logs/%x_%j.out" \
    --error="$PROJECT_ROOT/logs/%x_%j.err" \
    "$REPO_ROOT/jobs/experiment.sbatch" -- \
    python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    +train.save_every_steps=256 train.run_name=vicreg-future \
    "out_path=$PROJECT_ROOT/checkpoints/vicreg_future"
```

No training is the default: a missing explicit command fails. Override `--account`, `--partition`, `--cpus-per-task`, `--mem`, `--time`, and GPU resources with site-approved values as needed. The default job requests one A100. CPU-only execution requires **both** `--cpu` for the runner and the course CPU resource overrides `--partition=n2c48m24 --gres=none --mem=16G`; `--cpu` alone only omits container GPU passthrough. The n2c48m24 nodes have approximately 24 GB RAM, so the GPU-default 32G request is unsuitable. The diagnostic launcher now defaults to 16G; the GPU evaluation/generic defaults remain unchanged. GPU diagnostic jobs should explicitly request 32G with A100 resources. Submission acceptance does not establish actual memory usage.

For evaluation, pass `python -m frozen_eval.evaluate` and its arguments through the generic launcher, or use the dedicated evaluation job. Use the [frozen evaluation harness](evaluation_harness.md) added in Commit 2.3; do not substitute the currently incompatible historical linear path. Use `$PROJECT_ROOT/evaluation` for outputs and never a checkpoint path. The method-specific `jobs/evaluate.sbatch` launcher is now available.

SLURM requeue is not full training-state restoration: the instructor checkpoints contain component weights only. The new generic job and evaluation launcher now include the brief-required requeue directive (added in Commit 2.3); neither implements full state restoration. Interrupted evaluation may require fresh output/cache destinations.

## Local verification and remaining HPC checks

Run `python3 -m unittest discover -s tests -v` and `bash -n scripts/hpc/init_project.sh scripts/hpc/run_container.sh jobs/experiment.sbatch` from the repository root. Local checks cover Bash syntax, help/error behavior, and argument preservation using temporary mock commands/files. They do not prove Singularity mounting, overlay permissions, CUDA compatibility, download integrity, or scheduler allocation. No real container, dependency installation, data download, HPC connection, or job submission is performed locally. Validate those on HPC only with explicit authorization.

## Checked submissions and current validation

Use `scripts/hpc/job_control.sh submit NEW_RECORD_DIR -- ...` for checked owner submissions and `require-completed RECORD_DIR` before dependent stages. Only a successful, validated parsable response publishes a job ID. Missing/failed/pending/ambiguous upstream accounting blocks progression. An invalid successful scheduler response may still correspond to a real job; inspect response/queue before retrying. See [the runbook](hpc_smoke_tests.md) for exact failure-safe commands and [the findings](hpc_validation_followup.md) for the owner-reported 82-test/GPU-extraction validation. None of these HPC operations was performed by the agent. No new training is authorized by this follow-up; the training launcher example above remains a reference only.
