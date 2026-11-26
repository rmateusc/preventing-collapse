# preventing-collapse

Final project for Deep Learning (Fall 2026): designing an anti-collapse criterion
for a JEPA trained on The Well `active_matter` dataset. See `project.pdf`.

## Upstream code

`physics_jepa/`, `configs/` (except `train_activematter_fall26.yaml`),
`scripts/` (except `download_well.sh`) and `requirements.txt` are a verbatim copy
of the baseline repository

- https://github.com/helenqu/physical-representation-learning
- commit `bb77f7b` ("add requirements.txt"), copied 2026-11-25

Its original README is kept at `docs/upstream_README.md`. Our additions:

- `configs/train_activematter_fall26.yaml`, the single-GPU reference config from the project brief
- `scripts/download_well.sh`, dataset download helper
- `pyproject.toml` / `uv.lock`, a pinned environment replacing upstream's loose `requirements.txt`

## Setup

Install [uv](https://docs.astral.sh/uv/) and create the environment. Python 3.11
is pinned via `.python-version`; `uv sync` downloads it if needed, installs every
dependency from `uv.lock`, and installs `physics_jepa` in editable mode.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

On Linux x86_64 the default PyPI `torch` wheel bundles its own CUDA runtime, so no
system CUDA toolkit is needed, only a recent NVIDIA driver. Check with:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Log in to Hugging Face (needed to download The Well datasets):

```bash
uv run hf auth login
```

## Data

Download the `active_matter` dataset (~55 GB) with:

```bash
./download_well.sh [LOCAL_DIR]
```

`LOCAL_DIR` defaults to `/scratch/$USER/data/active_matter` on Torch and
`~/datasets/active_matter` elsewhere. Extra flags are passed to `hf download`,
e.g. `./download_well.sh ~/datasets/active_matter --include 'data/valid/*'`.

## Running the upstream scripts

All upstream launch scripts in `scripts/<dataset>/` source `scripts/env_setup.sh`
first. It still contains upstream's placeholder paths; edit it to point at this
repo and the dataset before using those scripts, e.g.

```bash
source /path/to/preventing-collapse/.venv/bin/activate
cd /path/to/preventing-collapse
export THE_WELL_DATA_DIR=/scratch/$USER/data   # parent dir containing active_matter/
```

The upstream `run_train_jepa.sh` scripts assume 8 GPUs (`torchrun --nproc_per_node=8`).
For a single GPU, run the module directly with the Fall 26 config:

```bash
uv run python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml
```
