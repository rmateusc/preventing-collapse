# preventing-collapse

## Setup

Install [uv](https://docs.astral.sh/uv/) and create the environment:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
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
