# Post-Training Framework

A modular, configuration-driven framework for **SFT** (Supervised Fine-Tuning) and **DPO** (Direct Preference Optimization). Built on **TRL**, **DeepSpeed**, and **Accelerate** with multi-node **SLURM** support.

This repo supports two training backends:
- **TRL** -- SFT and DPO via `accelerate launch`
- **LlamaFactory** -- SFT, DPO, long-context tuning via Singularity containers

## Table of Contents

- [Quick Start](#quick-start)
- [Run SFT using a pre-built container](#-run-sft-using-a-pre-built-container)
- [Run SFT on MareNostrum 5 (MN5)](#run-sft-on-marenostrum-5-mn5)
- [Project Structure](#-project-structure)
- [Design Philosophy](#-design-philosophy)
- [Feature Guide](#-feature-guide)
  - [Training Methods](#1-training-methods)
  - [Data Pipeline](#2-data-pipeline)
  - [Training Length](#3-training-length)
  - [Infrastructure & Compute](#4-infrastructure--compute)
  - [Checkpointing](#5-checkpointing)
  - [Environment Modes](#6-environment-modes)
  - [Logging & Experiment Tracking](#7-logging--experiment-tracking)
- [Run Outputs & Directory Layout](#-run-outputs--directory-layout)

## Quick Start

### Installation

This project uses `uv` for dependency management. To create the Python environment, run:

```bash
uv sync
```

To include dev dependencies (required for pre-commit):

```bash
uv sync --extra dev
```

To include the TRL training stack:

```bash
uv sync --extra trl
```

This does not install `flash-attn` (Flash Attention 2). Add it for configs that set `attn_implementation: flash_attention_2`:

```bash
uv sync --extra trl --extra flash-attn-2
```

The `flash-attn-2` extra is pinned to one prebuilt wheel: flash-attn 2.8.3 for CUDA 12.6, torch 2.9, and Python 3.12 on Linux x86_64. For any other combination, activate your environment, print its versions, and install the matching wheel from the [wheel search page](https://mjunya.com/flash-attention-prebuild-wheels/). For example, for CUDA 13.0, torch 2.10, and Python 3.12:

```bash
python -c "import sys, torch; print(sys.version, torch.__version__)"
uv pip install "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.0/flash_attn-2.8.3+cu130torch2.10-cp312-cp312-linux_x86_64.whl"
```

> [!NOTE]
> A later `uv sync` removes a wheel that you installed by hand. Without `flash-attn`, `flash_attention_2` runs on the Hub kernel `kernels-community/flash-attn2` if `kernels` is installed and the kernel can be downloaded or is cached. Otherwise the job stops with an `ImportError` when it loads the model.

### Pre-commit Hooks

This project uses [pre-commit](https://pre-commit.com) with **ruff** (lint + format) and **black** (format). To install the hooks:

```bash
uv run pre-commit install
```

Hooks will now run automatically on every `git commit`. To run them manually against all files:

```bash
uv run pre-commit run --all-files
```

### Local Training (Single-Node)

To run training locally, use `accelerate launch`. You must specify the distributed flags explicitly.

#### SFT example

```bash
accelerate launch \
    --num_machines 1 \
    --num_processes 4 \
    --dynamo_backend=inductor \
    --use_deepspeed \
    --same_network \
    --rdzv_backend static \
    --mixed_precision bf16 \
    scripts/train.py \
    --config configs/trl/sft.yaml \
    training.max_steps=100 \
    offline=true
```

#### DPO example

```bash
accelerate launch \
    --num_machines 1 \
    --num_processes 4 \
    --dynamo_backend=inductor \
    --use_deepspeed \
    --same_network \
    --rdzv_backend static \
    --mixed_precision bf16 \
    scripts/train.py \
    --config configs/trl/dpo.yaml \
    training.max_steps=100 \
    offline=true
```

> [!NOTE]
> The `--mixed_precision` flag passed to `accelerate launch` must match `model.dtype` in your config.

### SLURM Submission (Multi-Node)

For cluster environments, use the submission script. It auto-generates a SLURM batch script based on your YAML configuration and submits it.

- SLURM job template: `src/post_training/slurm/job.sh.jinja`

```bash
python scripts/submit.py --config configs/trl/sft.yaml
```

For the full tokenize-then-train workflow in a container, see [Run SFT using a pre-built container](#-run-sft-using-a-pre-built-container).

## 🚀 Run SFT using a pre-built container

This guide fine-tunes a given checkpoint with SFT on a SLURM cluster, with training inside a Singularity (or Apptainer) container. It takes two jobs, both submitted from the login node with the same config:

1. **[Tokenize the datasets](#step-1-tokenize-the-datasets)**: a `--tokenize-only` job on 1 GPU. It loads, filters, tokenizes, and packs the data, writes the result to the Hugging Face datasets cache, and exits.
2. **[Train](#step-2-train)**: the full job. It finds the processed data in the cache, skips preprocessing, and trains.

Tokenizing first keeps the multi-node allocation from sitting idle during CPU-bound preprocessing, and it surfaces data and chat-template problems in a small job.

The example config is [`configs/trl/prelude-sft.yaml`](configs/trl/prelude-sft.yaml). It fine-tunes a 9B checkpoint on LUMI, with the tokenizer from a separate repo. For your own run, copy it and replace the checkpoint, data, container paths, and SLURM account.

### Before you start

The login node needs only the base dependencies from [Installation](#installation), because the training stack lives in the container. Run every `submit.py` command from the repository root, inside that environment. Relative paths in the config (`container.env_file`, `paths.output_base`) resolve against the root, and `submit.py` copies the code from it.

#### Configure the container

Set these fields in your copy of `prelude-sft.yaml`:

- **`container.image`**: the Singularity image. It must contain the training stack.
- **`container.path`**: `PATH` inside the container. It must include the directory with `python` and `accelerate`.
- **`container.bind_mounts`**: the host paths the job uses: the output directory, the Hugging Face cache, and any local checkpoint or dataset. Bind each one at the same path, and use real paths, not symlinks.
- **`container.env_file`**: sets the Hugging Face cache; see [Write the env file](#write-the-env-file).
- **`run_name`**: a fixed name, so both steps share one run directory and the same frozen code.

#### Write the env file

The job sources `container.env_file` on the host before it starts the container, then passes the Hugging Face cache variables into the container. The repository ships `env/jupiter.env` as an example. Create one for your cluster, such as `env/lumi.env`:

```bash
export HF_HOME=/scratch/<project>/<user>/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
```

- Export `HF_HOME`, `HF_HUB_CACHE`, and `HUGGINGFACE_HUB_CACHE`. The job script runs with `set -u`, so a missing one stops it with `unbound variable`. `HF_DATASETS_CACHE` defaults to `$HF_HOME/datasets`.
- Use `export NAME=value` lines. `submit.py` reads these lines before it prefetches, so the login node downloads into the cache that the job reads.
- Keep `HF_HOME` inside a bind mount.

### Step 1: Tokenize the datasets

```bash
python scripts/submit.py --config configs/trl/prelude-sft.yaml --tokenize-only
```

On the login node, `submit.py`:

1. reads the Hugging Face cache variables from the env file,
2. downloads the checkpoint, tokenizer, and datasets into that cache (`prefetch_assets: true`, the default),
3. prints a submission review and asks for confirmation (`--confirm` skips it),
4. freezes the config and code into the run directory, and submits the job on 1 node with 1 GPU. The other `slurm` values (account, partition, CPUs, memory, wall time) stay as configured.

In the container, the job loads the tokenizer and chat template, then loads and filters the datasets. It builds the trainer, which loads the checkpoint, then tokenizes and packs the data. It prints one decoded sample and exits.

Preprocessing is CPU-bound. Keep `data.num_proc` and `sft.dataset_num_proc` at or below `slurm.cpus_per_task`, and give the job enough wall time. `slurm.*` overrides do not change the processed data, so Step 1 can use its own:

```bash
python scripts/submit.py --config configs/trl/prelude-sft.yaml --tokenize-only 'slurm.wall_time="08:00:00"'
```

> [!NOTE]
> Quote `slurm.wall_time` on the command line as shown. Unquoted, `24:00:00` parses as the integer `86400`, which SLURM reads as minutes.

Before Step 2, read `<run_dir>/slurm/slurm-<id>.out`:

- It shows the `Tokenized dataset preview` block and `--tokenize-only set — exiting after trainer initialization.` Check that the preview follows the chat template's format.
- A warning `... rows, ... with an all-zero assistant mask` means more than 1% of the rows were dropped. A warning that rows are cut `PART-WAY THROUGH their supervised span` means those rows train on truncated answers. Raise `sft.max_seq_length`, or set `sft.truncated_span_action: drop`, then run Step 1 again.
- A `ValueError` stops the job if the chat template lacks `{% generation %}` markers or if no row survives the filter.

### Step 2: Train

```bash
python scripts/submit.py --config configs/trl/prelude-sft.yaml
```

Use the same config and the same overrides as Step 1, except for `slurm.*`. `submit.py` renders `<run_dir>/slurm/job.sh` again without `--tokenize-only` and submits it on all nodes. In the container, each preprocessing stage finds its output in the datasets cache and loads it, and training starts. Before the wall time runs out, the job requeues itself and resumes from the latest checkpoint in `<run_dir>/checkpoints/`.

The cache is hit only when every input to the data pipeline is unchanged. Between the two steps, keep these identical:

| Keep identical | Why |
|---|---|
| `data.*` | datasets, weights, transforms, seed, and chat template |
| `sft.max_seq_length`, `sft.packing`, `sft.truncated_span_action` | row filtering, truncation, and packing |
| `model.name_or_path`, `model.revision`, `model.tokenizer_name_or_path`, `model.tokenizer_revision` | the tokenizer |
| `container.image` | the library versions that compute the cache keys |
| `container.env_file` | the cache location (`HF_DATASETS_CACHE`) |
| `run_name` | the frozen transforms and chat templates |

To confirm the cache hit, open the training job's `<run_dir>/slurm/slurm-<id>.err`: the `Tokenizing train dataset` and `Packing train dataset` progress bars must not appear. If they do, an input in the table changed, or `datasets` warned in Step 1 that a function `couldn't be hashed properly`. Either way, the training job processes the data again from scratch.

### Run in an allocation that an external orchestrator owns

An external orchestrator (for example an [oellm-autoexp](https://github.com/OpenEuroLLM/oellm-autoexp) pool) can own the SLURM allocation and the restarts. In that case, do not submit `job.sh`. Its requeue and resubmission commands act on the allocation, which is not yours. Use the launch script instead:

```bash
# New run: the full submission phase (prefetch, run directory, frozen config and code), but no sbatch
python scripts/submit.py --config configs/trl/prelude-sft.yaml --prepare-only

# Run directory that already exists (for example to continue a run): only adds the launch files
python scripts/render_launch_script.py --run-dir <run_dir>
```

Both commands write `<run_dir>/slurm/launch.sh` and a copy of `container.env_file` as `<run_dir>/slurm/launch.env`. The orchestrator runs the launch script in an srun step that has one task for each node:

```bash
srun --nodes=N --ntasks=N --ntasks-per-node=1 bash <run_dir>/slurm/launch.sh
```

- The launch script has no `#SBATCH` header, no requeue and no resubmission. It reads only the `SLURM_STEP_*` variables, so the step can be a part of a larger allocation.
- It stops if the step does not have `slurm.num_nodes` nodes. The gradient accumulation and the checkpoints are valid for one world size only.
- A new start of the same launch script resumes from the latest complete checkpoint in `<run_dir>/checkpoints/`.
- The step can run as a different Unix user (the owner of the allocation). That user must be able to read the container, the model, the datasets and the cache, and to write to the run directory.

An orchestrator that prepares the run directory itself calls one command for the two cases. It asks no questions, and it can be called again for the same run:

```bash
python scripts/prepare_run.py --config configs/trl/prelude-sft.yaml run_name=my-run \
    --num-nodes 8 --gpus-per-node 4
```

- No `<run_dir>/config.yaml`: a new run, prepared as with `submit.py --prepare-only`. If the file exists: a continued run. The frozen config and code stay as they are, and only the launch files are written again.
- `run_name` is mandatory, in the config file or as an override.
- `--num-nodes` and `--gpus-per-node` are optional. With them, a different value in the config file is an error.
- A config that is different from the frozen config of a continued run is an error.
- `--check` does all checks and writes nothing.
- The command sets `umask 002` for its own process, so the run directory is writable for the group. The job can run as a different Unix user.
- The last line on stdout is the result: `PREPARE_RUN_RESULT {"run_dir": ..., "launch_script": ..., "new_run": ...}`. The exit code is 0 only on success.

## Run SFT on MareNostrum 5 (MN5)

### Local Setup

Since there is no internet access on MN5, you will need to ensure that all necessary dependencies and data are available on the MN5 file system before running SFT.

The following must be present on MN5 before running SFT
1. The base model
2. The base tokenizer
3. The dataset

Download them on a machine with internet access (for example, `hf download <repo_id> --local-dir <dir>` for the model and the tokenizer), then copy them to MN5 with `rsync` or `scp`.

The container used for SFT is available in `/gpfs/projects/ehpc533/containers/post-training.sif`
The environment to use for submitting post-training jobs can be found in `/gpfs/projects/ehpc533/environments/post-training-venv`

### Configuration setup
Now, update the environment file (`env/mn5.env`) and the sft config (`configs/trl/sft_prelude_mn5.yaml`) with your paths.

In `env/mn5.env`, it is:
```
export HF_HOME=/your/hf/path/here
```
In `configs/trl/sft_prelude_mn5.yaml`, they're the following keys:

```
offline: true                          # must be true, MN5 has no internet access
run_name: "your-run-name"              # must be set, see "Running SFT on MN5"
container:
  bind_mounts:
    - /path/to/your/user
  env_file: env/mn5.env                # path to the env file, relative to the repository root
model:
  name_or_path: "/path/to/your/model"
  tokenizer_name_or_path: "/path/to/your/tokenizer/if/not/the/models/default"
data:
  datasets:
    - name: "your-dataset-name"
      path: "/path/to/your/dataset"
      split: "train"
      weight: 1.0
      transform: null
paths:
  output_base: /path/to/your/outputs   # the run directories are created here
slurm:
  account: your_account                # change these if you are not in ehpc533
  qos: your_qos
```

Notes on the paths:
- Use absolute paths for the model, the tokenizer and the dataset. The job runs from the run directory, so relative paths do not resolve there.
- Every path the job uses must be inside one of the `bind_mounts`: this repository, `HF_HOME`, the model, the tokenizer, the dataset and `paths.output_base`. Add more bind mounts if they are not all below one directory.

### Running SFT on MN5
Run all commands from the root of this repository. The path in `container.env_file` resolves against the root, and `submit.py` copies the code from it.

First, activate the job submission environment
```
module load hdf5 python
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1

source /gpfs/projects/ehpc533/environments/post-training-venv/bin/activate
```

Then, submit the job to tokenize the dataset
```
python scripts/submit.py --config configs/trl/sft_prelude_mn5.yaml --tokenize-only # The first run tokenizes the dataset using a single GPU. This run will not perform SFT.
```

`submit.py` prints a review of the submission and asks for confirmation. Add `--confirm` to skip it.

Wait until the tokenize job is complete (`squeue -u $USER`). Then read `<run_dir>/slurm/slurm-<job_id>.out` and check the `Tokenized dataset preview` block.

Then, submit the SFT job
```
python scripts/submit.py --config configs/trl/sft_prelude_mn5.yaml
```

Do not change the config or `env/mn5.env` between the two jobs, except for `slurm.*`. The SFT job reuses the tokenized dataset only if `run_name`, `data.*`, `sft.*`, the model and tokenizer paths, `container.*` and `HF_HOME` are the same.

### Logs
- The job output is in `<run_dir>/slurm/slurm-<job_id>.out` and `.err`.
- WandB runs are saved offline in the run directory. MN5 cannot sync them. Copy the run's `wandb/` directory to a machine with internet access and run `wandb sync <offline-run-dir>` there.

## 📂 Project Structure

```text
post-training/
├── configs/
│   ├── trl/
│   │   └── sft.yaml              # TRL SFT example config
│   ├── llamafactory/
│   │   └── long-context.yaml     # LlamaFactory long-context SFT config
│   └── deepspeed/
│       ├── zero2.yaml            # DeepSpeed ZeRO Stage 2 config
│       ├── zero3.yaml            # DeepSpeed ZeRO Stage 3 config
│       └── z3_partial_offload.json  # ZeRO Stage 3 with CPU offloading
├── src/post_training/
│   ├── config.py                 # OmegaConf dataclass schema + validation
│   ├── methods/                  # Trainer builders (SFT/DPO)
│   ├── data/                     # Dataset loading, transforms, mixing
│   ├── chat_templates/           # Chat template registry + Jinja templates
│   ├── callbacks/                # Custom callbacks (e.g., inference checkpoints)
│   ├── slurm/                    # SLURM script rendering + submission
│   └── utils/                    # Logging + run directory utilities
├── scripts/
│   ├── train.py                  # Training entrypoint (supports CLI overrides)
│   ├── submit.py                 # SLURM submission entrypoint
│   ├── data.py                   # Data pipeline debugger + token-stats
│   └── wb.py                  # Weights & Biases utilities
└── pyproject.toml
```

## 🛠 Design Philosophy

### 1. One YAML to config them all

This is the golden rule: *all run configuration lives in a **single YAML file**.*

This YAML file specifies:
- The hyper-parameters of the target script
- The SLURM configuration, which might be cluster-specific
- The Singularity container to use, if applicable

You do not need to edit Python scripts to change these settings. Either:

- Override any YAML value via the CLI using **dot-notation**
- Or create a new YAML config specific to your run

####  Example: overriding the config via CLI

```bash
scripts/train.py \
    --config configs/trl/sft.yaml \
    model.name_or_path="meta-llama/Llama-3.1-8B" \
    training.learning_rate=5e-6 \
    sft.packing=false
```

#### Job submission

A job submission on the HPC should be a single line as follows:
```bash
python scripts/submit.py --config /path/to/config.yaml
```

### 2. Use Containers Where Possible
Given the heterogeneity of cluster environments, training jobs should, where possible, run inside a [Singularity](https://docs.sylabs.io/guides/latest/user-guide/) (or Apptainer) container that bundles all required dependencies—such as PyTorch, CUDA, Flash Attention, and any cluster-specific backend libraries—into a single, portable environment, simplifying both setup and reproducibility across systems.

Container images are specified in the config under `container.image`. Set `container: null` for TRL bare-metal runs. When a container image is configured, the SLURM launcher passes it to `singularity exec` and bind-mounts the repository into the container at runtime, so no rebuild is needed when the code changes.

```yaml
container:
  image: /path/to/image.sif
  bind_mounts:
    - /data:/data
  env_file: env/cluster.env  # required when image is set; sourced before launch
```

Both the LlamaFactory and containerized TRL backends use this mechanism. Building containers for different HPCs is a work in progress, so if your cluster specific container is not available yet, please use the `uv` environment instead (or raise a pull request with a recipe for your cluster-specific container!). For TRL, use the `uv` environment by setting `container: null` or `container.image: null`; LlamaFactory requires a container image.

## 🧩 Feature Guide

### 1. Training Methods

Select your training strategy using `method`.

- **SFT (Supervised Fine-Tuning)**
  - **Key**: `method: "sft"`
  - **Packing**: set `sft.packing: true` to pack multiple short examples into a single sequence (recommended for efficiency)
  - **Sequence length**: controlled by `sft.max_seq_length`

- **DPO (Direct Preference Optimization)**
  - **Key**: `method: "dpo"`
  - **Loss type**: set `dpo.loss_type` (e.g., `sigmoid`, `hinge`, `ipo`)
  - **Reference model**: set `dpo.ref_model_name_or_path`
    - If `null`, TRL creates an implicit copy of the active model
    - If using **ZeRO Stage 3**, consider specifying the reference model explicitly (implicit copy creation can be unstable with Stage 3)
  - **Precomputed reference log-probs**: set `dpo.precompute_ref_log_probs: true` to score the dataset with the reference model once, before training, and free the reference model afterwards. `dpo.precompute_ref_batch_size` sets the batch size of that pass (`null` = `per_device_train_batch_size`)

### 2. Data Pipeline

The data pipeline is modularized into four distinct stages.

#### A. Dataset registry & mixing

Define multiple datasets in `data.datasets`. The loader samples each dataset independently according to its `weight`, concatenates the sampled datasets, and shuffles the final mix with `data.seed`. A weight of `1.0` means the full dataset after transforms and filters, values below `1.0` undersample, values above `1.0` oversample, and `0.0` omits that dataset.

```yaml
data:
  seed: 42
  datasets:
    - name: "my_dataset"
      path: "org/dataset"
      split: "train"
      weight: 1.0  # 1 = full dataset, <1 undersamples, >1 oversamples
```

#### B. Data transformations

Raw datasets often come in varying formats. Transforms normalize them into a standard SFT `messages` list format before templating. When `transform` is set, SFT loading keeps the `messages` column and enforces its feature schema during mapping to avoid wrongly inferring the schema; concretely, some transformed samples might map to an empty `messages` list, and if the first sample falls into that case, automatic schema inference can fail on later samples that map to a list of message dictionaries.

When `transform: null`, the dataset is assumed to already be in SFT conversational format. In that path, the loader keeps the requested top-level columns but does not enforce the narrow SFT feature schema, so native message fields such as `functions`, `function_calls`, `tool_calls`, `name`, or other template-relevant metadata are preserved. The dataset still needs to satisfy the minimum conversational contract expected by the selected chat template, typically a non-empty `messages` list with `role`/`content`-style message entries.

- **Config**: `transform: "transform_name"` (in the dataset entry)
- **Registry**: `src/post_training/data/transforms.py`
- **Customization**: decorate a function with `@register_transform("name")` to add your own logic

Example (normalize raw fields into `messages`):

```python
from post_training.data.transforms import register_transform

@register_transform("my_transform")
def my_transform(example: dict) -> dict:
    return {
        "messages": [
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    }
```

#### C. Chat templates

Templates convert the list of messages into a single string for the model.

- **Config**: `data.chat_template: "name"`
- **Source**: Jinja files located in `src/post_training/chat_templates/templates/`

##### SFT requires `{% generation %}` markers

SFT in this framework uses TRL's `assistant_only_loss=True`, which masks the
cross-entropy loss on every non-assistant token (system + user). This depends on
the chat template wrapping the assistant content emission in
`{% generation %}…{% endgeneration %}` markers — transformers'
`apply_chat_template(..., return_assistant_tokens_mask=True)` uses them to build
the per-token loss mask.

If your template lacks those markers, `build_sft_trainer()` will refuse to start
with a `ValueError` that names the template and points to the fix. This is
deliberate: silently training without the mask measurably degrades downstream
performance (the framework previously had this bug; SFT computed CE loss on
every token in the packed sequence).

Templates that are safe for SFT today:

| Name | Source | Notes |
|------|--------|-------|
| `olmo3-instruct-sft` | `allenai/OLMo-3-7B-Instruct-SFT` (HF Hub) | Use to reproduce the Instruct-SFT recipe. |
| `olmo3-think-sft`    | `allenai/Olmo-3-7B-Think-SFT` (HF Hub)    | Use to reproduce the Think-SFT recipe. |
| `qwen3`              | `Qwen/Qwen3-8B` (HF Hub)                  | Assistant turns whose `<think>` block the template strips stay out of the loss. |

Templates that are *not* safe for SFT (kept for inference / DPO compatibility):

| Name | Notes |
|------|-------|
| `olmo3` | Legacy alias for the markerless Think-SFT template; preserved for inference parity only. |
| `chatml`, `tulu3`, `apertus` | Markerless; need `{% generation %}` markers added before they can be used for SFT. |

To use a custom template for SFT, wrap exactly the tokens that should contribute
to loss — typically `content` + `function_calls`/`tool_calls` + the closing
`<|im_end|>` or `eos_token`. Do **not** wrap the leading role-tag prefix
(`<|im_start|>assistant\n`); it's a deterministic control sequence the model
shouldn't have to predict.

#### D. Data inspection

Use the data script to debug the pipeline stages (Raw → Transformed → Formatted → Tokenized) and to compute token statistics.

```bash
python scripts/data.py inspect --config configs/trl/sft.yaml --show-formatted --num-samples 3
python scripts/data.py token-stats --config configs/trl/sft.yaml
```

### 3. Training Length

You must specify exactly one determining factor for training duration in the `training` section:

- **Step-based**: `training.max_steps` (fixed number of optimizer steps)
- **Sample-based**: `training.num_training_samples` (steps = `ceil(samples / global_batch_size)`)
- **Token-based**: `training.num_training_tokens` (steps based on total token count)
  - Only valid when `method: "sft"` and `sft.packing: true`

#### Learning-rate schedule

`training.lr_scheduler_type` selects a `transformers` scheduler. `training.lr_scheduler_kwargs` holds its arguments; only fields you set are forwarded. Config validation rejects a field that the selected scheduler does not accept, so a mismatch fails at submission instead of on the compute nodes. `training.warmup_steps` applies to every type except `constant`.

| `lr_scheduler_type` | `lr_scheduler_kwargs` |
|---|---|
| `linear` (default), `constant_with_warmup`, `inverse_sqrt` | none |
| `constant` | none; requires `warmup_steps: 0` |
| `cosine` | `num_cycles` (default 0.5 = half cosine) |
| `cosine_with_restarts` | `num_cycles` (integer, default 1) |
| `polynomial` | `lr_end` (default 1e-7), `power` (default 1.0) |
| `cosine_with_min_lr` | exactly one of `min_lr`, `min_lr_rate`; `num_cycles` |
| `cosine_warmup_with_min_lr` | exactly one of `min_lr`, `min_lr_rate`; `warmup_lr_rate`, `num_cycles` |
| `warmup_stable_decay` | `num_decay_steps` (required), `decay_type`, `warmup_type`, `min_lr_ratio`, `num_cycles` |

**Warmup-stable-decay (WSD).** The LR warms up, stays at `learning_rate`, then decays to `min_lr_ratio * learning_rate` over the last `num_decay_steps` steps. Like `warmup_steps`, a value in (0, 1) is a ratio of the training steps and a value >= 1 is an absolute step count. A ratio needs a step budget that is known before training (`max_steps`, `num_training_samples`, or `num_training_tokens`); with `num_train_epochs`, give an absolute count. Warmup + decay must fit in the run: this is checked at submission, or at the start of training with `num_train_epochs`. `warmup_type` and `decay_type` are `linear`, `cosine` (default for decay), or `1-sqrt`. Note: with `min_lr_ratio > 0`, `transformers` starts the warmup at `min_lr_ratio * learning_rate`, not at 0.

```yaml
training:
  max_steps: 1000
  warmup_steps: 0.05
  lr_scheduler_type: "warmup_stable_decay"
  lr_scheduler_kwargs:
    num_decay_steps: 0.2        # decay over the last 200 steps
    decay_type: "1-sqrt"
```

`reduce_lr_on_plateau` and `greedy` are not supported: they step on evaluation metrics, and this framework runs no evaluation loop.

### 4. Infrastructure & Compute

- **DeepSpeed**: configured inline under the top-level `deepspeed:` key (see the reference config below); set `deepspeed: null` to disable DeepSpeed entirely.
  To switch from ZeRO stage 2 to stage 3, bump `zero_optimization.stage` to `3` and add the `stage3_*` tuning keys — see `configs/deepspeed/zero3.yaml` for a full example.
- **Accelerate flags**: the `accelerate` section in the YAML mirrors the CLI flags required for multi-node setups (`mixed_precision`, `dynamo_backend`, `rdzv_backend`, etc.).
  These are used by the SLURM launcher to generate the correct job script.
- **Self-healing**: the SLURM launcher (`src/post_training/slurm/`) supports auto-requeueing.
  - `slurm.signal_time_seconds` ensures the job saves a checkpoint and requeues itself before the wall time expires
- **Account**: set `slurm.account` when your cluster requires an explicit `#SBATCH --account` directive; leave it `null` to omit the directive.

### 5. Checkpointing

#### Resume checkpoints (full training state)

- **What**: full training state (optimizer + model)
- **Location**: `checkpoints/checkpoint-*`
- **Logic**: training automatically resumes from the latest complete checkpoint found here. A checkpoint that a stopped job did not finish (no `trainer_state.json`, or a truncated file) is ignored

#### Inference checkpoints (lightweight)

- **What**: model + tokenizer only
- **Location**: `inference_checkpoints/step-*`
- **Config**: `checkpointing.inference_checkpoint_steps` (set to `null` to disable)

### 6. Environment Modes

- **Offline**: `offline: true`
  Disables Hugging Face Hub / Weights & Biases network calls (essential for air-gapped nodes).
- **Prefetch assets**: `prefetch_assets: true` (default)
  When submitting via `scripts/submit.py`, pre-fetches models and datasets on the login node before the job is submitted to warm the shared Hugging Face caches (useful for faster startup and for `offline: true` air-gapped runs). Runs whenever `offline` or `prefetch_assets` is true — set `prefetch_assets: false` to skip this step (e.g., assets are already warm in the shared cache). A tokenizer from a different repo or revision (`model.tokenizer_name_or_path` / `model.tokenizer_revision`) is fetched too, without its model weights.
- **Debug**: `debug.enabled: true`
  Forces `report_to: none`, uses a separate output directory, and allows overwriting existing runs.
- **Tokenize only**: `--tokenize-only` (CLI flag on `train.py` / `submit.py`)
  Exits immediately after the trainer is initialized — dataset loading, tokenization, and packing all run, but the training loop is never entered. Useful for pretokenizing the dataset before committing to a full run. When passed to `submit.py`, the job is automatically constrained to 1 node and 1 GPU. See [Run SFT using a pre-built container](#-run-sft-using-a-pre-built-container) for the full workflow.

  ```bash
  python scripts/submit.py --config configs/trl/sft.yaml --tokenize-only
  ```

### 7. Logging & Experiment Tracking

The framework supports multiple logging backends and handles offline environments (e.g., air-gapped clusters).

#### SLURM Logs
For multi-node runs, SLURM output and error logs are stored within each run's specific directory:
- `<run_directory>/slurm/slurm-<job_id>.out`: Standard output (including console logs and progress bars)
- `<run_directory>/slurm/slurm-<job_id>.err`: Standard error (including stack traces and warnings)

#### Weights & Biases (WandB)
- **Online**: Logs are streamed directly to the WandB cloud. The project name is controlled by `logging.wandb_project`.
- **Offline**: When `offline: true` is set, WandB logs are saved locally to the `wandb/` directory in the project root.

#### Syncing Offline Runs
To upload offline runs to the cloud (e.g., from a login node with internet access), use the utility script:

```bash
# Interactive mode - view and select runs to sync
python scripts/wb.py sync --interactive

# Sync a specific run by its training run name
python scripts/wb.py sync --run-name <run_name>
```

## 📦 Run Outputs & Directory Layout

Each run generates a unique directory based on `paths.output_base` (or `paths.debug_base`) and a run name auto-generated from the model, method, and dataset mix.

```text
<output_base>/<run_name>/
├── config.yaml               # Frozen configuration for reproducibility
├── checkpoints/              # Full TRL training state (resumable)
│   └── checkpoint-500/
├── inference_checkpoints/    # Lightweight model + tokenizer only
│   └── step-500/
├── logs/                     # TensorBoard / Weights & Biases logs
└── slurm/                    # SLURM artifacts
    ├── job.sh                # The generated submission script
    ├── slurm-<id>.out        # Standard output
    ├── slurm-<id>.err        # Standard error
    └── failure_count         # Tracks retries for self-healing
```

## LlamaFactory Backend

An alternative backend using [LlamaFactory](https://github.com/hiyouga/LlamaFactory) for training, running inside a Singularity container.

### Setup

1. Build the Singularity container:
   ```bash
   singularity build --fakeroot llamafactory.sif containers/llamafactory_jupiter.def
   ```
2. Set the container path in `env/jupiter.env`:
   ```bash
   export CONTAINER=/path/to/llamafactory.sif
   ```

### Long-Context SFT (example)

```bash
python scripts/submit.py --config configs/llamafactory/long-context.yaml
```

- Config: `configs/llamafactory/long-context.yaml`
- DeepSpeed: `configs/deepspeed/z3_partial_offload.json`
- Dataset registry: `data/llamafactory/dataset_info.json`

## 📘 Configuration Reference: `configs/trl/sft.yaml`

Full reference configuration for the default SFT setup:

```yaml
# ============================================================================
# SFT (Supervised Fine-Tuning) Configuration
# ============================================================================
# Override any value via CLI dot-notation:
#   accelerate launch \
#      --num_machines 1 \
#      --num_processes 4 \
#      --dynamo_backend=inductor \
#      --use_deepspeed \
#      --same_network \
#      --rdzv_backend static \
#      --mixed_precision bf16 \
#      scripts/train.py \
#      --config configs/trl/sft.yaml \
#      training.max_steps=100 \
#      offline=true
# ============================================================================

method: sft
backend: trl
run_name: null                               # auto-generated from model + datasets if null
offline: false                               # set true to disable all HuggingFace / wandb network calls
prefetch_assets: true                        # pre-fetch models/datasets on the login node before submitting (submit.py)

# -- Container ---------------------------------------------------------------
container: null                              # null = bare-metal; set image/binds/env_file for Singularity

# -- Model -------------------------------------------------------------------
model:
  name_or_path: "allenai/Olmo-3-1025-7B"
  attn_implementation: "flash_attention_3"
  dtype: "bfloat16"
  revision: null                             # pin the model repo to a branch, tag, or commit
  tokenizer_name_or_path: null               # null = take the tokenizer from the model repo
  tokenizer_revision: null                   # pins the tokenizer (overrides revision above)

# -- Training hyper-parameters -----------------------------------------------
training:
  max_steps: null                            # Set explicitly, OR use num_training_samples below
  num_training_samples: null                 # If set: max_steps = ceil(num_samples / effective_batch_size)
  # num_training_tokens: null                # Only valid when sft.packing=true (max_steps = ceil(tokens / (effective_batch_size * sft.max_seq_length)))

  learning_rate: 2.0e-5
  effective_batch_size: 32                   # per_device * grad_accum * world_size
  per_device_train_batch_size: 8
  warmup_steps: 0.03
  # linear | cosine | cosine_with_restarts | polynomial | constant | constant_with_warmup |
  # inverse_sqrt | cosine_with_min_lr | cosine_warmup_with_min_lr | warmup_stable_decay
  lr_scheduler_type: "cosine_with_min_lr"
  lr_scheduler_kwargs:                         # only set fields are forwarded; null = no kwargs
    min_lr_rate: 0.1
  # Warmup-stable-decay (WSD) example: constant LR after warmup, decay over the last 20%.
  # lr_scheduler_type: "warmup_stable_decay"
  # lr_scheduler_kwargs:
  #   num_decay_steps: 0.2                     # (0, 1) = ratio of training steps; >= 1 = steps
  #   decay_type: "1-sqrt"                     # linear | cosine | 1-sqrt
  #   min_lr_ratio: 0.0
  gradient_checkpointing: true
  gradient_checkpointing_kwargs: null          # null = use TRL/Transformers defaults
  bf16: true
  seed: 42
  use_liger_kernel: true

# -- SFT method parameters ---------------------------------------------------
sft:
  max_seq_length: 4096
  packing: true

# -- Checkpointing -----------------------------------------------------------
checkpointing:
  save_steps: 200
  save_total_limit: 2                        # Full checkpoints to keep
  inference_checkpoint_steps: 157            # Minimal inference model interval (set to null to disable)
  inference_checkpoint_path: "inference_checkpoints"   # Relative to run dir

# -- Data mix ----------------------------------------------------------------
data:
  chat_template: "olmo3-instruct-sft"        # Name from chat template registry
  num_proc: null                             # null = auto-detect, capped at 32
  seed: 42                                   # RNG seed for dataset resampling and final shuffle
  datasets:
    - name: "nemotron_pt_v2"
      path: "nvidia/Nemotron-Post-Training-Dataset-v2"
      split: "stem"
      weight: 1.0                            # 1 = full dataset, <1 undersamples, >1 oversamples
      transform: null                        # null = already conversational

# -- DeepSpeed ---------------------------------------------------------------
# Set to null to disable DeepSpeed entirely.
# To switch from ZeRO stage 2 to stage 3, bump zero_optimization.stage to 3 and
# add the stage3_* tuning keys — see configs/deepspeed/zero3.yaml for a full example.
deepspeed:
  bf16:
    enabled: true
  zero_optimization:
    stage: 2
    overlap_comm: true
    contiguous_gradients: true
    reduce_scatter: true
  gradient_clipping: 1.0
  train_micro_batch_size_per_gpu: "auto"
  gradient_accumulation_steps: "auto"
  train_batch_size: "auto"
  optimizer:
    type: AdamW
    params:
      lr: "auto"
      betas: "auto"
      eps: "auto"
      weight_decay: "auto"

# -- Accelerate launch flags (explicit multi-node control) -------------------
accelerate:
  mixed_precision: "bf16"
  use_deepspeed: true
  deepspeed_multinode_launcher: "standard"   # "standard" | "pdsh" | etc.
  same_network: true                         # All nodes on same network
  rdzv_backend: "static"                     # "static" | "c10d" | "etcd"
  dynamo_backend: "inductor"                 # "inductor" | "no" | etc.

# -- Logging & tracking ------------------------------------------------------
logging:
  report_to:
    - "wandb"
    - "tensorboard"
  wandb_project: "sft-training"
  logging_steps: 1
  include_num_input_tokens_seen: "non_padding"

# -- SLURM -------------------------------------------------------------------
slurm:
  account: null                              # set when your cluster requires #SBATCH --account
  partition: "booster"
  num_nodes: 1
  gpus_per_node: 4
  cpus_per_task: 32
  wall_time: "02:00:00"
  job_name: "sft-training"
  signal_time_seconds: 300                   # SIGUSR1 sent this many seconds before timeout to trigger self-healing
  max_failures: 3                            # Self-healing retry limit

# -- Debug mode --------------------------------------------------------------
debug:
  enabled: false
  override_existing: false

# -- Output paths -------------------------------------------------------------
paths:
  output_base: "outputs"
  debug_base: "outputs/debug"
```
