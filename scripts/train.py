#!/usr/bin/env python3
"""Main training entry point (method-agnostic).

Usage
-----
Always launch via ``accelerate launch`` so that DeepSpeed and multi-GPU /
multi-node setup are handled correctly — including single-GPU debug runs.

# SFT training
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
    training.max_steps=10 \
    offline=true

# DPO training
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
    training.max_steps=10 \
    offline=true
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import re
import struct
import sys
import zipfile
from pathlib import Path

# Ensure the project root is on ``sys.path`` so that ``post_training`` is
# importable when running directly (``python scripts/train.py``).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from post_training.config import PostTrainingConfig
from post_training.utils.logging import setup_logging
from post_training.utils.paths import setup_run_directory

logger = logging.getLogger(__name__)

_TOKENIZE_PREVIEW_SAMPLES = 1
_TOKENIZE_PREVIEW_MAX_CHARS = 200
_TOKENIZE_PREVIEW_SEP = "─" * 72

# Token-ID columns to decode. SFT has ``input_ids``. TRL >= 1.0 DPO has
# ``prompt_ids`` / ``chosen_ids`` / ``rejected_ids`` (older TRL used ``*_input_ids``).
_TOKEN_ID_COLUMNS = {"prompt_ids", "chosen_ids", "rejected_ids", "completion_ids"}


def _is_token_id_column(key: str) -> bool:
    return key == "input_ids" or key.endswith("_input_ids") or key in _TOKEN_ID_COLUMNS


def _indent(text: str, n: int) -> str:
    prefix = " " * n
    return "\n".join(prefix + line for line in text.splitlines())


def _truncate_preview(text: str, max_chars: int = _TOKENIZE_PREVIEW_MAX_CHARS) -> str:
    """Cap decoded text to a couple of lines so the preview stays short."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f" ... [truncated, {len(text) - max_chars} more chars]"


def _print_tokenized_samples(trainer) -> None:
    """Print a short decoded preview of ``trainer.train_dataset`` from the main process."""
    from accelerate import PartialState

    if not PartialState().is_main_process:
        return

    dataset = trainer.train_dataset
    tokenizer = trainer.processing_class
    n = min(_TOKENIZE_PREVIEW_SAMPLES, len(dataset))

    logger.info("Printing tokenized preview to stdout (%d of %d samples).", n, len(dataset))

    print(f"\n{_TOKENIZE_PREVIEW_SEP}")
    print(f"  Tokenized dataset preview ({n} of {len(dataset)} samples)")
    print(f"  Columns: {dataset.column_names}")
    print(_TOKENIZE_PREVIEW_SEP)

    for i in range(n):
        row = dataset[i]
        print(f"\n  [Sample {i}]")
        for key, value in row.items():
            if isinstance(value, list) and _is_token_id_column(key):
                print(f"    {key}  (length {len(value)})")
                print(_indent(_truncate_preview(tokenizer.decode(value)), 6))
            elif key == "labels" and isinstance(value, list):
                masked = sum(1 for x in value if x == -100)
                unmasked_ids = [x for x in value if x != -100]
                print(f"    labels  ({len(value)} total, {masked} masked)")
                if unmasked_ids:
                    print(_indent(_truncate_preview(tokenizer.decode(unmasked_ids)), 6))
    print(f"\n{_TOKENIZE_PREVIEW_SEP}\n")


_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
# The optimizer state that DeepSpeed ZeRO writes for each rank, for example
# global_step250/bf16_zero_pp_rank_3_mp_rank_00_optim_states.pt.
_ZERO_OPTIMIZER_FILE_RE = re.compile(r"zero_pp_rank_(\d+)_mp_rank_\d+_optim_states\.pt$")


def _safetensors_is_whole(path: Path) -> bool:
    """Whether a safetensors file has all the bytes that its header declares."""
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            return False
        (header_size,) = struct.unpack("<Q", prefix)
        try:
            header = json.loads(f.read(header_size))
        except ValueError:
            return False
    data_size = max(
        (entry["data_offsets"][1] for name, entry in header.items() if name != "__metadata__"),
        default=0,
    )
    return path.stat().st_size == 8 + header_size + data_size


def _distributed_checkpoint_is_whole(directory: Path) -> bool:
    """Whether a ``torch.distributed.checkpoint`` directory has all the bytes that its metadata declares.

    FSDP with ``SHARDED_STATE_DICT`` saves the model and the optimizer in this format:
    each rank writes its shards to ``__<rank>_0.distcp``, then rank 0 writes
    ``.metadata`` with the file, the offset and the length of each entry.
    """
    from torch.distributed.checkpoint import FileSystemReader

    try:
        metadata = FileSystemReader(str(directory)).read_metadata()
    except (OSError, EOFError, pickle.UnpicklingError):
        return False
    necessary_size: dict[str, int] = {}
    for info in metadata.storage_data.values():
        end = info.offset + info.length
        necessary_size[info.relative_path] = max(necessary_size.get(info.relative_path, 0), end)
    for relative_path, size in necessary_size.items():
        file = directory / relative_path
        if not file.is_file() or file.stat().st_size < size:
            return False
    return True


def _is_complete_checkpoint(checkpoint: Path, world_size: int | None = None) -> bool:
    """Whether the Trainer finished the save of this checkpoint.

    A job that stops during a save leaves a directory that cannot be loaded. The
    Trainer writes ``trainer_state.json`` last. A truncated ``torch.save`` file is
    not a valid zip archive, and a truncated safetensors file is too short. A
    distributed checkpoint of FSDP must have each shard file of its metadata, in
    full length.

    With DeepSpeed ZeRO, each rank writes the file of its optimizer state itself.
    Rank 0 does not wait for the other ranks before it writes ``trainer_state.json``,
    so a file of a rank can be absent. The ranks of these files must be 0 to N-1,
    with N = *world_size* if it is given.
    """
    try:
        json.loads((checkpoint / "trainer_state.json").read_text())
    except (OSError, ValueError):
        return False
    zero_ranks = set()
    distributed_dirs = set()
    for file in checkpoint.rglob("*"):
        # .bin: the model and optimizer files of FSDP with FULL_STATE_DICT.
        if file.suffix in (".pt", ".pth", ".bin") and not zipfile.is_zipfile(file):
            return False
        if file.suffix == ".safetensors" and not _safetensors_is_whole(file):
            return False
        if file.suffix == ".distcp" or file.name == ".metadata":
            distributed_dirs.add(file.parent)
        match = _ZERO_OPTIMIZER_FILE_RE.search(file.name)
        if match:
            zero_ranks.add(int(match.group(1)))
    for directory in sorted(distributed_dirs):
        if not _distributed_checkpoint_is_whole(directory):
            logger.warning(
                "Checkpoint %s: the distributed checkpoint %s has no metadata, or a shard "
                "file of it is absent or too short.",
                checkpoint,
                directory.name,
            )
            return False
    if zero_ranks:
        expected = world_size if world_size is not None else max(zero_ranks) + 1
        if zero_ranks != set(range(expected)):
            logger.warning(
                "Checkpoint %s has the DeepSpeed optimizer files of %d rank(s), "
                "but %d rank(s) are necessary.",
                checkpoint,
                len(zero_ranks),
                expected,
            )
            return False
    return True


def _last_complete_checkpoint(checkpoints_dir: Path, world_size: int | None = None) -> str | None:
    """Return the newest complete checkpoint in *checkpoints_dir*, or ``None`` if it is empty.

    An incomplete checkpoint stays on disk. The Trainer writes to the same
    directory again when the run gets to that step. *world_size* is the number of
    ranks of this run, if it is known.
    """
    steps = {}
    for path in checkpoints_dir.iterdir():
        match = _CHECKPOINT_DIR_RE.match(path.name)
        if match and path.is_dir():
            steps[int(match.group(1))] = path
    for step in sorted(steps, reverse=True):
        if _is_complete_checkpoint(steps[step], world_size):
            return str(steps[step])
        logger.warning("Checkpoint %s is incomplete — it is ignored.", steps[step])
    if steps:
        # A start from step 0 would silently discard the progress of the run.
        raise RuntimeError(
            f"{checkpoints_dir} has checkpoints, but none of them is complete. "
            "Repair or remove them before the run starts again."
        )
    return None


def _parse_args() -> tuple[str, list[str]]:
    """Parse ``--config`` and collect remaining args as OmegaConf overrides."""
    parser = argparse.ArgumentParser(
        description="Post-training launcher (SFT, DPO, …)",
        # Allow unknown args → they become OmegaConf dot-list overrides.
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/trl/sft.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--tokenize-only",
        action="store_true",
        help="Exit after initializing the trainer (useful for verifying tokenization).",
    )
    known, unknown = parser.parse_known_args()
    return known.config, known.tokenize_only, unknown


def main() -> None:
    setup_logging()

    config_path, tokenize_only, cli_overrides = _parse_args()
    logger.info("Loading config from %s", config_path)
    config = PostTrainingConfig.load(config_path, cli_overrides)

    # ── Offline mode ────────────────────────────────────────────────
    if config.offline:
        logger.info("Offline mode ON — disabling all HuggingFace and wandb network calls.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["WANDB_MODE"] = "offline"
    else:
        # Explicitly clear offline flags so any value inherited from the
        # container environment (e.g. a stale host env var) doesn't take effect.
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["HF_DATASETS_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"

    # wandb waits only 30 s for its wandb-core service to start. On a busy compute
    # node, this is not always enough (ServicePollForTokenError). An existing value wins.
    os.environ.setdefault("WANDB__SERVICE_WAIT", "300")

    # Lazy import: must come after offline env vars are set so that
    # huggingface_hub caches HF_HUB_OFFLINE=1 on first import.
    from post_training.methods import build_trainer

    # ── Debug mode overrides ────────────────────────────────────────
    if config.debug.enabled:
        max_steps = config.resolve_max_steps()
        if max_steps is None:
            logger.info(
                "Debug mode ON — training for %.2f epochs.", config.training.num_train_epochs
            )
        else:
            logger.info("Debug mode ON — training for %d steps.", max_steps)
        config.logging.report_to = ["none"]

    # ── Set up run directory ────────────────────────────────────────
    run_dir = setup_run_directory(config)
    logger.info("Run directory: %s", run_dir)

    # Freeze a copy of the config into the run directory.
    frozen_path = run_dir / "config.yaml"
    config.save(frozen_path)

    # ── Build trainer & launch ──────────────────────────────────────
    trainer = build_trainer(config, run_dir)
    _print_tokenized_samples(trainer)

    if tokenize_only:
        logger.info("--tokenize-only set — exiting after trainer initialization.")
        return

    # Auto-resume from the latest complete checkpoint if one exists.
    checkpoints_dir = run_dir / "checkpoints"
    # The job scripts export WORLD_SIZE (nodes x GPUs for each node).
    world_size = int(os.environ["WORLD_SIZE"]) if os.environ.get("WORLD_SIZE") else None
    resume_from = (
        _last_complete_checkpoint(checkpoints_dir, world_size) if checkpoints_dir.exists() else None
    )
    if resume_from:
        logger.info("Resuming from checkpoint: %s", resume_from)

    train_result = trainer.train(resume_from_checkpoint=resume_from)
    logger.info("Training complete.")

    # ── Log metrics ─────────────────────────────────────────────────
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    main()
