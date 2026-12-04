"""Training backend dispatch."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from post_training.utils.lr_scheduler import validate_lr_scheduler

if TYPE_CHECKING:
    from post_training.config import PostTrainingConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


class Backend(ABC):
    @abstractmethod
    def validate(self, config: PostTrainingConfig) -> None:
        """Backend-specific config validation."""

    @abstractmethod
    def generate_run_name(self, config: PostTrainingConfig, timestamp: str) -> str:
        """Return an auto-generated run name."""

    @abstractmethod
    def run_dir_subdirs(self) -> list[str]:
        """Extra subdirectories to create inside the run directory."""

    @abstractmethod
    def render_slurm_script(
        self,
        config: PostTrainingConfig,
        run_dir: Path,
        frozen_config_path: str,
        *,
        tokenize_only: bool = False,
    ) -> Path:
        """Render the SLURM batch script and return its path."""

    @abstractmethod
    def post_freeze(self, config: PostTrainingConfig, run_dir: Path) -> None:
        """Copy any extra artifacts into the run directory after config freeze."""


# ---------------------------------------------------------------------------
# TRL
# ---------------------------------------------------------------------------

_SUPPORTED_METHODS = ("sft", "dpo")


def _shorten_model_name(name_or_path: str) -> str:
    short = name_or_path.rsplit("/", 1)[-1]
    return re.sub(r"[^a-z0-9\-]", "", short.lower())


def _shorten_dataset_name(name: str) -> str:
    return re.sub(r"[^a-z0-9_\-]", "_", name.lower())


def _dataset_mix_hash(datasets: list) -> str:
    canonical = sorted(
        [{"name": d.name, "path": d.path, "weight": d.weight} for d in datasets],
        key=lambda x: x["name"],
    )
    return hashlib.sha256(json.dumps(canonical).encode()).hexdigest()[:8]


_FSDP_CHOICES = {
    "sharding_strategy": (
        "FULL_SHARD",
        "SHARD_GRAD_OP",
        "NO_SHARD",
        "HYBRID_SHARD",
        "HYBRID_SHARD_ZERO2",
    ),
    "auto_wrap_policy": ("TRANSFORMER_BASED_WRAP", "SIZE_BASED_WRAP", "NO_WRAP"),
    "backward_prefetch": ("BACKWARD_PRE", "BACKWARD_POST", "NO_PREFETCH"),
    "state_dict_type": ("FULL_STATE_DICT", "SHARDED_STATE_DICT"),
}


def _validate_fsdp(config: PostTrainingConfig) -> None:
    """Reject FSDP configs that the launch would ignore, misread, or hang on."""
    fsdp = config.fsdp
    if config.deepspeed:
        raise ValueError("Set either `deepspeed:` or `fsdp:`, not both.")
    # Only the containerized TRL template renders the --fsdp_* launch flags; the
    # bare-metal one would silently fall back to plain DDP.
    if config.container is None or not config.container.image:
        raise ValueError("fsdp requires container.image (only the container launch supports it).")

    for name, choices in _FSDP_CHOICES.items():
        value = getattr(fsdp, name)
        if value not in choices:
            raise ValueError(f"fsdp.{name} must be one of {', '.join(choices)}; got '{value}'.")

    if fsdp.version not in (1, 2):
        raise ValueError(f"fsdp.version must be 1 or 2; got {fsdp.version}.")
    # FSDP2 only has reshard_after_forward; NO_SHARD and HYBRID_* need a device
    # mesh that this launch does not set up.
    if fsdp.version == 2 and fsdp.sharding_strategy not in ("FULL_SHARD", "SHARD_GRAD_OP"):
        raise ValueError(
            "fsdp.version 2 supports sharding_strategy FULL_SHARD or SHARD_GRAD_OP; "
            f"got '{fsdp.sharding_strategy}'."
        )

    # Accelerate builds the FSDP1 sharded optimizer load target from the fresh,
    # still-empty optimizer, so DCP reads no Adam state and a resume silently
    # restarts Adam's history while keeping the global step.
    if fsdp.version == 1 and fsdp.state_dict_type == "SHARDED_STATE_DICT":
        raise ValueError(
            "fsdp.version 1 with state_dict_type SHARDED_STATE_DICT loses the optimizer state "
            "on resume. Use fsdp.version: 2, or fsdp.state_dict_type: FULL_STATE_DICT."
        )

    # Rank-0-only loading leaves the other ranks without weights until FSDP
    # broadcasts them while wrapping.
    if fsdp.cpu_ram_efficient_loading and not fsdp.sync_module_states:
        raise ValueError("fsdp.cpu_ram_efficient_loading requires fsdp.sync_module_states: true.")
    # TRL shards the DPO reference model with fully_shard() itself, outside
    # accelerator.prepare(), so nothing broadcasts rank 0's weights to it and the
    # other ranks keep uninitialized reference weights.
    if config.method == "dpo" and fsdp.version == 2 and fsdp.cpu_ram_efficient_loading:
        raise ValueError(
            "fsdp.version 2 with method 'dpo' requires fsdp.cpu_ram_efficient_loading: false. "
            "TRL does not broadcast the reference model's weights from rank 0, so the "
            "other ranks would train against an uninitialized reference model."
        )

    t = config.training
    if fsdp.activation_checkpointing and t.gradient_checkpointing:
        raise ValueError(
            "fsdp.activation_checkpointing and training.gradient_checkpointing are mutually "
            "exclusive; keep one."
        )
    # Early stopping lets each rank end the recompute at a data-dependent point, so
    # ranks with different sequence lengths issue FSDP all-gathers in different orders.
    if t.gradient_checkpointing and (
        t.gradient_checkpointing_kwargs is None or t.gradient_checkpointing_kwargs.early_stop
    ):
        raise ValueError(
            "With fsdp and training.gradient_checkpointing, set "
            "training.gradient_checkpointing_kwargs.early_stop: false. Early stopping "
            "makes FSDP collectives rank-dependent when sequence lengths differ."
        )
    if config.method == "dpo" and t.use_liger_kernel:
        raise ValueError(
            "Liger Kernel does not work with fsdp and method 'dpo'; set "
            "training.use_liger_kernel: false."
        )


class TRLBackend(Backend):
    def validate(self, config: PostTrainingConfig) -> None:
        if config.method not in _SUPPORTED_METHODS:
            raise ValueError(
                f"Unknown method '{config.method}'. "
                f"Supported methods: {', '.join(_SUPPORTED_METHODS)}"
            )

        conditioning = config.thinking_conditioning
        if not 0 <= conditioning.default_mode_omission_probability <= 1:
            raise ValueError(
                "thinking_conditioning.default_mode_omission_probability must be between 0 and 1."
            )
        if conditioning.enable:
            if config.method != "sft":
                raise ValueError("thinking_conditioning requires method=sft.")
            if config.data.chat_template != "qwen3":
                raise ValueError("thinking_conditioning requires data.chat_template=qwen3.")

        if isinstance(config.deepspeed, dict) and "config_path" in config.deepspeed:
            raise ValueError(
                "deepspeed.config_path is no longer supported. Inline the DeepSpeed "
                "JSON/YAML directly under the `deepspeed:` key (see configs/trl/sft.yaml "
                "for an example), or set `deepspeed: null` to disable DeepSpeed."
            )

        # Container validation (only when container.image is set)
        if config.container is not None and config.container.image:
            if not config.container.bind_mounts:
                raise ValueError(
                    "container.bind_mounts must be non-empty when container.image is set."
                )
            if not config.container.env_file:
                raise ValueError("container.env_file must be set when container.image is set.")

        if config.fsdp is not None:
            _validate_fsdp(config)

        total_weight = 0.0
        for entry in config.data.datasets:
            if entry.weight < 0:
                raise ValueError(
                    f"data.datasets[].weight must be non-negative, got {entry.weight} "
                    f"for dataset '{entry.name}'."
                )
            total_weight += entry.weight
        if config.data.datasets and total_weight <= 0:
            raise ValueError("Sum of data.datasets[].weight must be > 0.")

        t = config.training

        gc_kwargs = t.gradient_checkpointing_kwargs
        if gc_kwargs is not None and gc_kwargs.selective_save_modules and not gc_kwargs.selective:
            raise ValueError(
                "training.gradient_checkpointing_kwargs.selective_save_modules requires "
                "selective: true."
            )
        if gc_kwargs is not None and gc_kwargs.selective:
            # Only TRL's SFTTrainer reads the key; the other trainers would send it to
            # torch.utils.checkpoint, which rejects it.
            if config.method != "sft":
                raise ValueError(
                    "training.gradient_checkpointing_kwargs.selective requires method=sft."
                )
            if not t.gradient_checkpointing:
                raise ValueError(
                    "training.gradient_checkpointing_kwargs.selective requires "
                    "training.gradient_checkpointing: true."
                )
            if gc_kwargs.use_reentrant:
                raise ValueError(
                    "training.gradient_checkpointing_kwargs.selective requires "
                    "use_reentrant: false."
                )
            if gc_kwargs.debug:
                raise ValueError(
                    "training.gradient_checkpointing_kwargs.selective requires debug: false."
                )

        if t.effective_batch_size <= 0:
            raise ValueError("training.effective_batch_size must be positive.")
        if t.per_device_train_batch_size <= 0:
            raise ValueError("training.per_device_train_batch_size must be positive.")

        # Training length: exactly one of max_steps / num_train_epochs /
        # num_training_samples / num_training_tokens must be specified.
        length_fields = {
            "training.max_steps": t.max_steps,
            "training.num_train_epochs": t.num_train_epochs,
            "training.num_training_samples": t.num_training_samples,
            "training.num_training_tokens": t.num_training_tokens,
        }
        specified = [name for name, value in length_fields.items() if value is not None]
        if len(specified) == 0:
            raise ValueError(
                "Exactly one of training.max_steps, training.num_train_epochs, "
                "training.num_training_samples, or training.num_training_tokens "
                "must be specified."
            )
        if len(specified) > 1:
            raise ValueError(
                "Training length is over-specified. Choose exactly one of "
                "training.max_steps, training.num_train_epochs, "
                "training.num_training_samples, or training.num_training_tokens. "
                f"You set: {', '.join(specified)}."
            )

        if t.max_steps is not None and t.max_steps <= 0:
            raise ValueError("training.max_steps must be a positive integer.")

        if t.num_train_epochs is not None and t.num_train_epochs <= 0:
            raise ValueError("training.num_train_epochs must be a positive number.")

        if t.num_training_tokens is not None:
            if config.method != "sft" or not config.sft.packing:
                raise ValueError(
                    "training.num_training_tokens is only valid for method='sft' "
                    "when sft.packing=true."
                )
            if t.num_training_tokens <= 0:
                raise ValueError("training.num_training_tokens must be a positive integer.")
            if config.sft.max_seq_length <= 0:
                raise ValueError("sft.max_seq_length must be positive.")

        if t.num_training_samples is not None:
            if t.num_training_samples <= 0:
                raise ValueError("training.num_training_samples must be a positive integer.")

        # Needs the validated training length above.
        validate_lr_scheduler(config)

    def generate_run_name(self, config: PostTrainingConfig, timestamp: str) -> str:
        model_short = _shorten_model_name(config.model.name_or_path)
        datasets = config.data.datasets
        if len(datasets) == 1:
            ds_part = _shorten_dataset_name(datasets[0].name)
        else:
            ds_part = f"mix_{_dataset_mix_hash(datasets)}"
        return f"{config.method}-{model_short}-{ds_part}-{timestamp}"

    def run_dir_subdirs(self) -> list[str]:
        return ["checkpoints", "inference_checkpoints"]

    def render_slurm_script(self, config, run_dir, frozen_config_path, *, tokenize_only=False):
        if config.container is not None and config.container.image:
            from post_training.slurm.launcher import render_trl_container_slurm_script

            return render_trl_container_slurm_script(
                config, run_dir, frozen_config_path, tokenize_only=tokenize_only
            )

        from post_training.slurm.launcher import render_trl_slurm_script

        return render_trl_slurm_script(
            config, run_dir, frozen_config_path, tokenize_only=tokenize_only
        )

    def post_freeze(self, config, run_dir):
        """Freeze src/post_training and scripts/ into run_dir for containerized runs.

        Done here (at submission time) rather than inside the SLURM job script,
        so a job that sits queued isn't affected by later repo changes. Each
        directory is copied into a temp path and atomically swapped into place,
        so an interrupted previous attempt can never leave a partial freeze that
        gets mistaken for a completed one.
        """
        if config.container is None or not config.container.image:
            return

        repo_dir = Path.cwd()
        self._freeze_dir(repo_dir / "src" / "post_training", run_dir / "src" / "post_training")
        self._freeze_dir(repo_dir / "scripts", run_dir / "scripts")

    @staticmethod
    def _freeze_dir(src: Path, dst: Path) -> None:
        if dst.exists():
            logger.warning("%s already exists — leaving frozen source in place.", dst)
            return

        tmp = dst.with_name(dst.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, tmp)
        os.replace(tmp, dst)


# ---------------------------------------------------------------------------
# LlamaFactory
# ---------------------------------------------------------------------------


class LlamaFactoryBackend(Backend):
    def validate(self, config: PostTrainingConfig) -> None:
        if config.thinking_conditioning.enable:
            raise ValueError("thinking_conditioning is only supported with backend='trl'.")
        if not config.llamafactory:
            raise ValueError("llamafactory must be set when backend='llamafactory'.")
        if config.container is None or not config.container.image:
            raise ValueError("container.image must be set when backend='llamafactory'.")
        if config.fsdp is not None:
            raise ValueError("fsdp is only supported with backend='trl'.")

    def generate_run_name(self, config: PostTrainingConfig, timestamp: str) -> str:
        return f"llamafactory-{config.method}-{timestamp}"

    def run_dir_subdirs(self) -> list[str]:
        return []

    def render_slurm_script(self, config, run_dir, frozen_config_path, *, tokenize_only=False):
        # LlamaFactory has no --tokenize-only equivalent; submit.py rejects it before this point.
        del tokenize_only
        from post_training.slurm.launcher import render_llamafactory_slurm_script

        return render_llamafactory_slurm_script(config, run_dir)

    def post_freeze(self, config, run_dir):
        lf_config_path = run_dir / "llamafactory_config.yaml"
        with open(lf_config_path, "w") as f:
            yaml.dump(config.llamafactory, f, default_flow_style=False)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_BACKENDS: dict[str, Backend] = {
    "trl": TRLBackend(),
    "llamafactory": LlamaFactoryBackend(),
}


def get_backend(name: str) -> Backend:
    """Return the backend implementation for *name*."""
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend '{name}'. Supported: {', '.join(_BACKENDS)}")
    return _BACKENDS[name]
