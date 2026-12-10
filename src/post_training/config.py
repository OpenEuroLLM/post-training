"""Configuration schema and loader for post-training.

All configuration is defined via nested dataclasses with OmegaConf for
YAML loading, merging, and CLI overrides.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import MISSING, DictConfig, OmegaConf

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Model identity and loading options."""

    name_or_path: str = "allenai/Olmo-3-1025-7B"
    attn_implementation: str = "flash_attention_3"
    dtype: str = "bfloat16"
    revision: str | None = None

    # Tokenizer source. If ``tokenizer_name_or_path`` is None the tokenizer
    # comes from the model repo, and ``tokenizer_revision`` then pins it to a
    # revision other than ``revision``.
    tokenizer_name_or_path: str | None = None
    tokenizer_revision: str | None = None

    def resolve_tokenizer(self) -> tuple[str, str | None]:
        """Return the ``(name_or_path, revision)`` pair to load the tokenizer from.

        ``tokenizer_name_or_path`` points at a different repo, so ``revision``
        does not apply to it: such a tokenizer is pinned by
        ``tokenizer_revision`` alone.  Without ``tokenizer_name_or_path`` the
        tokenizer comes from the model repo, where ``tokenizer_revision``
        overrides ``revision``.
        """
        if self.tokenizer_name_or_path is not None:
            return self.tokenizer_name_or_path, self.tokenizer_revision
        if self.tokenizer_revision is not None:
            return self.name_or_path, self.tokenizer_revision
        return self.name_or_path, self.revision


@dataclass
class LRSchedulerKwargs:
    """Extra keyword arguments forwarded to the LR scheduler.

    Only the fields that are set (not ``None``) are forwarded.  Each
    ``lr_scheduler_type`` accepts only some fields; validation rejects the
    others (see ``post_training.utils.lr_scheduler.LR_SCHEDULER_KWARGS``).
    """

    # cosine, cosine_with_restarts (integer), cosine_with_min_lr,
    # cosine_warmup_with_min_lr, warmup_stable_decay (cosine decay only).
    num_cycles: float | None = None
    # cosine_with_min_lr, cosine_warmup_with_min_lr: set exactly one of the two.
    min_lr: float | None = None
    min_lr_rate: float | None = None
    # cosine_warmup_with_min_lr: start of the warmup, as a ratio of the peak LR.
    warmup_lr_rate: float | None = None
    # polynomial
    lr_end: float | None = None
    power: float | None = None
    # warmup_stable_decay.  num_decay_steps (required) uses the warmup_steps
    # rule: a value in (0, 1) is a ratio of the training steps, a value >= 1 is
    # an absolute number of steps.  The stable phase fills the remaining steps.
    num_decay_steps: float | None = None
    warmup_type: str | None = None  # linear | cosine | 1-sqrt
    decay_type: str | None = None  # linear | cosine | 1-sqrt
    min_lr_ratio: float | None = None


@dataclass
class GradientCheckpointingKwargs:
    """Extra keyword arguments forwarded to ``gradient_checkpointing_enable()``."""

    use_reentrant: bool = False
    determinism_check: str = "default"
    debug: bool = False
    early_stop: bool = True
    # Selective activation checkpointing (method 'sft', TRL >= 1.15.0): save the
    # output of the attention operation in the forward pass, so the backward pass
    # does not compute the attention again. Costs one tensor of the hidden size for
    # each layer. This is a TRL key, not a torch one: it is sent only when true.
    selective: bool = False
    # With `selective: true`: linear modules of each decoder layer whose output is
    # also saved, by the last part of the module name (for example ["down_proj"]).
    # Costs one tensor of the module's output size for each layer and module. Use
    # with FSDP, where `early_stop` must be false; with `early_stop: true` torch
    # already skips the second computation of `down_proj`. A key of this repo, not
    # of TRL or torch: it is never sent on.
    selective_save_modules: list[str] = field(default_factory=list)


@dataclass
class LigerKernelConfig:
    """Per-kernel toggles forwarded to Liger Kernel when ``use_liger_kernel=True``.

    Unset (``None``) fields are omitted so Liger's own defaults apply to them.
    """

    fused_linear_cross_entropy: bool | None = None
    cross_entropy: bool | None = None
    rope: bool | None = None
    rms_norm: bool | None = None
    swiglu: bool | None = None


@dataclass
class TrainingConfig:
    """Core training hyper-parameters shared across all methods."""

    max_steps: int | None = None
    num_train_epochs: float | None = None
    num_training_samples: int | None = None
    num_training_tokens: int | None = None

    learning_rate: float = 2.0e-5
    effective_batch_size: int = 512
    per_device_train_batch_size: int = 4
    warmup_steps: float = field(
        default=0.0,
        metadata={
            "help": (
                "Linear warmup duration. Values in [0, 1) are interpreted as a "
                "ratio of total training steps; values >= 1 are interpreted as an "
                "absolute number of steps; 0 disables warmup."
            )
        },
    )
    # See post_training.utils.lr_scheduler for the supported types.
    lr_scheduler_type: str = "linear"
    lr_scheduler_kwargs: LRSchedulerKwargs | None = field(default_factory=LRSchedulerKwargs)
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.0
    adam_epsilon: float = 1e-8

    gradient_checkpointing: bool = True
    gradient_checkpointing_kwargs: GradientCheckpointingKwargs | None = field(
        default_factory=GradientCheckpointingKwargs
    )
    bf16: bool = True
    seed: int = 42
    use_liger_kernel: bool = True
    liger_kernel_config: LigerKernelConfig | None = None


# ---------------------------------------------------------------------------
# Method-specific configs
# ---------------------------------------------------------------------------


@dataclass
class SFTMethodConfig:
    """Parameters unique to supervised fine-tuning."""

    max_seq_length: int = 4096
    packing: bool = True
    dataset_num_proc: int | None = None
    # What to do with a row whose supervised span starts inside max_seq_length
    # and continues past it. Such a row trains on an answer cut mid-sentence.
    # "warn" keeps it and says so; "drop" removes it, for when the sequence
    # length is fixed by memory and shortening the data is the only option.
    # Dropping is never silent: it changes the realised mixture, because
    # data.datasets[].weight applies to the rows that survive filtering.
    truncated_span_action: str = "warn"


@dataclass
class DPOMethodConfig:
    """Parameters unique to direct preference optimisation."""

    beta: float = 5.0
    loss_type: str = "sigmoid"
    ref_model_name_or_path: str | None = None
    # Pins the ref repo only; independent of model.revision when ref_model_name_or_path
    # points at a different repo. null = the ref repo's default branch.
    ref_model_revision: str | None = None
    max_seq_length: int = 2048
    dataset_num_proc: int | None = None
    # Score the dataset with the reference model once, before training, and drop the
    # reference model afterwards. The batch size defaults to per_device_train_batch_size.
    precompute_ref_log_probs: bool = False
    precompute_ref_batch_size: int | None = None


@dataclass
class CheckpointingConfig:
    """Checkpoint saving strategy."""

    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 2
    # When set to ``None`` (or a non-positive value via CLI overrides), inference
    # checkpoints are disabled and no `inference_checkpoints/` directory is created.
    inference_checkpoint_steps: int | None = 200
    inference_checkpoint_path: str = "inference_checkpoints"


@dataclass
class DatasetEntry:
    """A single dataset in the data mix."""

    name: str = MISSING
    path: str = MISSING
    data_dir: str | None = None
    subset: str | None = None
    split: str = "train"
    weight: float = 1.0
    transform: str | None = None


@dataclass
class DataConfig:
    """Dataset mixing and chat template selection."""

    chat_template: str = "default"
    num_proc: int | None = None  # None = auto (capped at 32)
    seed: int = 42  # Deterministic seed used for dataset resampling and shuffling.
    datasets: list[DatasetEntry] = field(default_factory=list)


@dataclass
class AccelerateConfig:
    """Flags forwarded to ``accelerate launch`` for explicit multi-node control."""

    mixed_precision: str = "bf16"
    # Only takes effect when the top-level `deepspeed:` config is also set;
    # `deepspeed: null` disables DeepSpeed at launch regardless of this flag.
    use_deepspeed: bool = True
    deepspeed_multinode_launcher: str = "standard"
    same_network: bool = True
    rdzv_backend: str = "static"
    dynamo_backend: str = "inductor"


@dataclass
class FSDPConfig:
    """FSDP settings, forwarded to ``accelerate launch`` as ``--fsdp_*`` flags.

    They go on the launch line, not into ``TrainingArguments``: TRL loads the
    policy model before the ``Accelerator`` exists, and rank-0-only loading
    (``cpu_ram_efficient_loading``) reads the launch environment at that point.
    """

    # 1 = FullyShardedDataParallel (flat params), 2 = fully_shard (per-param DTensor).
    # Version 1 requires state_dict_type FULL_STATE_DICT (its sharded resume drops the
    # optimizer state).
    version: int = 2
    # FSDP2 maps FULL_SHARD / SHARD_GRAD_OP to reshard_after_forward true / false.
    sharding_strategy: str = "FULL_SHARD"
    auto_wrap_policy: str = "TRANSFORMER_BASED_WRAP"
    # null wraps the classes in the model's `_no_split_modules` (e.g. the decoder layer).
    transformer_layer_cls_to_wrap: list[str] | None = None
    # Only read by SIZE_BASED_WRAP; null keeps accelerate's default.
    min_num_params: int | None = None
    # FSDP1 only: backward_prefetch, forward_prefetch and use_orig_params.
    backward_prefetch: str = "BACKWARD_PRE"
    forward_prefetch: bool = False
    # Format of the resumable checkpoints/ saves. Inference checkpoints are always full.
    state_dict_type: str = "SHARDED_STATE_DICT"
    use_orig_params: bool = True
    offload_params: bool = False
    # Must be false for method 'dpo' with version 2 (TRL never broadcasts the
    # reference model's weights).
    cpu_ram_efficient_loading: bool = True
    sync_module_states: bool = True
    # Mutually exclusive with training.gradient_checkpointing.
    activation_checkpointing: bool = False


@dataclass
class LoggingConfig:
    """Logging and experiment tracking."""

    report_to: list[str] = field(default_factory=lambda: ["wandb", "tensorboard"])
    wandb_project: str = "post-training"
    logging_steps: int = 1
    include_num_input_tokens_seen: str = "non_padding"


@dataclass
class ContainerConfig:
    """Singularity / Apptainer container settings."""

    image: str | None = None
    bind_mounts: list[str] = field(default_factory=list)
    env_file: str | None = None
    path: str = "/usr/local/bin:/usr/bin:/bin"


@dataclass
class SlurmConfig:
    """SLURM job scheduler parameters."""

    partition: str = "gpu"
    account: str | None = None
    qos: str | None = None
    exclude: str | None = None
    num_nodes: int = 1
    gpus_per_node: int = 4
    cpus_per_task: int = 32
    cpus_per_gpu: int | None = None
    mem: str | None = None
    wall_time: str = "02:00:00"
    job_name: str = "post-training"
    signal_time_seconds: int = 300
    max_failures: int = 3
    modules: list[str] = field(default_factory=list)
    module_purge: bool = False


@dataclass
class DebugConfig:
    """Debug / quick-iteration mode."""

    enabled: bool = False
    override_existing: bool = False
    # Fingerprint weights + optimizer state at each save and verify them after a
    # resume (see post_training/callbacks/resume_check.py).
    resume_check: bool = False


@dataclass
class PathsConfig:
    """Output directory layout."""

    output_base: str = "outputs"
    debug_base: str = "outputs/debug"


@dataclass
class ThinkingConditioningConfig:
    """Optional Qwen3 SFT instructions, with omission applied to reasoning rows."""

    enable: bool = False
    default_mode_omission_probability: float = 0.5


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass
class PostTrainingConfig:
    """Root configuration that composes every sub-config."""

    method: str = "sft"
    run_name: str | None = None
    offline: bool = False
    backend: str = "trl"
    llamafactory: dict | None = None
    container: ContainerConfig | None = None
    prefetch_assets: bool = True

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    checkpointing: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    thinking_conditioning: ThinkingConditioningConfig = field(
        default_factory=ThinkingConditioningConfig
    )

    # Method-specific (only the active method's block is used at runtime).
    sft: SFTMethodConfig = field(default_factory=SFTMethodConfig)
    dpo: DPOMethodConfig = field(default_factory=DPOMethodConfig)

    # Infrastructure.
    # Inline DeepSpeed config dict. Set to null to disable DeepSpeed entirely.
    deepspeed: dict[str, Any] | None = None
    # FSDP settings (TRL with a container only). Mutually exclusive with `deepspeed:`.
    fsdp: FSDPConfig | None = None
    accelerate: AccelerateConfig = field(default_factory=AccelerateConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        yaml_path: str | Path,
        cli_overrides: list[str] | None = None,
    ) -> PostTrainingConfig:
        """Load config from *yaml_path*, merge CLI dot-list overrides, validate.

        Parameters
        ----------
        yaml_path:
            Path to the YAML configuration file.
        cli_overrides:
            Optional list of ``"key=value"`` strings (OmegaConf dot-list
            notation) that take precedence over the YAML values.

        Returns
        -------
        PostTrainingConfig
            Fully resolved and validated configuration object.
        """
        schema = OmegaConf.structured(cls)
        file_cfg = OmegaConf.load(yaml_path)

        # Migrate deprecated training.warmup_ratio -> training.warmup_steps
        file_dict = OmegaConf.to_container(file_cfg, resolve=False)
        if isinstance(file_dict, dict):
            training_dict = file_dict.get("training", {})
            if isinstance(training_dict, dict) and "warmup_ratio" in training_dict:
                logger.warning(
                    "training.warmup_ratio is deprecated; use training.warmup_steps "
                    "(values < 1 are interpreted as a ratio). Auto-migrating."
                )
                training_dict.setdefault("warmup_steps", training_dict.pop("warmup_ratio"))
                file_cfg = OmegaConf.create(file_dict)

        merged: DictConfig = OmegaConf.merge(schema, file_cfg)

        if cli_overrides:
            cli_cfg = OmegaConf.from_dotlist(cli_overrides)
            merged = OmegaConf.merge(merged, cli_cfg)

        config: PostTrainingConfig = OmegaConf.to_object(merged)  # type: ignore[assignment]
        config._validate()
        return config

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save(self, yaml_path: str | Path) -> None:
        """Save the configuration to a YAML file."""
        OmegaConf.save(self, yaml_path)

    # ------------------------------------------------------------------
    # Validation & derived values
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Run cross-field validation."""
        from post_training.backend import get_backend

        get_backend(self.backend).validate(self)

    def resolve_max_steps(self) -> int | None:
        """Return the effective step limit without mutating the configured budget.

        ``None`` denotes epoch-based training. Validation guarantees that one
        of the remaining branches applies for TRL step-based training.
        """
        t = self.training
        if t.max_steps is not None:
            return t.max_steps
        if t.num_training_samples is not None:
            return math.ceil(t.num_training_samples / t.effective_batch_size)
        if t.num_training_tokens is not None:
            tokens_per_step = t.effective_batch_size * self.sft.max_seq_length
            return math.ceil(t.num_training_tokens / tokens_per_step)
        return None

    def resolve_gradient_accumulation_steps(self, world_size: int) -> int:
        """Compute gradient accumulation steps from the effective batch size.

        Parameters
        ----------
        world_size:
            Total number of GPUs across all nodes.

        Returns
        -------
        int
            ``effective_batch_size / (per_device_train_batch_size * world_size)``

        Raises
        ------
        ValueError
            If the result is not an integer (i.e. the batch sizes are
            incompatible).
        """
        t = self.training
        gas = t.effective_batch_size / (t.per_device_train_batch_size * world_size)
        if gas != int(gas):
            raise ValueError(
                f"effective_batch_size ({t.effective_batch_size}) is not evenly "
                f"divisible by per_device_train_batch_size ({t.per_device_train_batch_size}) "
                f"* world_size ({world_size}). Got gradient_accumulation_steps={gas}."
            )
        return int(gas)
