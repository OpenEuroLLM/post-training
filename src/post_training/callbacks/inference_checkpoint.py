"""Callback that saves minimal inference-only checkpoints.

Unlike the full training checkpoints managed by TRL (which include
optimizer / scheduler states), these contain only the model weights and
tokenizer — just enough to load the model for inference or evaluation.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from post_training.callbacks.checkpoint_permissions import apply_umask

logger = logging.getLogger(__name__)


class InferenceCheckpointCallback(TrainerCallback):
    """Save model + tokenizer every *save_steps* global steps.

    Parameters
    ----------
    save_steps:
        Interval (in global steps) between inference checkpoint saves.
    output_dir:
        Directory under which ``step-<N>/`` sub-directories are created.
    """

    def __init__(self, save_steps: int, output_dir: str | Path) -> None:
        self.save_steps = save_steps
        self.output_dir = Path(output_dir)
        # Set by ``bind_trainer`` once the trainer exists. Under FSDP the
        # ``model`` passed to callbacks holds only this rank's shards, so the
        # full weights must be gathered through the trainer's accelerator.
        self.trainer: Any = None

    def bind_trainer(self, trainer: Any) -> None:
        self.trainer = trainer

    # ------------------------------------------------------------------

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        processing_class=None,
        **kwargs,
    ) -> None:
        # Treat non-positive save interval as \"disabled\" (extra safety in case of
        # misconfiguration; such values should normally prevent the callback from
        # being constructed at all).
        if self.save_steps <= 0:
            return

        if state.global_step == 0:
            return

        is_periodic = state.global_step % self.save_steps == 0
        is_last_step = state.global_step == state.max_steps
        if not (is_periodic or is_last_step):
            return

        trainer = self.trainer
        if trainer is None and os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true":
            raise RuntimeError(
                "InferenceCheckpointCallback needs bind_trainer() under FSDP to gather the "
                "sharded weights."
            )
        fsdp = trainer is not None and trainer.is_fsdp_enabled
        state_dict = None
        if fsdp:
            # A collective: every rank must join, so this runs before the rank-0 check.
            # Only rank 0 receives the full (CPU) state dict.
            state_dict = trainer.accelerator.get_state_dict(trainer.model)

        # Only save on the main process.
        if not state.is_world_process_zero:
            return

        save_path = self.output_dir / f"step-{state.global_step}"
        save_path.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Saving inference checkpoint at step %d → %s",
            state.global_step,
            save_path,
        )

        if fsdp:
            unwrapped = trainer.accelerator.unwrap_model(trainer.model)
            unwrapped.save_pretrained(save_path, state_dict=state_dict)
        elif model is not None:
            model.save_pretrained(save_path)
        if processing_class is not None:
            processing_class.save_pretrained(save_path)

        # safetensors writes the weights with mode 600, whatever the umask is.
        apply_umask(save_path)
