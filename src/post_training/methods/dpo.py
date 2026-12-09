"""Direct preference optimisation (DPO) method."""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from accelerate import PartialState
from datasets import Dataset
from trl import DPOConfig, DPOTrainer

from post_training.data.loader import load_and_mix_datasets
from post_training.data.thinking import with_thinking_instructions
from post_training.methods.common import (
    align_generation_eos,
    bind_inference_checkpoint_callback,
    build_callbacks,
    build_common_training_kwargs,
    build_model_init_kwargs,
    build_tokenizer,
    prioritize_metric_callbacks,
    sanitize_generation_config,
)

if TYPE_CHECKING:
    from post_training.config import PostTrainingConfig

logger = logging.getLogger(__name__)


def _filter_dpo_rows(
    ds: Dataset,
    num_proc: int,
    seed: int = 42,
    *,
    thinking_omission_probability: float | None = None,
) -> Dataset:
    """Drop rows with an empty ``chosen`` or ``rejected`` field.

    With *thinking_omission_probability*, also add each pair's thinking
    instruction, classified by its ``chosen`` answer (see
    :mod:`post_training.data.thinking`).
    """
    ds = ds.filter(
        lambda row: len(row["chosen"]) > 0 and len(row["rejected"]) > 0,
        num_proc=num_proc,
        desc="filtering empty preference pairs",
    )
    if thinking_omission_probability is not None:
        ds = with_thinking_instructions(
            ds, thinking_omission_probability, seed, num_proc, column="chosen"
        )
    return ds


def build_dpo_trainer(config: PostTrainingConfig, run_dir: Path) -> DPOTrainer:
    """Build a TRL :class:`DPOTrainer` from *config*.

    Parameters
    ----------
    config:
        Fully resolved post-training configuration.
    run_dir:
        Run output directory (already created).

    Returns
    -------
    DPOTrainer
        Ready to call ``.train()``.
    """
    mc = config.dpo  # method-specific config

    conditioning = config.thinking_conditioning
    omission_probability = (
        conditioning.default_mode_omission_probability if conditioning.enable else None
    )

    tokenizer = build_tokenizer(config)
    with PartialState().main_process_first():
        dataset = load_and_mix_datasets(
            config.data,
            dataset_filter_fn=partial(
                _filter_dpo_rows, thinking_omission_probability=omission_probability
            ),
        )

    dpo_config = DPOConfig(
        **build_common_training_kwargs(config, run_dir),
        beta=mc.beta,
        loss_type=mc.loss_type,
        max_length=mc.max_seq_length,
        dataset_num_proc=mc.dataset_num_proc,
        precompute_ref_log_probs=mc.precompute_ref_log_probs,
        precompute_ref_batch_size=mc.precompute_ref_batch_size,
        model_init_kwargs=build_model_init_kwargs(config),
    )

    trainer = DPOTrainer(
        model=config.model.name_or_path,
        ref_model=mc.ref_model_name_or_path,  # None → TRL creates implicit copy
        processing_class=tokenizer,
        train_dataset=dataset,
        args=dpo_config,
        callbacks=build_callbacks(config, run_dir),
    )
    sanitize_generation_config(trainer)
    align_generation_eos(trainer)
    prioritize_metric_callbacks(trainer)
    bind_inference_checkpoint_callback(trainer)
    return trainer
