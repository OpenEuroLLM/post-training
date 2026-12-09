"""Callback that logs the peak GPU memory of the main process at every logging step."""

from __future__ import annotations

import torch
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

_GIB = 1024**3


class GpuMemoryCallback(TrainerCallback):
    """Logs ``memory/gpu_peak_allocated_gib`` and ``memory/gpu_peak_reserved_gib``.

    The values are the peaks since the last logging step (since the start of
    training for the first one), for the GPU of the main
    process only (rank 0): the other ranks log nothing. A rank with a longer batch
    can have a higher peak, so the value is a sample, not the maximum of the job.

    ``allocated`` is memory occupied by tensors. ``reserved`` is memory held by
    the PyTorch caching allocator, including unused cached blocks; it excludes
    allocations outside that allocator and is not a complete OOM indicator.
    """

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> None:
        # Without this, the first value includes the peak of the model load.
        if state.is_world_process_zero and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict | None = None,
        **kwargs,
    ) -> None:
        if logs is None or not state.is_world_process_zero or not torch.cuda.is_available():
            return
        logs["memory/gpu_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / _GIB, 2)
        logs["memory/gpu_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / _GIB, 2)
        torch.cuda.reset_peak_memory_stats()
