"""Thinking-mode instructions for the Qwen3 chat template (SFT and DPO).

Each row gets a ``chat_template_kwargs`` column with a ``thinking_instruction``,
which the ``qwen3`` template appends to the system prompt:

- a row with no supervised reasoning gets ``no_think``;
- a row with supervised reasoning gets ``think``, or, with the omission
  probability, no instruction at all.

Only rows with reasoning appear without an instruction, so the model learns to
reason by default. SFT classifies a row by its ``messages``. DPO classifies a
pair by its ``chosen`` answer, so the instruction always agrees with the
preferred answer: in a pair where only one answer reasons, DPO prefers
reasoning under ``think`` and no reasoning under ``no_think``.
"""

from __future__ import annotations

import logging
import random

import pyarrow as pa
from datasets import Dataset

logger = logging.getLogger(__name__)


def has_supervised_reasoning(messages: list[dict]) -> bool:
    """Return True if an assistant turn after the last user message reasons.

    These are the turns that the ``qwen3`` template supervises. Tool responses
    do not count as user messages. Reasoning is either a non-empty
    ``reasoning_content`` field or a non-empty ``<think>`` block in ``content``.
    """
    for message in reversed(messages):
        content = message.get("content")
        if (
            message["role"] == "user"
            and isinstance(content, str)
            and not (content.startswith("<tool_response>") and content.endswith("</tool_response>"))
        ):
            break
        if message["role"] != "assistant":
            continue
        reasoning = message.get("reasoning_content")
        if not isinstance(reasoning, str):
            reasoning = ""
            if isinstance(content, str) and "</think>" in content:
                reasoning = content.split("</think>", 1)[0].rsplit("<think>", 1)[-1]
        if reasoning.strip():
            return True
    return False


def _classify(messages: object, column: str) -> bool:
    if not isinstance(messages, list):
        raise ValueError(
            "thinking_conditioning needs conversational data: the "
            f"'{column}' column must hold a list of messages, got {type(messages).__name__}."
        )
    return has_supervised_reasoning(messages)


def with_thinking_instructions(
    ds: Dataset,
    omission_probability: float,
    seed: int,
    num_proc: int,
    *,
    column: str = "messages",
) -> Dataset:
    """Add a ``chat_template_kwargs`` column with each row's thinking instruction.

    Parameters
    ----------
    ds:
        Dataset whose *column* holds a list of messages.
    omission_probability:
        Share of the rows with reasoning that get no instruction.
    seed:
        Seed that selects those rows; the same seed gives the same instructions.
    num_proc:
        Number of worker processes for ``.map()``.
    column:
        The column to classify: ``messages`` for SFT, ``chosen`` for DPO.
    """
    reasoning = ds.map(
        lambda row: {"has_reasoning": _classify(row[column], column)},
        remove_columns=ds.column_names,
        num_proc=num_proc,
        desc="Classifying supervised assistant reasoning",
    )["has_reasoning"]
    indices = [i for i, value in enumerate(reasoning) if value]
    explicit_count = round(len(indices) * (1 - omission_probability))
    selected = set(random.Random(seed).sample(indices, explicit_count))
    logger.info(
        "Thinking instructions: %d explicit, %d omitted, %d no_think before filtering.",
        len(selected),
        len(indices) - len(selected),
        len(ds) - len(indices),
    )
    instructions = pa.array(
        (
            "think" if i in selected else None if value else "no_think"
            for i, value in enumerate(reasoning)
        ),
        type=pa.string(),
    )
    return ds.add_column(
        "chat_template_kwargs",
        pa.StructArray.from_arrays([instructions], names=["thinking_instruction"]),
    )
