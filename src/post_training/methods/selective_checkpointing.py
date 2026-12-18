"""Selective activation checkpointing that saves more than the attention output.

Gradient checkpointing computes each decoder layer a second time in the backward
pass. TRL's selective activation checkpointing (``selective: true``) saves the output
of the attention operation in the forward pass, so the second computation skips it.
This module replaces TRL's policy with one that also saves the output of the linear
modules named in ``selective_save_modules``: more memory, less to compute again.

The policy of ``torch.utils.checkpoint`` sees operations, not modules: a linear module
arrives as a matrix multiplication with no name. Forward hooks on the chosen modules
mark the time in which the forward pass is inside one of them, and the policy saves
the matrix multiplications of that time. The hooks also run in the second computation,
so the two passes make the same decisions.

``down_proj`` is the useful module with FSDP, where ``early_stop`` must be false: its
output goes only into the residual addition, so nothing in the backward pass needs
the second computation of it. With ``early_stop: true`` (DeepSpeed), torch already
stops before it and the option brings nothing.
"""

from __future__ import annotations

import logging
from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

logger = logging.getLogger(__name__)

# The attention operations, as in trl/models/selective_activation_checkpointing.py
# (TRL 1.17.1). The flash-attn kernels register under hashed names and are matched
# by the substring "flash_attn".
_ATTENTION_PACKET_NAMES = (
    "_scaled_dot_product_flash_attention",
    "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention",
    "_scaled_dot_product_flash_attention_for_cpu",
)

# What an nn.Linear is at the dispatcher level: `mm` with no bias, `addmm` with a
# bias; `linear` for a torch build that does not decompose it.
_LINEAR_PACKET_NAMES = ("mm", "addmm", "linear")

_INSTALLED_ATTR = "_post_training_selective_save_modules"


def _aten_ops(packet_names: tuple[str, ...]) -> set:
    return {
        packet.default
        for name in packet_names
        if (packet := getattr(torch.ops.aten, name, None)) is not None
    }


class _InsideSavedModule:
    """How many of the chosen modules the forward pass is inside of at this time."""

    def __init__(self) -> None:
        self.depth = 0

    def enter(self, module: nn.Module, args: tuple) -> None:
        self.depth += 1

    def leave(self, module: nn.Module, args: tuple, output: object) -> None:
        self.depth -= 1


def _build_policy_fn(inside: _InsideSavedModule):
    attention_ops = _aten_ops(_ATTENTION_PACKET_NAMES)
    linear_ops = _aten_ops(_LINEAR_PACKET_NAMES)

    def policy_fn(ctx, op, *args, **kwargs):
        if op in attention_ops:
            return CheckpointPolicy.MUST_SAVE
        if inside.depth > 0 and op in linear_ops:
            return CheckpointPolicy.MUST_SAVE
        if "flash_attn" in str(op):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return policy_fn


def find_modules_to_save(model: nn.Module, module_names: list[str]) -> list[tuple[str, nn.Linear]]:
    """Return the linear modules whose last name component is in *module_names*."""
    wanted = set(module_names)
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in wanted
    ]
    missing = wanted - {name.rsplit(".", 1)[-1] for name, _ in found}
    if missing:
        raise ValueError(
            "training.gradient_checkpointing_kwargs.selective_save_modules: the model has no "
            f"linear module named {sorted(missing)}."
        )
    return found


def enable_selective_checkpointing(model: nn.Module, module_names: list[str]) -> int:
    """Make gradient checkpointing save the attention output and the named modules' outputs.

    Wraps ``model.gradient_checkpointing_enable`` as TRL does, and takes the place of
    TRL's wrapper when there is one. Call ``model.gradient_checkpointing_enable``
    after this to put the policy into effect. Returns the number of modules whose
    output is saved; a second call for the same model changes nothing.
    """
    installed = getattr(model, _INSTALLED_ATTR, None)
    if installed is not None:
        return installed

    modules = find_modules_to_save(model, module_names)
    inside = _InsideSavedModule()
    for _, module in modules:
        module.register_forward_pre_hook(inside.enter)
        # always_call: an exception in the module must not leave the mark set.
        module.register_forward_hook(inside.leave, always_call=True)

    context_fn = partial(create_selective_checkpoint_contexts, _build_policy_fn(inside))
    # The class's method, not the instance attribute: that can be TRL's wrapper,
    # which sets its own context function.
    original_enable = type(model).gradient_checkpointing_enable.__get__(model)

    def gradient_checkpointing_enable(gradient_checkpointing_kwargs: dict | None = None, **kwargs):
        gradient_checkpointing_kwargs = dict(gradient_checkpointing_kwargs or {})
        gradient_checkpointing_kwargs.pop("selective", None)
        gradient_checkpointing_kwargs["use_reentrant"] = False
        gradient_checkpointing_kwargs["context_fn"] = context_fn
        return original_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs, **kwargs
        )

    # TRL's mark: its own enable function then leaves this wrapper in place.
    gradient_checkpointing_enable._is_sac_wrapped = True
    model.gradient_checkpointing_enable = gradient_checkpointing_enable
    setattr(model, _INSTALLED_ATTR, len(modules))
    return len(modules)
