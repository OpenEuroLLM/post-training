"""Tests for `training.gradient_checkpointing_kwargs.selective_save_modules`."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaConfig, LlamaForCausalLM

from post_training.backend import TRLBackend
from post_training.config import GradientCheckpointingKwargs, PostTrainingConfig
from post_training.methods.common import (
    apply_selective_save_modules,
    build_gradient_checkpointing_kwargs,
)
from post_training.methods.selective_checkpointing import (
    enable_selective_checkpointing,
    find_modules_to_save,
)

_LAYERS = 3
_HIDDEN = 16
_INTERMEDIATE = 40
_TOKENS = 14  # 2 rows of 7 tokens
_GC_KWARGS = {"use_reentrant": False, "early_stop": False}


def _model() -> LlamaForCausalLM:
    """A small model with the module names of the real one (q/k/v/o_proj, gate/up/down_proj)."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return LlamaForCausalLM(config).train()


class _OpLog(TorchDispatchMode):
    """Records each operation that runs, with the shapes of its tensor arguments."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        shapes = [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)]
        self.ops.append((str(func), shapes))
        return func(*args, **(kwargs or {}))


def _backward(model: LlamaForCausalLM) -> tuple[dict[str, torch.Tensor], int, int]:
    """Run one backward pass.

    Returns the gradients, the number of matrix multiplications with the shapes of the
    `down_proj` forward pass, and the number of attention forward operations. The
    second computation of gradient checkpointing runs inside the backward pass.
    """
    torch.manual_seed(1)
    input_ids = torch.randint(0, 50, (2, 7))
    model.zero_grad()
    loss = model(input_ids=input_ids, labels=input_ids).loss
    with _OpLog() as log:
        loss.backward()
    down_proj_shapes = [(_TOKENS, _INTERMEDIATE), (_INTERMEDIATE, _HIDDEN)]
    down_proj = sum(
        1 for op, shapes in log.ops if op == "aten.mm.default" and shapes == down_proj_shapes
    )
    attention = sum(
        1
        for op, _ in log.ops
        if "scaled_dot_product" in op and not op.endswith("_backward.default")
    )
    gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
    return gradients, down_proj, attention


def _config(**gc_kwargs) -> PostTrainingConfig:
    cfg = PostTrainingConfig()
    cfg.method = "sft"
    cfg.training.max_steps = 1
    cfg.training.gradient_checkpointing = True
    cfg.training.gradient_checkpointing_kwargs = GradientCheckpointingKwargs(**gc_kwargs)
    return cfg


# --- The policy ---------------------------------------------------------------


def test_down_proj_and_attention_are_not_computed_again():
    # No checkpointing: the backward pass of gate_proj and up_proj has the same
    # shapes as the down_proj forward pass. This is the count with no second computation.
    _, base_down_proj, base_attention = _backward(_model())
    assert base_attention == 0

    plain = _model()
    plain.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(_GC_KWARGS))
    _, plain_down_proj, plain_attention = _backward(plain)
    assert plain_down_proj == base_down_proj + _LAYERS
    assert plain_attention == _LAYERS

    selective = _model()
    assert enable_selective_checkpointing(selective, ["down_proj"]) == _LAYERS
    selective.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(_GC_KWARGS))
    _, selective_down_proj, selective_attention = _backward(selective)
    assert selective_down_proj == base_down_proj
    assert selective_attention == 0


@pytest.mark.parametrize("module_names", [["down_proj"], ["down_proj", "o_proj", "q_proj"]])
def test_gradients_are_those_of_no_checkpointing(module_names):
    expected, _, _ = _backward(_model())

    model = _model()
    enable_selective_checkpointing(model, module_names)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(_GC_KWARGS))
    gradients, _, _ = _backward(model)

    assert gradients.keys() == expected.keys()
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradient, expected[name], msg=name)


def test_second_step_works():
    """The saved outputs of one step must not stay for the next one."""
    model = _model()
    enable_selective_checkpointing(model, ["down_proj"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(_GC_KWARGS))
    first, _, _ = _backward(model)
    second, _, _ = _backward(model)
    for name, gradient in second.items():
        torch.testing.assert_close(gradient, first[name], msg=name)


def test_find_modules_matches_the_last_name_part():
    found = find_modules_to_save(_model(), ["down_proj"])
    assert [name for name, _ in found] == [
        f"model.layers.{i}.mlp.down_proj" for i in range(_LAYERS)
    ]


def test_unknown_module_name_fails():
    with pytest.raises(ValueError, match="no linear module named \\['dwn_proj'\\]"):
        enable_selective_checkpointing(_model(), ["down_proj", "dwn_proj"])


def test_second_enable_changes_nothing():
    model = _model()
    assert enable_selective_checkpointing(model, ["down_proj"]) == _LAYERS
    wrapper = model.gradient_checkpointing_enable
    assert enable_selective_checkpointing(model, ["down_proj"]) == _LAYERS
    assert model.gradient_checkpointing_enable is wrapper
    assert len(model.model.layers[0].mlp.down_proj._forward_hooks) == 1


def test_takes_the_place_of_the_trl_wrapper():
    """TRL's wrapper sets its own context function; ours must not call it."""
    model = _model()

    def trl_wrapper(gradient_checkpointing_kwargs=None, **kwargs):
        raise AssertionError("the TRL wrapper was called")

    trl_wrapper._is_sac_wrapped = True
    model.gradient_checkpointing_enable = trl_wrapper

    enable_selective_checkpointing(model, ["down_proj"])
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={**_GC_KWARGS, "selective": True}
    )

    checkpoint_kwargs = model.model.layers[0]._gradient_checkpointing_func.keywords
    assert "selective" not in checkpoint_kwargs
    assert checkpoint_kwargs["use_reentrant"] is False
    assert checkpoint_kwargs["early_stop"] is False
    assert checkpoint_kwargs["context_fn"] is not None
    assert model.gradient_checkpointing_enable._is_sac_wrapped is True


# --- The config ---------------------------------------------------------------


def test_default_is_empty_and_the_key_is_never_sent(monkeypatch):
    import importlib.metadata

    assert GradientCheckpointingKwargs().selective_save_modules == []
    assert "selective_save_modules" not in build_gradient_checkpointing_kwargs(_config())

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.17.1")
    kwargs = build_gradient_checkpointing_kwargs(
        _config(selective=True, early_stop=False, selective_save_modules=["down_proj"])
    )
    assert "selective_save_modules" not in kwargs
    assert kwargs["selective"] is True


def test_save_modules_require_selective():
    with pytest.raises(ValueError, match="selective_save_modules requires selective: true"):
        TRLBackend().validate(_config(selective_save_modules=["down_proj"]))


def test_save_modules_pass_validation_with_selective():
    TRLBackend().validate(_config(selective=True, selective_save_modules=["down_proj"]))


def test_save_modules_load_from_yaml(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "method: sft\n"
        "backend: trl\n"
        "training:\n"
        "  max_steps: 1\n"
        "  gradient_checkpointing: true\n"
        "  gradient_checkpointing_kwargs:\n"
        "    selective: true\n"
        "    selective_save_modules: [down_proj]\n"
        "data:\n"
        "  datasets:\n"
        "    - {name: dummy, path: dummy/path, weight: 1.0}\n"
    )
    config = PostTrainingConfig.load(config_path)
    assert list(config.training.gradient_checkpointing_kwargs.selective_save_modules) == [
        "down_proj"
    ]


# --- The call for the trainer -------------------------------------------------


def _trainer(model) -> SimpleNamespace:
    args = SimpleNamespace(gradient_checkpointing_kwargs={**_GC_KWARGS, "selective": True})
    return SimpleNamespace(model=model, args=args)


def test_apply_installs_the_policy_and_turns_checkpointing_on():
    model = _model()
    trainer = _trainer(model)
    apply_selective_save_modules(
        trainer, _config(selective=True, early_stop=False, selective_save_modules=["down_proj"])
    )

    assert model.is_gradient_checkpointing
    assert "context_fn" in model.model.layers[0]._gradient_checkpointing_func.keywords
    # The trainer's own kwargs keep the TRL key; Trainer sends them again in train().
    assert trainer.args.gradient_checkpointing_kwargs["selective"] is True
    _, down_proj, attention = _backward(model)
    _, base_down_proj, _ = _backward(_model())
    assert (down_proj, attention) == (base_down_proj, 0)


@pytest.mark.parametrize(
    "gc_kwargs",
    [{}, {"selective": True}, {"selective": False, "selective_save_modules": ["down_proj"]}],
)
def test_apply_does_nothing_without_the_option(gc_kwargs):
    model = _model()
    apply_selective_save_modules(_trainer(model), _config(**gc_kwargs))
    assert not model.is_gradient_checkpointing
    assert len(model.model.layers[0].mlp.down_proj._forward_hooks) == 0
