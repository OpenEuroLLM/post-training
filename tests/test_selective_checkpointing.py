"""Tests for `training.gradient_checkpointing_kwargs.selective`."""

import pytest

from post_training.backend import TRLBackend
from post_training.config import GradientCheckpointingKwargs, PostTrainingConfig
from post_training.methods import common
from post_training.methods.common import build_gradient_checkpointing_kwargs


def _config(**gc_kwargs) -> PostTrainingConfig:
    """An SFT config that passes validation, with the given gradient checkpointing kwargs."""
    cfg = PostTrainingConfig()
    cfg.method = "sft"
    cfg.training.max_steps = 1
    cfg.training.gradient_checkpointing = True
    cfg.training.gradient_checkpointing_kwargs = GradientCheckpointingKwargs(**gc_kwargs)
    return cfg


def _set_trl_version(monkeypatch, trl_version: str) -> None:
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: trl_version)


def test_selective_is_off_by_default_and_not_sent():
    """torch.utils.checkpoint rejects unknown keys, so a false value must not be sent."""
    kwargs = build_gradient_checkpointing_kwargs(_config())
    assert "selective" not in kwargs
    assert kwargs == {
        "use_reentrant": False,
        "determinism_check": "default",
        "debug": False,
        "early_stop": True,
    }


def test_no_kwargs_stay_none():
    cfg = _config()
    cfg.training.gradient_checkpointing_kwargs = None
    assert build_gradient_checkpointing_kwargs(cfg) is None


def test_selective_is_sent_when_trl_knows_it(monkeypatch):
    _set_trl_version(monkeypatch, "1.17.1")
    kwargs = build_gradient_checkpointing_kwargs(_config(selective=True, early_stop=False))
    assert kwargs["selective"] is True
    assert kwargs["use_reentrant"] is False
    assert kwargs["early_stop"] is False


@pytest.mark.parametrize("trl_version", ["1.7.0", "1.14.2"])
def test_selective_fails_with_an_old_trl(monkeypatch, trl_version):
    _set_trl_version(monkeypatch, trl_version)
    with pytest.raises(RuntimeError, match="needs trl >= 1.15.0"):
        build_gradient_checkpointing_kwargs(_config(selective=True))


def test_min_version_is_the_first_release_with_the_feature():
    assert common._SELECTIVE_CHECKPOINTING_MIN_TRL == "1.15.0"


def test_selective_passes_validation_for_sft():
    TRLBackend().validate(_config(selective=True))


def test_selective_requires_sft():
    cfg = _config(selective=True)
    cfg.method = "dpo"
    with pytest.raises(ValueError, match="requires method=sft"):
        TRLBackend().validate(cfg)


def test_selective_requires_gradient_checkpointing():
    cfg = _config(selective=True)
    cfg.training.gradient_checkpointing = False
    with pytest.raises(ValueError, match="gradient_checkpointing: true"):
        TRLBackend().validate(cfg)


def test_selective_requires_non_reentrant():
    with pytest.raises(ValueError, match="use_reentrant: false"):
        TRLBackend().validate(_config(selective=True, use_reentrant=True))


def test_selective_loads_from_yaml(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "method: sft\n"
        "backend: trl\n"
        "training:\n"
        "  max_steps: 1\n"
        "  gradient_checkpointing: true\n"
        "  gradient_checkpointing_kwargs:\n"
        "    selective: true\n"
        "data:\n"
        "  datasets:\n"
        "    - {name: dummy, path: dummy/path, weight: 1.0}\n"
    )
    config = PostTrainingConfig.load(config_path)
    assert config.training.gradient_checkpointing_kwargs.selective is True
