"""Tests for the access rights of checkpoint files (safetensors writes mode 600)."""

import importlib.util
import os
import stat
from types import SimpleNamespace

import pytest

from post_training.callbacks import checkpoint_permissions
from post_training.callbacks.checkpoint_permissions import (
    CheckpointPermissionsCallback,
    apply_umask,
)
from post_training.callbacks.inference_checkpoint import InferenceCheckpointCallback


@pytest.fixture
def umask(monkeypatch):
    """Set the umask that apply_umask uses (the one read at import) for one test."""

    def set_umask(value):
        monkeypatch.setattr(checkpoint_permissions, "_UMASK", value)

    set_umask(0o002)
    return set_umask


@pytest.fixture
def process_umask():
    """Set the umask of the process for one test and restore it afterwards."""
    before = os.umask(0o002)

    def set_umask(value):
        os.umask(value)

    yield set_umask
    os.umask(before)


def _private_file(path):
    """A file with mode 600, as safetensors writes it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights")
    path.chmod(0o600)
    return path


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_apply_umask_gives_a_private_file_the_read_access_of_the_umask(tmp_path, umask):
    umask(0o002)
    weights = _private_file(tmp_path / "model.safetensors")
    nested = _private_file(tmp_path / "pytorch_model" / "states.pt")

    apply_umask(tmp_path)

    assert _mode(weights) == 0o644
    assert _mode(nested) == 0o644


def test_apply_umask_keeps_a_file_private_under_a_private_umask(tmp_path, umask):
    umask(0o077)
    weights = _private_file(tmp_path / "model.safetensors")

    apply_umask(tmp_path)

    assert _mode(weights) == 0o600


def test_apply_umask_removes_no_bit(tmp_path, umask):
    umask(0o027)
    script = _private_file(tmp_path / "run.sh")
    script.chmod(0o755)

    apply_umask(tmp_path)

    assert _mode(script) == 0o755


def test_apply_umask_does_not_follow_a_symlink(tmp_path, umask):
    umask(0o002)
    outside = _private_file(tmp_path / "outside" / "secret")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "link").symlink_to(outside)

    apply_umask(checkpoint)

    assert _mode(outside) == 0o600


def test_on_save_fixes_the_checkpoint_of_the_current_step(tmp_path, umask):
    umask(0o002)
    current = _private_file(tmp_path / "checkpoint-20" / "model.safetensors")
    other = _private_file(tmp_path / "checkpoint-10" / "model.safetensors")
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=20, is_world_process_zero=True)

    CheckpointPermissionsCallback().on_save(args, state, None)

    assert _mode(current) == 0o644
    assert _mode(other) == 0o600


def test_on_save_does_nothing_on_other_ranks(tmp_path, umask):
    umask(0o002)
    weights = _private_file(tmp_path / "checkpoint-20" / "model.safetensors")
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=20, is_world_process_zero=False)

    CheckpointPermissionsCallback().on_save(args, state, None)

    assert _mode(weights) == 0o600


def test_on_save_accepts_a_step_with_no_checkpoint_directory(tmp_path):
    args = SimpleNamespace(output_dir=str(tmp_path))
    state = SimpleNamespace(global_step=20, is_world_process_zero=True)

    CheckpointPermissionsCallback().on_save(args, state, None)


def test_inference_checkpoint_is_readable_for_the_group(tmp_path, umask, monkeypatch):
    umask(0o002)
    monkeypatch.delenv("ACCELERATE_USE_FSDP", raising=False)

    class _Model:
        def save_pretrained(self, path, state_dict=None):
            _private_file(path / "model.safetensors")

    callback = InferenceCheckpointCallback(save_steps=10, output_dir=tmp_path)
    state = SimpleNamespace(global_step=10, max_steps=100, is_world_process_zero=True)

    callback.on_step_end(None, state, None, model=_Model())

    assert _mode(tmp_path / "step-10" / "model.safetensors") == 0o644


def test_the_callback_is_in_every_run(tmp_path):
    from post_training.config import PostTrainingConfig
    from post_training.methods.common import build_callbacks

    callbacks = build_callbacks(PostTrainingConfig(), tmp_path)

    assert any(isinstance(c, CheckpointPermissionsCallback) for c in callbacks)


def test_the_umask_is_read_at_import(process_umask):
    process_umask(0o027)
    # A separate copy of the module, so that the module of the other tests stays as it is.
    spec = importlib.util.spec_from_file_location(
        "checkpoint_permissions_copy", checkpoint_permissions.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module._UMASK == 0o027
    assert os.umask(0o027) == 0o027  # the import restored the umask of the process


def test_apply_umask_does_not_change_the_umask_of_the_process(tmp_path, umask, monkeypatch):
    umask(0o002)
    weights = _private_file(tmp_path / "model.safetensors")

    def no_umask(_):
        raise AssertionError("apply_umask must not set the umask of the process")

    monkeypatch.setattr(checkpoint_permissions.os, "umask", no_umask)
    apply_umask(tmp_path)

    assert _mode(weights) == 0o644
