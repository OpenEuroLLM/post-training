"""Tests for the access rights of checkpoint files (safetensors writes mode 600)."""

import os
import stat
from types import SimpleNamespace

import pytest

from post_training.callbacks.checkpoint_permissions import (
    CheckpointPermissionsCallback,
    apply_umask,
)
from post_training.callbacks.inference_checkpoint import InferenceCheckpointCallback


@pytest.fixture
def umask():
    """Set the umask for one test and restore it afterwards."""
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
