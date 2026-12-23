"""Real CPU safetensors, ordinary CLI, mutation and no-clobber regressions."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from post_training import merge_checkpoints as merge


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def parent(root, offset):
    root.mkdir()
    write_json(
        root / "config.json",
        {
            "model_type": "qwen3",
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 20000000, "rope_type": "default"},
            "dtype": "bfloat16",
            "bos_token_id": 17,
            "eos_token_id": 19,
        },
    )
    write_json(root / "tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"})
    write_json(
        root / "tokenizer.json",
        {"version": "1.0", "model": {"type": "WordLevel", "vocab": {"x": 0}}},
    )
    write_json(root / "generation_config.json", {"eos_token_id": [19]})
    (root / "chat_template.jinja").write_text("{{ messages }}")
    tensors = {
        "a": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4) + offset,
        "b": torch.tensor([0.1, -0.2, 3.5], dtype=torch.bfloat16) + offset,
        "c": torch.tensor(0.5 + offset, dtype=torch.bfloat16),
    }
    save_file({"a": tensors["a"]}, root / "part-a.safetensors")
    save_file({"b": tensors["b"], "c": tensors["c"]}, root / "part-b.safetensors")
    write_json(
        root / "model.safetensors.index.json",
        {
            "weight_map": {
                "a": "part-a.safetensors",
                "b": "part-b.safetensors",
                "c": "part-b.safetensors",
            }
        },
    )
    return tensors


@pytest.fixture
def inputs(tmp_path):
    roots = [tmp_path / name for name in ("safety", "short", "long")]
    tensors = [parent(root, index / 4) for index, root in enumerate(roots)]
    return list(zip(roots, (0.55, 0.25, 0.20))), tensors


def read_output(path):
    index = json.loads((path / "model.safetensors.index.json").read_text())
    result = {}
    for key, shard in index["weight_map"].items():
        with safe_open(path / shard, framework="pt", device="cpu") as stream:
            result[key] = stream.get_tensor(key)
    return result


def historical_tensor(index):
    # Deterministic finite BF16 bit patterns spanning signs and exponents.
    words = [(item * 1103515245 + (index + 1) * 12345) & 0xFFFF for item in range(4096)]
    words = [word - 0x80 if word & 0x7F80 == 0x7F80 else word for word in words]
    return torch.tensor(words, dtype=torch.uint16).view(torch.bfloat16)


def test_matches_retained_golden_from_executed_historical_owner(inputs, tmp_path):
    components, originals = inputs
    for index, (root, _) in enumerate(components):
        originals[index]["a"] = historical_tensor(index)
        save_file({"a": originals[index]["a"]}, root / "part-a.safetensors")
    merge.merge_checkpoints(components, tmp_path / "output", max_shard_bytes=64)
    output = read_output(tmp_path / "output")
    fixture = Path(__file__).parent / "fixtures/linear_merge_historical.safetensors"
    provenance = json.loads(fixture.with_suffix(".json").read_text())
    assert merge.file_pin(fixture) == provenance["fixture"]
    with safe_open(fixture, framework="pt", device="cpu") as golden:
        assert set(golden.keys()) == output.keys()
        for key, actual in output.items():
            assert torch.equal(actual, golden.get_tensor(key)), key


def test_historical_ordered_arithmetic_full_inventory_and_no_model_specific_rewrite(
    inputs, tmp_path
):
    components, originals = inputs
    before = [merge.inventory(root) for root, _ in components]
    result = merge.merge_checkpoints(components, tmp_path / "merged", max_shard_bytes=8)
    actual = read_output(tmp_path / "merged")
    for key in actual:
        expected = originals[0][key].float() * 0.55
        expected.add_(originals[1][key].float(), alpha=0.25)
        expected.add_(originals[2][key].float(), alpha=0.20)
        assert torch.equal(actual[key], expected.bfloat16())
    assert before == [merge.inventory(root) for root, _ in components]
    assert result["components"][0]["files"] == before[0]
    assert result["producer"]["source"] == merge.file_pin(Path(merge.__file__))
    assert result["producer"]["torch"] == torch.__version__
    assert result["compatibility"]["config"]["bos_token_id"] == 17
    assert (tmp_path / "merged/config.json").read_bytes() == (
        components[0][0] / "config.json"
    ).read_bytes()
    actual_files = merge.inventory(tmp_path / "merged")
    actual_files.pop("merge_manifest.json")
    assert result["output_files"] == actual_files
    # The 24-byte tensor deliberately exceeds the 8-byte shard target and is preserved.
    assert len(list((tmp_path / "merged").glob("*.safetensors"))) == 2
    assert (
        json.loads((tmp_path / "merged/model.safetensors.index.json").read_text())["metadata"][
            "total_size"
        ]
        == 32
    )


def test_standard_script_cli_accepts_explicit_paths_with_spaces(inputs, tmp_path):
    components, _ = inputs
    script = Path(__file__).resolve().parents[1] / "scripts/merge_checkpoints.py"
    output = tmp_path / "new final export"
    command = [sys.executable, str(script)]
    for root, weight in components:
        command.extend(["--component", str(root), str(weight)])
    command.extend(["--output", str(output), "--max-shard-bytes", "8"])
    completed = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["tensors"] == 3
    repeated = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert repeated.returncode == 1 and "fresh destination" in repeated.stderr
    assert len(read_output(output)) == 3


@pytest.mark.parametrize(
    "field,value",
    [
        ("rms_norm_eps", 1e-5),
        ("_name_or_path", "different-parent"),
        ("future_architecture_setting", {"enabled": True}),
        ("rope_parameters", {"rope_theta": 1000000, "rope_type": "default"}),
    ],
)
def test_full_configuration_mismatch_rejected(inputs, tmp_path, field, value):
    components, _ = inputs
    path = components[1][0] / "config.json"
    config = json.loads(path.read_text())
    config[field] = value
    write_json(path, config)
    with pytest.raises(ValueError, match="Full config.json mismatch"):
        merge.merge_checkpoints(components, tmp_path / "output")
    assert not list(tmp_path.glob(".output.merge-*"))


def test_config_whitespace_and_key_order_are_not_scientific_changes(inputs, tmp_path):
    components, _ = inputs
    path = components[1][0] / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True, indent=4))
    merge.merge_checkpoints(components, tmp_path / "output")


def test_different_parent_shard_layouts_are_compatible(inputs, tmp_path):
    components, originals = inputs
    root = components[2][0]
    for path in root.glob("*.safetensors"):
        path.unlink()
    save_file(originals[2], root / "model.safetensors")
    write_json(
        root / "model.safetensors.index.json",
        {"weight_map": {key: "model.safetensors" for key in originals[2]}},
    )
    merge.merge_checkpoints(components, tmp_path / "output")
    assert len(read_output(tmp_path / "output")) == 3


@pytest.mark.parametrize(
    "name",
    [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_templates/tool.jinja",
        "additional_chat_templates/tool.jinja",
        "chat_template.json",
    ],
)
def test_all_tokenizer_and_generation_sidecars_have_symmetric_identity(inputs, tmp_path, name):
    components, _ = inputs
    path = components[1][0] / name
    path.parent.mkdir(exist_ok=True)
    if name == "tokenizer_config.json":
        write_json(path, {"tokenizer_class": "different"})
    else:
        path.write_text("changed")
    with pytest.raises(ValueError, match="sidecar mismatch"):
        merge.merge_checkpoints(components, tmp_path / "output")


@pytest.mark.parametrize(
    "weights",
    [
        [0.55, 0.25, 0.3],
        [-0.1, 0.5, 0.6],
        [math.nan, 0.5, 0.5],
        [math.inf, 0.5, 0.5],
        [0, 0.5, 0.5],
    ],
)
def test_invalid_weights_fail_without_output(inputs, tmp_path, weights):
    components, _ = inputs
    with pytest.raises(ValueError, match="weight"):
        merge.merge_checkpoints(
            [(root, weight) for (root, _), weight in zip(components, weights, strict=True)],
            tmp_path / "output",
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "kind", ["empty-directory", "directory", "file", "symlink", "broken-symlink"]
)
def test_existing_outputs_are_never_replaced(inputs, tmp_path, kind):
    components, _ = inputs
    output = tmp_path / "output"
    if kind.endswith("directory"):
        output.mkdir()
        if kind == "directory":
            (output / "sentinel").write_text("mine")
    elif kind == "file":
        output.write_text("mine")
    elif kind == "symlink":
        output.symlink_to(components[0][0], target_is_directory=True)
    else:
        output.symlink_to(tmp_path / "does-not-exist")
    with pytest.raises(FileExistsError):
        merge.merge_checkpoints(components, output)
    assert os.path.lexists(output)


def test_concurrent_empty_destination_is_not_replaced(inputs, tmp_path, monkeypatch):
    components, _ = inputs
    publish = merge.publish_fresh

    def competing_writer(source, destination):
        if destination.parent.name.startswith(".merge-publication-check-"):
            return publish(source, destination)
        destination.mkdir()
        publish(source, destination)

    monkeypatch.setattr(merge, "publish_fresh", competing_writer)
    with pytest.raises(FileExistsError):
        merge.merge_checkpoints(components, tmp_path / "output")
    assert list((tmp_path / "output").iterdir()) == []
    failed = list(tmp_path.glob(".output.merge-*/merge_failed.json"))
    assert len(failed) == 1 and json.loads(failed[0].read_text())["published"] is False


def test_parent_mutation_while_reading_is_rejected(inputs, tmp_path, monkeypatch):
    import safetensors

    components, _ = inputs
    original = safetensors.safe_open
    mutated = False

    class Reader:
        def __init__(self, *args, **kwargs):
            self.reader = original(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.reader, name)

        def get_tensor(self, key):
            nonlocal mutated
            value = self.reader.get_tensor(key)
            if not mutated:
                path = components[0][0] / "config.json"
                path.write_text(path.read_text() + "\n")
                mutated = True
            return value

    monkeypatch.setattr(safetensors, "safe_open", Reader)
    with pytest.raises(ValueError, match="Parent changed during merge"):
        merge.merge_checkpoints(components, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("fault", ["nonfinite", "shape", "dtype", "keys", "duplicate", "index"])
def test_malformed_checkpoint_fails_closed(inputs, tmp_path, fault):
    components, originals = inputs
    root = components[1][0]
    values = dict(originals[1])
    if fault == "index":
        write_json(
            root / "model.safetensors.index.json", {"weight_map": {"a": "missing.safetensors"}}
        )
    elif fault == "duplicate":
        save_file({"a": values["a"]}, root / "extra.safetensors")
    else:
        (root / "model.safetensors.index.json").unlink()
        for path in root.glob("*.safetensors"):
            path.unlink()
        if fault == "nonfinite":
            values["a"][0, 0] = math.nan
        elif fault == "shape":
            values["a"] = values["a"].flatten()
        elif fault == "dtype":
            values["a"] = values["a"].float()
        else:
            del values["a"]
        save_file(values, root / "model.safetensors")
    with pytest.raises(ValueError):
        merge.merge_checkpoints(components, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_output_inside_parent_refused_before_any_directory_creation(inputs):
    components, _ = inputs
    nested = components[0][0] / "new/merged"
    with pytest.raises(ValueError, match="inside a parent"):
        merge.merge_checkpoints(components, nested)
    assert not nested.parent.exists()


def test_symlink_checkpoint_content_refused(inputs, tmp_path):
    components, _ = inputs
    (components[0][0] / "linked.json").symlink_to(components[1][0] / "config.json")
    with pytest.raises(ValueError, match="not symlinks"):
        merge.merge_checkpoints(components, tmp_path / "output")


def test_duplicate_parent_and_too_few_components(inputs, tmp_path):
    components, _ = inputs
    with pytest.raises(ValueError, match="distinct"):
        merge.merge_checkpoints([(components[0][0], 0.5)] * 2, tmp_path / "output")
    with pytest.raises(ValueError, match="at least two"):
        merge.merge_checkpoints([(components[0][0], 1)], tmp_path / "output")


@pytest.mark.parametrize(
    "content", ['{"rms_norm_eps":1e-6,"rms_norm_eps":1e-5}', '{"rms_norm_eps":NaN}']
)
def test_ambiguous_or_nonfinite_config_rejected(inputs, tmp_path, content):
    components, _ = inputs
    (components[0][0] / "config.json").write_text(content)
    with pytest.raises(ValueError):
        merge.merge_checkpoints(components, tmp_path / "output")


@pytest.mark.parametrize("mask,expected", [("0002", 0o044), ("0077", 0)])
def test_group_read_access_follows_umask_without_changing_process_mask(
    tmp_path, monkeypatch, mask, expected
):
    root = tmp_path / "staged"
    root.mkdir(mode=0o700)
    (root / "weights").write_bytes(b"x")
    (root / "weights").chmod(0o600)
    original = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            f"Name:\ttest\nUmask:\t{mask}\n"
            if str(path) == "/proc/self/status"
            else original(path, *args, **kwargs)
        ),
    )
    merge.grant_export_read_access(root)
    assert root.stat().st_mode & 0o044 == expected
    assert (root / "weights").stat().st_mode & 0o044 == expected


@pytest.mark.parametrize("missing", ["config.json", "tokenizer_config.json", "tokenizer.json"])
def test_incomplete_inference_exports_rejected(inputs, tmp_path, missing):
    components, _ = inputs
    (components[0][0] / missing).unlink()
    with pytest.raises(ValueError, match="Missing"):
        merge.merge_checkpoints(components, tmp_path / "output")


def test_writer_failure_retains_failed_staging_without_publishing(inputs, tmp_path, monkeypatch):
    import safetensors.torch

    components, _ = inputs
    before = [merge.inventory(root) for root, _ in components]

    def fail_save(*args, **kwargs):
        raise OSError("injected filesystem write failure")

    monkeypatch.setattr(safetensors.torch, "save_file", fail_save)
    with pytest.raises(OSError, match="injected filesystem"):
        merge.merge_checkpoints(components, tmp_path / "output", max_shard_bytes=8)
    assert before == [merge.inventory(root) for root, _ in components]
    assert not (tmp_path / "output").exists()
    assert len(list(tmp_path.glob(".output.merge-*/merge_failed.json"))) == 1


@pytest.mark.parametrize(
    "name", ["processor_config.json", "custom_model.py", "weights.gguf", "training_args.bin"]
)
def test_unknown_files_are_not_silently_dropped(inputs, tmp_path, name):
    components, _ = inputs
    (components[0][0] / name).write_text("unknown")
    with pytest.raises(ValueError, match="Unsupported inference-export files"):
        merge.merge_checkpoints(components, tmp_path / "output")


def test_named_templates_preserved_and_inert_provenance_retained_as_input_identity(
    inputs, tmp_path
):
    components, _ = inputs
    for index, (root, _) in enumerate(components):
        (root / "additional_chat_templates").mkdir()
        (root / "additional_chat_templates/tool.jinja").write_text("{{ tools }}")
        (root / "README.md").write_text(f"Different model card {index}")
    result = merge.merge_checkpoints(components, tmp_path / "output")
    assert (tmp_path / "output/additional_chat_templates/tool.jinja").read_text() == "{{ tools }}"
    assert not (tmp_path / "output/README.md").exists()
    assert all("README.md" in component["files"] for component in result["components"])


def test_failure_receipt_error_preserves_original_exception_and_staging_location(
    inputs, tmp_path, monkeypatch
):
    components, _ = inputs
    original = merge._write_json

    def failed_receipt(path, value):
        if path.name == "merge_failed.json":
            raise OSError("receipt disk full")
        return original(path, value)

    def failed_publication(*args):
        raise OSError("original publication failure")

    monkeypatch.setattr(merge, "_write_json", failed_receipt)
    monkeypatch.setattr(merge, "publish_fresh", failed_publication)
    monkeypatch.setattr(merge, "check_publication_support", lambda parent: None)
    with pytest.raises(OSError, match="original publication failure") as caught:
        merge.merge_checkpoints(components, tmp_path / "output")
    assert any("staging retained" in note for note in caught.value.__notes__)
    assert any("receipt disk full" in note for note in caught.value.__notes__)


def test_unsupported_publication_fails_before_parent_reads(inputs, tmp_path, monkeypatch):
    components, _ = inputs

    def unsupported(*args):
        raise OSError("filesystem lacks RENAME_NOREPLACE")

    def not_reached(*args):
        pytest.fail("Parent inventory/tensor read happened before filesystem admission")

    monkeypatch.setattr(merge, "publish_fresh", unsupported)
    monkeypatch.setattr(merge, "inspect_parent", not_reached)
    with pytest.raises(OSError, match="filesystem lacks"):
        merge.merge_checkpoints(components, tmp_path / "output")
    assert not list(tmp_path.glob(".merge-publication-check-*"))
    assert not list(tmp_path.glob(".output.merge-*"))


def test_cli_missing_runtime_dependency_is_actionable(monkeypatch, tmp_path, capsys):
    def unavailable(*args, **kwargs):
        raise ModuleNotFoundError("No module named torch", name="torch")

    monkeypatch.setattr(merge, "merge_checkpoints", unavailable)
    with pytest.raises(SystemExit) as caught:
        merge.main(
            [
                "--component",
                "a",
                "0.5",
                "--component",
                "b",
                "0.5",
                "--output",
                str(tmp_path / "out"),
            ]
        )
    assert caught.value.code == 1
    assert "post-training Python environment" in capsys.readouterr().err


def test_cli_corrupt_safetensors_reports_clean_error(inputs, tmp_path, capsys):
    components, _ = inputs
    (components[0][0] / "part-a.safetensors").write_bytes(b"corrupt")
    command = ["--output", str(tmp_path / "output")]
    for root, weight in components:
        command.extend(["--component", str(root), str(weight)])
    with pytest.raises(SystemExit) as caught:
        merge.main(command)
    assert caught.value.code == 1
    assert "Merge failed:" in capsys.readouterr().err
