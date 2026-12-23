"""Local, streaming BF16 checkpoint merge with strict inference compatibility."""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

SIDECARS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
}
INERT_FILES = {
    "README.md",
    ".gitattributes",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
    "merge_manifest.json",
}


def file_pin(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number {value} in {path}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_constant=reject_constant,
    )


def _write_json(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def inventory(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Checkpoint files must be regular local files, not symlinks: {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = file_pin(path)
        elif not path.is_dir():
            raise ValueError(f"Unsupported checkpoint file type: {path}")
    return result


def _sidecars(files):
    return {
        name: pin
        for name, pin in files.items()
        if name in SIDECARS
        or (
            name.startswith(("chat_templates/", "additional_chat_templates/"))
            and name.endswith(".jinja")
        )
    }


def inspect_parent(root: Path):
    from safetensors import safe_open

    files = inventory(root)
    sidecars = _sidecars(files)
    unknown = [
        name
        for name in files
        if name not in sidecars
        and name not in INERT_FILES
        and name != "model.safetensors.index.json"
        and not ("/" not in name and name.endswith(".safetensors"))
        and not name.startswith(".cache/huggingface/")
    ]
    if unknown:
        raise ValueError(
            f"Unsupported inference-export files in {root}: {unknown}. "
            "Bind a clean standard BF16 inference export; required sidecars are never silently dropped."
        )
    for name in ("config.json", "tokenizer_config.json"):
        if name not in files:
            raise ValueError(f"Missing {name} in {root}; bind a complete inference export.")
    if not any(
        name in files
        for name in ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt")
    ):
        raise ValueError(
            f"Missing tokenizer vocabulary in {root}; bind a complete inference export."
        )
    config = _read_json(root / "config.json")
    if not isinstance(config, dict) or not config:
        raise ValueError(f"config.json must be a nonempty mapping: {root}")
    if config.get("auto_map"):
        raise ValueError(
            f"Custom model/tokenizer Python code is unsupported by this BF16 merge: {root}"
        )
    for key in ("dtype", "torch_dtype"):
        if key in config and config[key] != "bfloat16":
            raise ValueError(f"Expected {key}=bfloat16 for BF16 inference export: {root}")
    tokenizer_config = _read_json(root / "tokenizer_config.json")
    if not isinstance(tokenizer_config, dict) or tokenizer_config.get("auto_map"):
        raise ValueError(
            f"Expected a standard tokenizer_config.json without custom Python code: {root}"
        )
    shards = sorted(name for name in files if name.endswith(".safetensors"))
    if not shards or any("/" in name for name in shards):
        raise ValueError(f"Expected top-level full-model safetensors shards in {root}")
    if any(name.endswith((".bin", ".pt", ".pth")) for name in files):
        raise ValueError(
            f"Bind an inference export without optimizer or alternate model files: {root}"
        )
    tensors = {}
    for name in shards:
        with safe_open(root / name, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate tensor {key!r} across shards in {root}")
                view = reader.get_slice(key)
                if view.get_dtype() != "BF16":
                    raise ValueError(
                        f"Expected BF16 input tensor {key!r} in {root}; got {view.get_dtype()}"
                    )
                tensors[key] = {"shard": name, "shape": view.get_shape(), "dtype": view.get_dtype()}
    if not tensors:
        raise ValueError(f"Empty checkpoint: {root}")
    if "model.safetensors.index.json" in files:
        index = _read_json(root / "model.safetensors.index.json")
        if not isinstance(index, dict) or index.get("weight_map") != {
            key: item["shard"] for key, item in tensors.items()
        }:
            raise ValueError(
                f"Safetensors index does not exactly match the actual tensor shards: {root}"
            )
    return {
        "path": str(root),
        "files": files,
        "config": config,
        "sidecars": sidecars,
        "tensors": tensors,
    }


def validate_compatibility(parents):
    reference = parents[0]
    for parent in parents[1:]:
        if json.dumps(parent["config"], sort_keys=True) != json.dumps(
            reference["config"], sort_keys=True
        ):
            keys = sorted(
                key
                for key in parent["config"].keys() | reference["config"].keys()
                if (key in parent["config"]) != (key in reference["config"])
                or json.dumps(parent["config"].get(key), sort_keys=True)
                != json.dumps(reference["config"].get(key), sort_keys=True)
            )
            raise ValueError(
                f"Full config.json mismatch in {parent['path']}: {keys}. "
                "Reconcile and re-audit the input exports explicitly; no fields are ignored."
            )
        # config is compared as complete JSON, so whitespace/order need not match.
        left = {key: value for key, value in reference["sidecars"].items() if key != "config.json"}
        right = {key: value for key, value in parent["sidecars"].items() if key != "config.json"}
        if left != right:
            keys = sorted(
                key for key in left.keys() | right.keys() if left.get(key) != right.get(key)
            )
            raise ValueError(
                f"Tokenizer/template/generation sidecar mismatch in {parent['path']}: {keys}"
            )

        def shapes(entry):
            return {
                key: (value["shape"], value["dtype"]) for key, value in entry["tensors"].items()
            }

        if shapes(parent) != shapes(reference):
            raise ValueError(f"Tensor keys, shapes or dtypes differ in {parent['path']}")


def publish_fresh(source: Path, destination: Path):
    """Linux atomic no-replace rename, including concurrent empty destinations."""
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, "renameat2", None)
    if rename is None:
        raise OSError(errno.ENOSYS, "Atomic no-replace directory publication requires renameat2")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        code = ctypes.get_errno()
        raise OSError(code, f"Cannot publish fresh output {destination}: {os.strerror(code)}")


def grant_export_read_access(root: Path):
    """Honor the process umask without changing it while Torch threads exist."""
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    mask = int(fields["Umask"].strip(), 8)
    for path in [root, *root.rglob("*")]:
        permitted = (0o555 if path.is_dir() else 0o444) & ~mask
        path.chmod(path.stat().st_mode | permitted)


def check_publication_support(parent: Path):
    """Fail before tensor reads if the destination filesystem lacks no-replace rename."""
    with tempfile.TemporaryDirectory(prefix=".merge-publication-check-", dir=parent) as temporary:
        probe = Path(temporary)
        source, destination = probe / "source", probe / "destination"
        source.mkdir()
        publish_fresh(source, destination)
        source.mkdir()
        try:
            publish_fresh(source, destination)
        except FileExistsError:
            return
        raise OSError("Destination filesystem did not enforce no-replace directory publication")


def merge_checkpoints(components, output: Path, *, max_shard_bytes: int = 5_000_000_000):
    """Stream tensors; RAM includes the shard buffer and several largest-tensor copies."""
    import safetensors
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if type(max_shard_bytes) is not int or max_shard_bytes <= 0:
        raise ValueError("max_shard_bytes must be a positive integer")
    if len(components) < 2:
        raise ValueError("Supply at least two explicit checkpoint/weight components")
    weights = [float(weight) for _, weight in components]
    if not all(math.isfinite(weight) and weight > 0 for weight in weights):
        raise ValueError("Every merge weight must be finite and positive")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Merge weights must sum to 1.0; they are never silently normalized")
    roots = [Path(path).resolve(strict=True) for path, _ in components]
    if len(set(roots)) != len(roots) or not all(path.is_dir() for path in roots):
        raise ValueError("Components must be distinct local checkpoint directories")
    output = Path(output).absolute()
    output = output.parent.resolve() / output.name
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists; choose a fresh destination: {output}")
    if any(output.is_relative_to(root) for root in roots):
        raise ValueError("Output cannot be inside a parent checkpoint")
    output.parent.mkdir(parents=True, exist_ok=True)
    check_publication_support(output.parent)
    parents = [inspect_parent(root) for root in roots]
    validate_compatibility(parents)
    producer_pin = file_pin(Path(__file__))
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.merge-", dir=output.parent))
    try:
        for name in parents[0]["sidecars"]:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(roots[0] / name, target)
        buffered = {}
        buffered_bytes = 0
        parts = []
        weight_map = {}
        total_size = 0

        def flush():
            nonlocal buffered, buffered_bytes
            if buffered:
                name = f"part-{len(parts) + 1:05d}.safetensors"
                save_file(buffered, staging / name, metadata={"format": "pt"})
                parts.append(name)
                weight_map.update({key: name for key in buffered})
                buffered, buffered_bytes = {}, 0

        for key in sorted(parents[0]["tensors"]):
            accumulator = None
            for parent, weight in zip(parents, weights, strict=True):
                shard = Path(parent["path"]) / parent["tensors"][key]["shard"]
                with safe_open(shard, framework="pt", device="cpu") as reader:
                    tensor = reader.get_tensor(key)
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"Non-finite input tensor {key!r} in {parent['path']}")
                    if accumulator is None:
                        accumulator = tensor.to(torch.float32).mul_(weight)
                    else:
                        accumulator.add_(tensor.to(torch.float32), alpha=weight)
                del tensor
            merged = accumulator.to(torch.bfloat16)
            del accumulator
            if not torch.isfinite(merged).all():
                raise ValueError(f"Non-finite merged tensor {key!r}")
            size = merged.numel() * merged.element_size()
            if buffered_bytes + size > max_shard_bytes:
                flush()
            buffered[key] = merged
            buffered_bytes += size
            total_size += size
        flush()
        mapping = {}
        for index, old_name in enumerate(parts, 1):
            new_name = f"model-{index:05d}-of-{len(parts):05d}.safetensors"
            (staging / old_name).rename(staging / new_name)
            mapping[old_name] = new_name
        _write_json(
            staging / "model.safetensors.index.json",
            {
                "metadata": {"total_size": total_size},
                "weight_map": {key: mapping[value] for key, value in weight_map.items()},
            },
        )
        # Full hashes before/after computation bind actual reads to the input receipt.
        for parent in parents:
            if inventory(Path(parent["path"])) != parent["files"]:
                raise ValueError(f"Parent changed during merge: {parent['path']}")
        if file_pin(Path(__file__)) != producer_pin:
            raise ValueError("Merger source changed during execution")
        artifact = inventory(staging)
        manifest = {
            "schema_version": 1,
            "kind": "bf16_linear_checkpoint_merge",
            "producer": {
                "module": "post_training.merge_checkpoints",
                "source": producer_pin,
                "python": sys.version,
                "torch": torch.__version__,
                "safetensors": safetensors.__version__,
                "device": "cpu",
            },
            "components": [
                {"path": parent["path"], "weight": weight, "files": parent["files"]}
                for parent, weight in zip(parents, weights, strict=True)
            ],
            "arithmetic": {
                "accumulation": "float32",
                "output": "bfloat16",
                "ordered": True,
                "weight_normalization": "none",
            },
            "compatibility": {
                "config": parents[0]["config"],
                "sidecars": parents[0]["sidecars"],
                "tensor_count": len(weight_map),
                "full_config_equality": True,
            },
            "max_shard_bytes": max_shard_bytes,
            "sharding": "A tensor larger than the requested shard size occupies its own shard.",
            "output_files": artifact,
            "output_inventory_sha256": hashlib.sha256(
                json.dumps(artifact, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "output_inventory_scope": "All inference files; this self-describing manifest is excluded.",
            "optimizer_resume_supported": False,
            "quality_or_release_qualified": False,
            "publication": "atomic Linux renameat2 no-replace; no existing destination is replaced",
        }
        _write_json(staging / "merge_manifest.json", manifest)
        grant_export_read_access(staging)
        publish_fresh(staging, output)
        return manifest
    except BaseException as exc:
        # Retain incomplete work separately; it never becomes the requested output.
        if staging.exists():
            try:
                staging.chmod(0o700)
                _write_json(
                    staging / "merge_failed.json",
                    {
                        "error": str(exc),
                        "type": type(exc).__name__,
                        "published": False,
                        "intended_output": str(output),
                    },
                )
            except OSError as receipt_error:
                exc.add_note(f"Could not retain the failure receipt: {receipt_error}")
            exc.add_note(f"Unpublished staging retained at {staging}")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge compatible local BF16 inference exports, on CPU."
    )
    parser.add_argument(
        "--component", nargs=2, action="append", required=True, metavar=("PATH", "WEIGHT")
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh output directory; never replaced"
    )
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=5_000_000_000,
        help="Output shard target, default 5GB; individual tensors are not split",
    )
    args = parser.parse_args(argv)
    try:
        from safetensors import SafetensorError

        manifest = merge_checkpoints(
            args.component, args.output, max_shard_bytes=args.max_shard_bytes
        )
    except ModuleNotFoundError as exc:
        parser.exit(
            1,
            f"Missing dependency {exc.name}. Use the post-training Python environment "
            "with PyTorch, NumPy and safetensors installed.\n",
        )
    except (ValueError, OSError, SafetensorError) as exc:
        notes = "".join(f"{note}\n" for note in getattr(exc, "__notes__", ()))
        parser.exit(1, f"Merge failed: {exc}\n{notes}")
    print(
        json.dumps(
            {
                "output": str(args.output.absolute()),
                "inventory_sha256": manifest["output_inventory_sha256"],
                "tensors": manifest["compatibility"]["tensor_count"],
            }
        )
    )


if __name__ == "__main__":
    main()
